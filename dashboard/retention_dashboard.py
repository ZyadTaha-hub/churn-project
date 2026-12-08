import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Customer Retention Dashboard", layout="wide")

TIERS = ["Low", "Medium", "High"]
COLORS = {"Low": "#2e9e5b", "Medium": "#f0a30a", "High": "#d62f2f"}


@st.cache_data
def load_data():
    data = pd.read_csv("scored_customers.csv")
    data["ChurnBin"] = (data["Churn"] == "Yes").astype(int)
    return data


df = load_data()

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
all_contracts = sorted(df["Contract"].unique())
contracts = st.sidebar.multiselect("Contract", all_contracts, default=all_contracts)
tiers = st.sidebar.multiselect("Risk tier", TIERS, default=TIERS)
tenure = st.sidebar.slider("Tenure (months)", 1, 72, (1, 72))
charges = st.sidebar.slider("Monthly charges", 10, 150, (10, 150), step=5)
png_buttons = st.sidebar.checkbox("Show PNG download buttons (needs kaleido)", value=False)

mask = (df["Contract"].isin(contracts) & df["RiskTier"].isin(tiers)
        & df["Tenure"].between(*tenure) & df["MonthlyCharges"].between(*charges))
d = df[mask]

st.title("Customer Retention Dashboard")
if d.empty:
    st.warning("No customers match the filters.")
    st.stop()


def show(fig, name):
    fig.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, use_container_width=True)       # camera icon = download PNG
    if png_buttons:
        try:
            st.download_button("Download PNG", fig.to_image(format="png", scale=2),
                               file_name=f"{name}.png", mime="image/png", key=name)
        except Exception:
            st.caption("PNG export needs: pip install kaleido")


def churn_by_bins(col, bins):
    groups = pd.cut(d[col], bins=bins)
    out = d.groupby(groups, observed=True)["ChurnBin"].mean().reset_index()
    out[col] = out[col].astype(str)
    return out


# ---------- KPIs ----------
high = d[d["RiskTier"] == "High"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers", f"{len(d):,}")
k2.metric("Churn rate", f"{d['ChurnBin'].mean():.1%}")
k3.metric("High-risk customers", f"{len(high):,}")
k4.metric("Revenue at risk / month", f"{high['MonthlyCharges'].sum():,.0f}")

# ---------- Charts ----------
left, right = st.columns(2)
with left:
    by_contract = d.groupby("Contract")["ChurnBin"].mean().reset_index()
    fig = px.bar(by_contract, x="Contract", y="ChurnBin", text_auto=".1%",
                 title="Churn rate by contract")
    fig.update_yaxes(tickformat=".0%")
    show(fig, "churn_by_contract")
with right:
    fig = px.line(churn_by_bins("Tenure", range(0, 78, 6)), x="Tenure", y="ChurnBin",
                  markers=True, title="Churn rate by tenure")
    fig.update_yaxes(tickformat=".0%")
    show(fig, "churn_by_tenure")

left, right = st.columns(2)
with left:
    fig = px.bar(churn_by_bins("MonthlyCharges", range(0, 160, 10)), x="MonthlyCharges",
                 y="ChurnBin", title="Churn rate by monthly charges")
    fig.update_yaxes(tickformat=".0%")
    show(fig, "churn_by_charges")
with right:
    tier_revenue = (d.groupby("RiskTier", observed=True)
                      .agg(Revenue=("MonthlyCharges", "sum"), Customers=("ChurnBin", "size"))
                      .reset_index())
    tier_revenue["RiskTier"] = tier_revenue["RiskTier"].astype(str)
    fig = px.bar(tier_revenue, x="RiskTier", y="Revenue", text="Customers", color="RiskTier",
                 color_discrete_map=COLORS, category_orders={"RiskTier": TIERS},
                 title="Monthly revenue by risk tier")
    fig.update_layout(showlegend=False)
    show(fig, "revenue_by_risk_tier")

# ---------- Recommendations ----------
st.subheader("Recommended actions")
new = d["Tenure"] <= 12
monthly = d["Contract"] == "Month-to-month"
pricey = d["MonthlyCharges"] > 90
rules = [
    ("New + month-to-month + bill above 90", new & monthly & pricey,
     "Call within the first 90 days and offer a 12-month contract with a discount."),
    ("Month-to-month customers", monthly,
     "Offer an incentive to move to a 1-year contract."),
    ("Bill above 90 on a long contract", ~monthly & pricey,
     "Review price and value before renewal."),
    ("Customers in their first year", new,
     "Check in around months 1, 3, 6 and 10, before the month-12 drop."),
]
for title, rule_mask, action in rules:
    segment = d[rule_mask]
    if len(segment) > 0:
        st.markdown(f"**{title}**: {len(segment):,} customers, churn "
                    f"{segment['ChurnBin'].mean():.0%}, monthly revenue "
                    f"{segment['MonthlyCharges'].sum():,.0f}. {action}")
st.caption("Segments overlap, so do not add them up. These are associations, not proven causes.")

# ---------- Contact list ----------
st.subheader("Top 50 customers to contact (risk score x monthly revenue)")
top = d.assign(Priority=d["RiskScore"] * d["MonthlyCharges"]).nlargest(50, "Priority")
top = top[["CustomerID", "Contract", "Tenure", "MonthlyCharges", "RiskScore", "RiskTier"]].round(2)
top["RiskTier"] = top["RiskTier"].astype(str)
st.dataframe(top, use_container_width=True, hide_index=True)
st.download_button("Download contact list (CSV)", top.to_csv(index=False),
                   file_name="top_50_customers.csv", mime="text/csv")
st.caption("RiskScore ranks customers; it is not a calibrated probability. "
           "On held-out data the tiers churned about 0.2% / 31% / 67%.")
