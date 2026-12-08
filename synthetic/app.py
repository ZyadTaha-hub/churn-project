import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Synthetic Churn Predictor (100k)", page_icon="🧪", layout="wide")

BASE = Path(__file__).resolve().parent
ART_DIR = BASE / "artifacts"
STATS_FILE = BASE / "dashboard_stats.json"
CALL_LIST_FILE = BASE / "call_list.csv"

THRESHOLD_HIGH = 0.65
THRESHOLD_MEDIUM = 0.40

TIER_AR = {"High": "خطر مرتفع", "Medium": "خطر متوسط", "Low": "عميل مستقر"}
TIER_COLOR = {"High": "#d62f2f", "Medium": "#f0a30a", "Low": "#2e9e5b"}

GENDERS = ["Female", "Male", "Other"]
CONTRACTS = ["Month-to-month", "One year", "Two year"]
PAYMENTS = ["Electronic check", "Mailed check", "Credit card", "Bank transfer"]


@st.cache_resource
def load_model():
    return joblib.load(ART_DIR / "churn_pipeline.joblib")


@st.cache_data(show_spinner=False)
def load_stats():
    return json.loads(STATS_FILE.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_call_list():
    return pd.read_csv(CALL_LIST_FILE)


def add_features(data):
    """نفس الميزات اللي في النوتبوك 03 و 05 بالحرف."""
    data = data.copy()
    data["IsFirstYear"] = (data["Tenure"] <= 12).astype(int)
    data["HighCharge"] = (data["MonthlyCharges"] > 90).astype(int)
    data["IsMonthToMonth"] = (data["Contract"] == "Month-to-month").astype(int)
    data["RiskCombo"] = data["IsFirstYear"] * data["HighCharge"] * data["IsMonthToMonth"]
    data["TenureGroup"] = pd.cut(data["Tenure"], [0, 6, 12, 24, 48, 72],
                                 labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
    return data


def tier_of(prob):
    if prob >= THRESHOLD_HIGH:
        return "High"
    if prob >= THRESHOLD_MEDIUM:
        return "Medium"
    return "Low"


def recommendation(tenure, monthly, contract, payment):
    if contract == "Month-to-month" and tenure <= 12 and monthly > 90:
        return ("🔥 **مكالمة احتفاظ عاجلة + عرض تحويل لعقد سنوي:** عميل جديد على عقد شهري "
                "وفاتورته عالية، وهو أسوأ تركيب في الداتا (نسبة مغادرة ~92%). اعرض عليه خصم "
                "على العقد السنوي في أول أسبوع.")
    if contract == "Month-to-month":
        return ("📄 **عرض ترقية للعقد:** العقد الشهري وحده بيرفع المغادرة لـ 46.5% مقابل ~17% "
                "للعقود الأطول. اعرض شهر مجاني أو خصم مقابل الترقية لعقد سنة.")
    if tenure <= 12:
        return ("🤝 **متابعة تأهيل (Onboarding):** أول 12 شهراً هي أخطر فترة (61-67% مغادرة). "
                "اتصل للتأكد إن العميل بيستخدم الخدمة فعلاً ومحتاجه إيه.")
    if monthly > 90:
        return ("💬 **مراجعة القيمة مقابل السعر:** الفاتورة فوق 90 بترفع المغادرة لـ 37-53%. "
                "راجع الباقة مع العميل واقترح باقة أنسب لاستخدامه.")
    if payment == "Electronic check":
        return ("💳 **حافز تغيير طريقة الدفع:** الدفع بالشيك الإلكتروني مرتبط بمغادرة أعلى. "
                "اعرض خصم بسيط مقابل التحويل لبطاقة أو تحويل بنكي.")
    return "🌟 **حفاظ عادي:** العميل مستقر؛ ابعتله محتوى وعروض مخصصة تحافظ على تفاعله."


def show_result(prob, tenure, monthly, contract, payment):
    st.metric(label="احتمالية مغادرة العميل (Churn Probability)", value=f"{prob * 100:.1f}%")
    st.progress(min(max(float(prob), 0.0), 1.0))

    tier = tier_of(prob)
    if tier == "High":
        st.error("🚨 **خطر مرتفع (High Risk - سيغادر غالباً)**")
    elif tier == "Medium":
        st.warning("⚠️ **خطر متوسط (Medium Risk - يحتاج متابعة)**")
    else:
        st.success("✅ **عميل مستقر (Low Risk - سيجدد غالباً)**")

    st.markdown("### 💡 الإجراء المقترح لفريق خدمة العملاء:")
    st.info(recommendation(tenure, monthly, contract, payment))


model = load_model()
stats = load_stats()
call_list = load_call_list()

st.title("🧪 نظام التنبؤ بمغادرة العملاء - النسخة الاصطناعية (100 ألف عميل)")
st.caption("نفس منهجية مشروع KKBox، بس على الداتا الاصطناعية (100,000 عميل): "
           "HistGradientBoosting على ROC-AUC = "
           f"{stats['test_roc_auc']:.3f} على بيانات الاختبار.")

tab_score, tab_dash = st.tabs([
    "🧪 تقييم عميل",
    "📊 لوحة خدمة العملاء",
])

# ----------------------------------------------------------------------------
# 1) تقييم عميل من الفورم
# ----------------------------------------------------------------------------
with tab_score:
    st.markdown("ادخل بيانات العميل وهتلاقي درجة الخطر وشريحته والتوصية المناسبة على طول.")

    col_input, col_result = st.columns([1.3, 1])

    with col_input:
        st.subheader("📋 بيانات العميل")
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("العمر (Age)", min_value=18, max_value=80, value=35)
            tenure = st.number_input("مدة الاشتراك بالشهور (Tenure)", min_value=1, max_value=72, value=6)
            monthly = st.number_input("الفاتورة الشهرية (MonthlyCharges)", min_value=10.0,
                                      max_value=150.0, value=95.0, step=1.0)
        with c2:
            gender = st.selectbox("الجنس (Gender)", GENDERS, index=0)
            contract = st.selectbox("نوع العقد (Contract)", CONTRACTS, index=0)
            payment = st.selectbox("طريقة الدفع (PaymentMethod)", PAYMENTS, index=0)

        auto_total = st.checkbox("احسب الإجمالي تلقائياً (المدة × الفاتورة الشهرية)", value=True)
        if auto_total:
            total = float(tenure) * float(monthly)
            st.caption(f"إجمالي المدفوع (TotalCharges) = **{total:,.2f}**")
        else:
            total = st.number_input("إجمالي المدفوع (TotalCharges)", min_value=0.0,
                                    max_value=20000.0, value=float(tenure) * float(monthly), step=10.0)

    row = pd.DataFrame([{
        "Age": age, "Gender": gender, "Tenure": tenure, "MonthlyCharges": monthly,
        "Contract": contract, "PaymentMethod": payment, "TotalCharges": total,
    }])
    churn_prob = float(model.predict_proba(add_features(row))[0][1])

    with col_result:
        st.subheader("🎯 نتيجة التقييم والتوصية")
        show_result(churn_prob, tenure, monthly, contract, payment)

# ----------------------------------------------------------------------------
# 2) لوحة خدمة العملاء
# ----------------------------------------------------------------------------
with tab_dash:
    st.subheader("الصورة الكبيرة")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("عملاء اتقيّموا", f"{stats['customers_scored']:,}")
    m2.metric("نسبة المغادرة الفعلية", f"{stats['churn_rate'] * 100:.1f}%")
    m3.metric("عملاء خطر مرتفع", f"{stats['high_risk_customers']:,}",
              f"{stats['high_risk_share'] * 100:.1f}% من الإجمالي")
    m4.metric("إيراد شهري معرض للخطر", f"{stats['monthly_revenue_at_risk']:,.0f}",
              f"{stats['monthly_revenue_at_risk'] / max(stats['monthly_revenue_total'], 1) * 100:.1f}% من الإيراد")

    st.caption(
        f"كل الأرقام محسوبة على الـ {stats['customers_scored']:,} عميل الباقيين بعد حذف "
        f"{stats['rows_dropped_negative_totalcharges']} صف بإجمالي مدفوعات سالب (زي النوتبوك 01). "
        f"«نسبة المغادرة الفعلية» هي نسبة اللي سابوا فعلاً في الليبل، مش توقع الموديل. "
        f"الشرائح: خطر مرتفع ≥ {THRESHOLD_HIGH:.2f}، متوسط ≥ {THRESHOLD_MEDIUM:.2f}، غير كده مستقر."
    )
    st.divider()

    by_tier = pd.DataFrame(stats["by_tier"])
    by_contract = pd.DataFrame(stats["by_contract"])
    by_tenure = pd.DataFrame(stats["by_tenure_group"])

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**نسبة المغادرة حسب شريحة الخطر**")
        chart = by_tier.assign(label=[TIER_AR[t] for t in by_tier["tier"]],
                               pct=(by_tier["churn_rate"] * 100).round(1))
        st.bar_chart(chart.set_index("label")["pct"], height=260, color="#e76f51")
        st.caption(" · ".join(f"{r.label}: {r.pct:.1f}% ({r.customers:,} عميل)"
                              for r in chart.itertuples()))
    with c2:
        st.markdown("**نسبة المغادرة حسب نوع العقد**")
        chart = by_contract.assign(pct=(by_contract["churn_rate"] * 100).round(1))
        st.bar_chart(chart.set_index("contract")["pct"], height=260, color="#2a9d8f")
        st.caption(" · ".join(f"{r.contract}: {r.pct:.1f}% ({r.customers:,} عميل)"
                              for r in chart.itertuples()))
    with c3:
        st.markdown("**نسبة المغادرة حسب مدة الاشتراك**")
        order = ["0-6", "7-12", "13-24", "25-48", "49-72"]
        chart = by_tenure.set_index("tenure_group").loc[order].reset_index()
        chart["pct"] = (chart["churn_rate"] * 100).round(1)
        st.bar_chart(chart.set_index("tenure_group")["pct"], height=260, color="#264653")
        st.caption(" · ".join(f"{r.tenure_group}: {r.pct:.1f}% ({r.customers:,} عميل)"
                              for r in chart.itertuples()))

    st.divider()
    st.subheader("📞 أعلى 50 عميل نتصل بيهم")
    st.caption("مرتّبين بدرجة الخطر الأول، وبعدين بالفاتورة الشهرية (الإيراد).")

    top50 = pd.DataFrame(stats["top50"])
    table = pd.DataFrame({
        "رقم العميل": top50["customer_id"].values,
        "درجة الخطر %": (top50["risk_score"] * 100).round(1).values,
        "الشريحة": [TIER_AR.get(t, t) for t in top50["risk_tier"]],
        "العمر": top50["age"].values,
        "مدة الاشتراك": top50["tenure"].values,
        "الفاتورة الشهرية": top50["monthly_charges"].round(0).values,
        "نوع العقد": top50["contract"].values,
        "طريقة الدفع": top50["payment_method"].values,
    })
    st.dataframe(table, hide_index=True, width="stretch")

    st.download_button(
        "⬇️ نزّل القائمة (CSV)",
        data=table.to_csv(index=False).encode("utf-8-sig"),
        file_name="synthetic_top50_customers_to_call.csv",
        mime="text/csv",
    )

    with st.expander(f"📄 قائمة كاملة للاتصال ({len(call_list):,} عميل)"):
        st.caption("أعلى 500 عميل بدرجة الخطر، جاهزة للتحميل لفريق خدمة العملاء.")
        st.dataframe(call_list.head(20), hide_index=True, width="stretch")
        st.download_button(
            "⬇️ نزّل أعلى 500 عميل (CSV)",
            data=call_list.to_csv(index=False).encode("utf-8-sig"),
            file_name="synthetic_call_list_top500.csv",
            mime="text/csv",
        )

st.divider()
with st.expander("ℹ️ الموديل والأرقام"):
    mc = pd.DataFrame(stats["model_comparison"]).T.reset_index()
    mc.columns = ["الموديل", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    st.dataframe(mc, hide_index=True, width="stretch")
    st.caption("نفس مقارنة النوتبوك 04 (Dummy / LogisticRegression / RandomForest / "
               "HistGradientBoosting) جوه Pipeline واحد فيه التجهيز، والتقسيم 80/20 مع stratify.")
