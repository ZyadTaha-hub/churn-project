import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="KKBox Churn Predictor", page_icon="🎵", layout="wide")

BASE = Path(__file__).resolve().parent
ART_DIR = BASE / "artifacts"
SCORES_FILE = BASE / "customers_scored.csv.gz"
if not SCORES_FILE.exists():
    SCORES_FILE = BASE / "data" / "customers_scored.csv.gz"

THRESHOLD_HIGH = 0.90
THRESHOLD_MEDIUM = 0.30

TIER_AR = {"High": "خطر مرتفع", "Medium": "خطر متوسط", "Low": "عميل مستقر"}


@st.cache_resource
def load_assets():
    model = joblib.load(ART_DIR / "xgboost_model.joblib")
    scaler = joblib.load(ART_DIR / "standard_scaler.joblib")
    feature_cols = joblib.load(ART_DIR / "feature_columns.joblib")
    return model, scaler, feature_cols


@st.cache_data(show_spinner=False)
def load_scores():
    if not SCORES_FILE.exists():
        return None
    df = pd.read_csv(SCORES_FILE, dtype={"customer_id": str, "risk_tier": str})
    df["monthly_value"] = (df["avg_paid"] / df["plan_days"].replace(0, np.nan) * 30).round(1)
    return df


def tier_of(prob):
    if prob >= THRESHOLD_HIGH:
        return "High"
    if prob >= THRESHOLD_MEDIUM:
        return "Medium"
    return "Low"


def recommendation(is_cancel, is_auto_renew, payment_plan_days, n_transactions):
    """نفس توصية الفورم بالظبط، عشان الرقم والشرح يتفقوا مع بعض."""
    if is_cancel == 1:
        return ("📞 **مكالمة استعادة فورية (Win-back Call):** العميل قام بالإلغاء مؤخراً؛ "
                "يُنصح بعرض خصم خاص أو باقة تناسب استخدامه.")
    if is_auto_renew == 0:
        return ("📩 **رسالة تذكير + حافز:** التجديد التلقائي مغلق؛ أرسل تذكيراً قبل انتهاء "
                "الباقة مع مكافأة لتفعيل التجديد التلقائي.")
    if payment_plan_days > 30:
        return ("🎁 **عرض تجديد مبكر:** باقة طويلة بدون تجديد تلقائي؛ تواصل معه بعرض ولاء "
                "قبل انتهاء المدة.")
    if n_transactions >= 3:
        return ("🤝 **مكالمة اطمئنان:** تعدد المعاملات قد يشير لمشكلة في الدفع أو الباقة؛ "
                "تأكد من رضاه عن الخدمة.")
    return "🌟 **حفاظ عادي:** العميل في حالة مستقرة؛ أرسل له محتوى ومقترحات موسيقية مخصصة لزيادة تفاعله."


def show_result(prob, is_cancel, is_auto_renew, payment_plan_days, n_transactions):
    st.metric(label="احتمالية مغادرة العميل (Churn Probability)", value=f"{prob * 100:.1f}%")
    st.progress(min(max(float(prob), 0.0), 1.0))

    tier = tier_of(prob)
    if tier == "High":
        st.error("🚨 **خطر مرتفع جداً (High Risk - سيغادر غالباً)**")
    elif tier == "Medium":
        st.warning("⚠️ **خطر متوسط (Medium Risk - يحتاج متابعة)**")
    else:
        st.success("✅ **عميل مستقر (Low Risk - سيجدد غالباً)**")

    st.markdown("### 💡 الإجراء المقترح لفريق خدمة العملاء:")
    st.info(recommendation(is_cancel, is_auto_renew, payment_plan_days, n_transactions))


model, scaler, feature_cols = load_assets()
scores = load_scores()

st.title("🎵 نظام التنبؤ بمغادرة العملاء (KKBox Churn Prediction)")

tab_lookup, tab_dash, tab_manual = st.tabs([
    "🔍 بحث برقم العميل",
    "📊 لوحة خدمة العملاء",
    "📋 تقييم يدوي",
])

# ----------------------------------------------------------------------------
# 1) البحث برقم العميل
# ----------------------------------------------------------------------------
with tab_lookup:
    st.subheader("ابحث عن عميل برقمه")
    st.markdown("اكتب رقم العميل بالشكل `C000123`، وهتلاقي درجته وشرحته والتوصية المناسبة ليه.")

    if scores is None:
        st.error("ملف درجات العملاء (`customers_scored.csv.gz`) مش موجود في الريبو.")
    else:
        example_id = str(scores["customer_id"].iloc[10669])
        st.caption(f"الملف فيه **{len(scores):,} عميل**، من `{scores['customer_id'].iloc[0]}` "
                   f"لـ `{scores['customer_id'].iloc[-1]}`. جرّب مثلاً `{example_id}`.")

        customer_id = st.text_input("رقم العميل", placeholder=example_id, key="lookup_id").strip().upper()

        if customer_id:
            row = scores[scores["customer_id"] == customer_id]
            if row.empty:
                st.error(f"مفيش عميل بالرقم **{customer_id}**. راجع الرقم (الشكل `C000123`) أو جرّب الرقم اللي فوق.")
            else:
                r = row.iloc[0]
                prob = float(r["risk_score"])
                is_cancel = int(r["cancelled_last"])
                is_auto_renew = int(r["auto_renew"])
                plan_days = int(r["plan_days"])
                n_tx = int(r["n_transactions"])

                st.divider()
                col_summary, col_result = st.columns([1, 1])
                with col_summary:
                    st.subheader(f"👤 العميل {r['customer_id']}")
                    st.markdown(
                        f"""
- **الشريحة:** {TIER_AR.get(r['risk_tier'], r['risk_tier'])}
- **عدد المعاملات:** {n_tx}
- **إجمالي المدفوع:** {r['total_paid']:,.0f} NTD
- **قيمة شهرية تقديرية:** {r['monthly_value']:,.0f} NTD
- **مدة الباقة الحالية:** {plan_days} يوم
- **التجديد التلقائي:** {"مُفعّل" if is_auto_renew == 1 else "مُغلق"}
- **ألغى آخر معاملة:** {"نعم" if is_cancel == 1 else "لا"}
                        """
                    )
                with col_result:
                    st.subheader("🎯 نتيجة التقييم")
                    show_result(prob, is_cancel, is_auto_renew, plan_days, n_tx)

# ----------------------------------------------------------------------------
# 2) لوحة خدمة العملاء
# ----------------------------------------------------------------------------
with tab_dash:
    st.subheader("الصورة الكبيرة")
    if scores is None:
        st.error("ملف درجات العملاء (`customers_scored.csv.gz`) مش موجود في الريبو.")
    else:
        high = scores[scores["risk_tier"] == "High"]
        churn_rate = float(scores["is_churn"].mean())
        rev_at_risk = float(high["monthly_value"].sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("عملاء اتقيّموا", f"{len(scores):,}")
        m2.metric("نسبة المغادرة الفعلية", f"{churn_rate * 100:.1f}%")
        m3.metric("عملاء خطر مرتفع", f"{len(high):,}", f"{len(high) / len(scores) * 100:.1f}% من الإجمالي")
        m4.metric("إيراد شهري معرض للخطر", f"{rev_at_risk:,.0f} NTD",
                  f"{rev_at_risk / max(scores['monthly_value'].sum(), 1) * 100:.1f}% من الإيراد")

        st.caption(
            f"الأرقام محسوبة على عينة الـ 288,424 عميل اللي الموديل اتدرب عليهم ومعاهم معاملات. "
            f"«نسبة المغادرة الفعلية» هي نسبة اللي سابوا فعلاً في الليبل، مش توقع الموديل. "
            f"إجمالي اللي دفعوه العملاء المعرضين للخطر: {high['total_paid'].sum():,.0f} NTD."
        )
        st.divider()

        tier_order = ["High", "Medium", "Low"]
        by_tier = (scores.groupby("risk_tier")["is_churn"].agg(["mean", "size"])
                   .reindex(tier_order).dropna())
        by_tier["churn_pct"] = by_tier["mean"] * 100
        by_tier["label"] = [TIER_AR[t] for t in by_tier.index]

        bands = pd.cut(scores["n_transactions"], bins=[0, 1, 2, 5, 10, 10000],
                       labels=["معاملة واحدة", "معاملتين", "3-5", "6-10", "أكتر من 10"])
        by_tx = scores.groupby(bands, observed=True)["is_churn"].agg(["mean", "size"])
        by_tx["churn_pct"] = by_tx["mean"] * 100

        by_ar = scores.assign(ar=scores["auto_renew"].map({1: "التجديد مُفعّل", 0: "التجديد مُغلق"}))
        by_ar = by_ar.groupby("ar", observed=True)["is_churn"].agg(["mean", "size"])
        by_ar["churn_pct"] = by_ar["mean"] * 100

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**نسبة المغادرة حسب شريحة الخطر**")
            st.bar_chart(by_tier.set_index("label")["churn_pct"], height=260, color="#e76f51")
            st.caption(" · ".join(f"{r.label}: {r.churn_pct:.1f}% ({int(r['size']):,} عميل)"
                                  for _, r in by_tier.iterrows()))
        with c2:
            st.markdown("**نسبة المغادرة حسب عدد المعاملات**")
            st.bar_chart(by_tx["churn_pct"], height=260, color="#2a9d8f")
            st.caption(" · ".join(f"{i}: {r.churn_pct:.1f}% ({int(r['size']):,} عميل)" for i, r in by_tx.iterrows()))
        with c3:
            st.markdown("**نسبة المغادرة حسب التجديد التلقائي**")
            st.bar_chart(by_ar["churn_pct"], height=260, color="#264653")
            st.caption(" · ".join(f"{i}: {r.churn_pct:.1f}% ({int(r['size']):,} عميل)"
                                  for i, r in by_ar.iterrows()))

        st.divider()
        st.subheader("📞 أعلى 50 عميل نتصل بيهم")
        st.caption("مرتّبين بدرجة الخطر الأول، وبعدين بالقيمة الشهرية.")

        top50 = (high.sort_values(["risk_score", "monthly_value"], ascending=[False, False]).head(50))
        if top50.empty:
            top50 = scores.sort_values(["risk_score", "monthly_value"], ascending=[False, False]).head(50)

        table = pd.DataFrame({
            "الرقم": top50["customer_id"].values,
            "درجة الخطر %": (top50["risk_score"] * 100).round(1).values,
            "الشريحة": [TIER_AR[t] for t in top50["risk_tier"]],
            "عدد المعاملات": top50["n_transactions"].values,
            "إجمالي المدفوع": top50["total_paid"].round(0).values,
            "قيمة شهرية": top50["monthly_value"].values,
            "التجديد التلقائي": np.where(top50["auto_renew"] == 1, "مُفعّل", "مُغلق"),
            "ألغى آخر معاملة": np.where(top50["cancelled_last"] == 1, "نعم", "لا"),
        })
        st.dataframe(table, hide_index=True, width="stretch")

        st.download_button(
            "⬇️ نزّل القائمة (CSV)",
            data=table.to_csv(index=False).encode("utf-8-sig"),
            file_name="top50_customers_to_call.csv",
            mime="text/csv",
        )

# ----------------------------------------------------------------------------
# 3) التقييم اليدوي (الفورم القديم زي ما هو)
# ----------------------------------------------------------------------------
with tab_manual:
    st.markdown("أدخل بيانات اشتراك العميل وسجله التاريخي لتقييم احتمالية مغادرته وتحديد الإجراء المناسب فوراً.")
    col_input, col_result = st.columns([1.3, 1])

    with col_input:
        st.subheader("📋 بيانات العميل والاشتراك")
        c1, c2 = st.columns(2)
        with c1:
            payment_plan_days = st.selectbox("مدة الباقة الحالية (أيام)", [7, 30, 60, 90, 180, 365], index=1)
            plan_list_price = st.number_input("سعر الباقة الرسمي (NTD)", min_value=0, max_value=5000, value=149)
            actual_amount_paid = st.number_input("المبلغ المدفوع فعلياً (NTD)", min_value=0, max_value=5000, value=149)
            is_auto_renew = st.radio("التجديد التلقائي (Auto-Renew)", [1, 0], format_func=lambda x: "مُفعّل (ON)" if x == 1 else "مُغلق (OFF)", horizontal=True)
            is_cancel = st.radio("هل ألغى في آخر معاملة؟", [0, 1], format_func=lambda x: "نعم (Cancelled)" if x == 1 else "لا (Active)", horizontal=True)

        with c2:
            n_transactions = st.number_input("إجمالي عدد المعاملات", min_value=1, max_value=200, value=5)
            n_cancels = st.number_input("عدد مرات الإلغاء السابقة", min_value=0, max_value=50, value=0)
            auto_renew_rate = st.slider("معدل الالتزام بالتجديد التلقائي", 0.0, 1.0, 1.0 if is_auto_renew == 1 else 0.0)
            payment_method_id = st.selectbox("طريقة الدفع (Payment Method ID)", [41, 40, 39, 38, 37, 36, 34, 33, 99], format_func=lambda x: f"طريقة رقم {x}" if x != 99 else "أخرى (Other)")
            n_plan_changes = st.number_input("عدد مرات تغيير الباقة", min_value=0, max_value=50, value=0)

    discount = plan_list_price - actual_amount_paid
    price_per_day = actual_amount_paid / max(payment_plan_days, 1)
    cancel_rate = n_cancels / max(n_transactions, 1)

    input_dict = {col: 0 for col in feature_cols}
    input_dict.update({
        'n_transactions': n_transactions,
        'n_cancels': n_cancels,
        'auto_renew_rate': auto_renew_rate,
        'n_payment_methods': 1,
        'n_plan_types': 1 + (1 if n_plan_changes > 0 else 0),
        'n_plan_changes': n_plan_changes,
        'avg_paid': actual_amount_paid,
        'total_paid': actual_amount_paid * n_transactions,
        'avg_discount': discount,
        'cancel_rate': cancel_rate,
        'payment_plan_days': payment_plan_days,
        'plan_list_price': plan_list_price,
        'actual_amount_paid': actual_amount_paid,
        'is_auto_renew': is_auto_renew,
        'is_cancel': is_cancel,
        'discount': discount,
        'price_per_day': price_per_day,
    })

    pm_col = f"pm_{payment_method_id}"
    if pm_col in input_dict:
        input_dict[pm_col] = 1
    elif "pm_other" in input_dict:
        input_dict["pm_other"] = 1

    df_input = pd.DataFrame([input_dict])[feature_cols]
    df_scaled = scaler.transform(df_input)

    churn_prob = float(model.predict_proba(df_scaled)[0][1])

    with col_result:
        st.subheader("🎯 نتيجة التقييم والتوصية")
        show_result(churn_prob, is_cancel, is_auto_renew, payment_plan_days, n_transactions)
