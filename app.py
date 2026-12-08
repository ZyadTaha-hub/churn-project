import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="KKBox Churn Predictor", page_icon="🎵", layout="wide")

BASE = Path(__file__).resolve().parent
ART_DIR = BASE / "artifacts"
STATS_FILE = BASE / "dashboard_stats.json"
LOOKUP_FILE = BASE / "customers_lookup.csv"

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
def load_stats():
    if not STATS_FILE.exists():
        return None
    return json.loads(STATS_FILE.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_lookup():
    if not LOOKUP_FILE.exists():
        return None
    return pd.read_csv(LOOKUP_FILE, dtype={"customer_id": str, "risk_tier": str})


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
stats = load_stats()
lookup = load_lookup()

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

    if lookup is None:
        st.error("ملف البحث (`customers_lookup.csv`) مش موجود في الريبو.")
    else:
        example_id = "C010670" if (lookup["customer_id"] == "C010670").any() else str(lookup["customer_id"].iloc[0])
        st.caption(f"البحث متاح على **{len(lookup):,} عميل** من إجمالي "
                   f"{stats['customers_scored']:,} عميل اتقيّموا بالموديل. جرّب مثلاً `{example_id}`.")

        customer_id = st.text_input("رقم العميل", placeholder=example_id, key="lookup_id").strip().upper()

        if customer_id:
            row = lookup[lookup["customer_id"] == customer_id]
            if row.empty:
                st.error(f"مفيش عميل بالرقم **{customer_id}** في العينة المتاحة للبحث. "
                         f"راجع الرقم (الشكل `C000123`) أو جرّب الرقم اللي فوق.")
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
    if stats is None:
        st.error("ملف أرقام اللوحة (`dashboard_stats.json`) مش موجود في الريبو.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("عملاء اتقيّموا", f"{stats['customers_scored']:,}")
        m2.metric("نسبة المغادرة الفعلية", f"{stats['churn_rate'] * 100:.1f}%")
        m3.metric("عملاء خطر مرتفع", f"{stats['high_risk_customers']:,}",
                  f"{stats['high_risk_share'] * 100:.1f}% من الإجمالي")
        m4.metric("إيراد شهري معرض للخطر", f"{stats['monthly_revenue_at_risk']:,.0f} NTD",
                  f"{stats['monthly_revenue_at_risk'] / max(stats['monthly_revenue_total'], 1) * 100:.1f}% من الإيراد")

        st.caption(
            f"كل الأرقام فوق محسوبة على الـ {stats['customers_scored']:,} عميل اللي اتقيّموا بالموديل، "
            f"والبحث بالرقم متاح على عينة من {len(lookup):,} عميل منهم. "
            f"«نسبة المغادرة الفعلية» هي نسبة اللي سابوا فعلاً في الليبل، مش توقع الموديل. "
            f"إجمالي اللي دفعوه العملاء المعرضين للخطر: {stats['total_paid_high']:,.0f} NTD."
        )
        st.divider()

        by_tier = pd.DataFrame(stats["by_tier"])
        by_tx = pd.DataFrame(stats["by_transactions"])
        by_ar = pd.DataFrame(stats["by_auto_renew"])

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**نسبة المغادرة حسب شريحة الخطر**")
            chart = by_tier.assign(label=[TIER_AR[t] for t in by_tier["tier"]],
                                   pct=(by_tier["churn_rate"] * 100).round(1))
            st.bar_chart(chart.set_index("label")["pct"], height=260, color="#e76f51")
            st.caption(" · ".join(f"{r.label}: {r.pct:.1f}% ({r.customers:,} عميل)"
                                  for r in chart.itertuples()))
        with c2:
            st.markdown("**نسبة المغادرة حسب عدد المعاملات**")
            chart = by_tx.assign(label=[{"1": "معاملة واحدة", "2": "معاملتين", "3-5": "3-5",
                                         "6-10": "6-10", "11+": "أكتر من 10"}.get(b, b)
                                        for b in by_tx["band"]],
                                 pct=(by_tx["churn_rate"] * 100).round(1))
            st.bar_chart(chart.set_index("label")["pct"], height=260, color="#2a9d8f")
            st.caption(" · ".join(f"{r.label}: {r.pct:.1f}% ({r.customers:,} عميل)"
                                  for r in chart.itertuples()))
        with c3:
            st.markdown("**نسبة المغادرة حسب التجديد التلقائي**")
            chart = by_ar.assign(label=[("التجديد مُفعّل" if s == 1 else "التجديد مُغلق") for s in by_ar["state"]],
                                 pct=(by_ar["churn_rate"] * 100).round(1))
            st.bar_chart(chart.set_index("label")["pct"], height=260, color="#264653")
            st.caption(" · ".join(f"{r.label}: {r.pct:.1f}% ({r.customers:,} عميل)"
                                  for r in chart.itertuples()))

        st.divider()
        st.subheader("📞 أعلى 50 عميل نتصل بيهم")
        st.caption("مرتّبين بدرجة الخطر الأول، وبعدين بالقيمة الشهرية.")

        top50 = pd.DataFrame(stats["top50"])
        table = pd.DataFrame({
            "الرقم": top50["customer_id"].values,
            "درجة الخطر %": (top50["risk_score"] * 100).round(1).values,
            "الشريحة": [TIER_AR.get(t, t) for t in top50["tier"]],
            "عدد المعاملات": top50["n_transactions"].values,
            "إجمالي المدفوع": top50["total_paid"].round(0).values,
            "قيمة شهرية": top50["monthly_value"].round(0).values,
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
