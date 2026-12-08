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
CUSTOMERS_FILE = BASE / "customers_scored.csv.gz"
# بيانات البحث: كل الـ 99,735 عميل اللي اتقيّموا (بعد حذف الصفوف بإجمالي مدفوعات سالب).

THRESHOLD_HIGH = 0.65
THRESHOLD_MEDIUM = 0.40

TIER_AR = {"High": "خطر مرتفع", "Medium": "خطر متوسط", "Low": "عميل مستقر"}
TIER_COLOR = {"High": "#d62f2f", "Medium": "#f0a30a", "Low": "#2e9e5b"}

GENDERS = ["Female", "Male", "Other"]
CONTRACTS = ["Month-to-month", "One year", "Two year"]
PAYMENTS = ["Electronic check", "Mailed check", "Credit card", "Bank transfer"]

GENDER_AR = {"Female": "أنثى", "Male": "ذكر", "Other": "آخر"}
CONTRACT_AR = {"Month-to-month": "شهري", "One year": "سنة", "Two year": "سنتين"}
PAYMENT_AR = {"Electronic check": "شيك إلكتروني", "Mailed check": "شيك بالبريد",
              "Credit card": "بطاقة ائتمان", "Bank transfer": "تحويل بنكي"}


@st.cache_resource
def load_model():
    return joblib.load(ART_DIR / "churn_pipeline.joblib")


@st.cache_data(show_spinner=False)
def load_stats():
    return json.loads(STATS_FILE.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_call_list():
    return pd.read_csv(CALL_LIST_FILE)


@st.cache_data(show_spinner=False)
def load_customers():
    """كل العملاء اللي اتقيّموا (99,735) — مش عينة، عشان البحث يلاقي أي رقم."""
    if not CUSTOMERS_FILE.exists():
        return None
    return pd.read_csv(CUSTOMERS_FILE)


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


def parse_customer_id(raw):
    """يرجّع رقم العميل كـ int، أو None لو الإدخال مش رقم."""
    cleaned = raw.strip().replace(",", "").replace(" ", "")
    if cleaned[:1] in ("C", "c"):
        cleaned = cleaned[1:]
    if cleaned.isdigit():
        return int(cleaned)
    return None


def example_customer(customers, tier):
    """عميل نموذجي من نص الشريحة، عشان الأمثلة تحت الخانة تبقى واقعية."""
    sub = customers[customers["risk_tier"] == tier].copy()
    sub["_distance"] = (sub["risk_score"] - sub["risk_score"].median()).abs()
    return sub.nsmallest(1, "_distance").iloc[0]


model = load_model()
stats = load_stats()
call_list = load_call_list()
customers = load_customers()

st.title("🧪 نظام التنبؤ بمغادرة العملاء - النسخة الاصطناعية (100 ألف عميل)")
st.caption("نفس منهجية مشروع KKBox، بس على الداتا الاصطناعية (100,000 عميل): "
           "HistGradientBoosting على ROC-AUC = "
           f"{stats['test_roc_auc']:.3f} على بيانات الاختبار.")

tab_lookup, tab_score, tab_dash = st.tabs([
    "🔍 بحث برقم العميل",
    "🧪 تقييم عميل",
    "📊 لوحة خدمة العملاء",
])

# ----------------------------------------------------------------------------
# 1) البحث برقم العميل
# ----------------------------------------------------------------------------
with tab_lookup:
    st.subheader("ابحث عن عميل برقمه")
    st.markdown("الداتا الاصطناعية مفيهاش أسماء عملاء خالص، فالبحث برقم العميل "
                "(CustomerID) اللي من 1 لـ 100,000. اكتب الرقم وهتلاقي بيانات العميل "
                "ودرجة الخطر والتوصية على طول.")

    if customers is None:
        st.error("ملف بيانات العملاء (`customers_scored.csv.gz`) مش موجود في الريبو.")
    else:
        high_example = example_customer(customers, "High")
        low_example = example_customer(customers, "Low")
        st.caption(
            f"البحث متاح على **{len(customers):,} عميل** — كل اللي اتقيّموا بالموديل، مش عينة. "
            f"جرّب مثلاً `{int(high_example['customer_id'])}` (خطر مرتفع) "
            f"أو `{int(low_example['customer_id'])}` (عميل مستقر)."
        )

        cid_raw = st.text_input("رقم العميل", placeholder=str(int(high_example["customer_id"])),
                                key="lookup_id")
        cid = parse_customer_id(cid_raw) if cid_raw.strip() else None

        if cid_raw.strip() and cid is None:
            st.error(f"**{cid_raw.strip()}** مش رقم عميل. الداتا مفيهاش أسماء، "
                     f"فاكتب رقم من 1 لـ 100,000 زي `{int(high_example['customer_id'])}`.")
        elif cid is not None:
            row = customers[customers["customer_id"] == cid]
            if row.empty:
                if 1 <= cid <= 100000:
                    st.error(f"العميل **{cid:,}** موجود في الداتا الأصلية، بس اتشال من التقييم "
                             f"لأن إجمالي مدفوعاته سالب (نفس فلترة النوتبوك 01: "
                             f"{stats['rows_dropped_negative_totalcharges']} صف).")
                else:
                    st.error(f"مفيش عميل بالرقم **{cid}**. الأرقام المتاحة من 1 لـ 100,000.")
            else:
                r = row.iloc[0]
                tenure = int(r["tenure"])
                monthly = float(r["monthly_charges"])
                contract = str(r["contract"])
                payment = str(r["payment_method"])
                total = float(r["total_charges"])

                record = pd.DataFrame([{
                    "Age": int(r["age"]), "Gender": str(r["gender"]), "Tenure": tenure,
                    "MonthlyCharges": monthly, "Contract": contract,
                    "PaymentMethod": payment, "TotalCharges": total,
                }])
                prob = float(model.predict_proba(add_features(record))[0][1])

                st.divider()
                col_record, col_result = st.columns([1, 1])
                with col_record:
                    st.subheader(f"👤 العميل {cid:,}")
                    st.markdown(
                        f"""
- **العمر:** {int(r['age'])} سنة
- **الجنس:** {GENDER_AR.get(str(r['gender']), r['gender'])}
- **مدة الاشتراك:** {tenure} شهر
- **الفاتورة الشهرية:** {monthly:,.2f}
- **إجمالي المدفوع:** {total:,.2f}
- **نوع العقد:** {CONTRACT_AR.get(contract, contract)}
- **طريقة الدفع:** {PAYMENT_AR.get(payment, payment)}
                        """
                    )
                    actual = int(r["actual_churn"])
                    st.caption("النتيجة الفعلية في الداتا: "
                               + ("ساب الخدمة فعلاً" if actual == 1 else "لسه معاه")
                               + " — دي الليبل اللي في الداتا، مش توقع الموديل، ومكتوبة للمقارنة بس.")
                with col_result:
                    st.subheader("🎯 نتيجة التقييم والتوصية")
                    show_result(prob, tenure, monthly, contract, payment)

# ----------------------------------------------------------------------------
# 2) تقييم عميل من الفورم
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
# 3) لوحة خدمة العملاء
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
        f"{stats['rows_dropped_negative_totalcharges']} صف بإجمالي مدفوعات سالب (زي النوتبوك 01)، "
        f"والبحث برقم العميل متاح على نفس الـ {stats['customers_scored']:,} عميل كلهم. "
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
