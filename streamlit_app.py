import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="KKBox Churn Predictor", page_icon="🎵", layout="wide")

BASE = Path(__file__).resolve().parent
ART_DIR = BASE / "artifacts"

@st.cache_resource
def load_assets():
    model = joblib.load(ART_DIR / "xgboost_model.joblib")
    scaler = joblib.load(ART_DIR / "standard_scaler.joblib")
    feature_cols = joblib.load(ART_DIR / "feature_columns.joblib")
    return model, scaler, feature_cols

model, scaler, feature_cols = load_assets()

st.title("🎵 نظام التنبؤ بمغادرة العملاء (KKBox Churn Prediction)")
st.markdown("أدخل بيانات اشتراك العميل وسجله التاريخي لتقييم احتمالية مغادرته وتحديد الإجراء المناسب فوراً.")
st.divider()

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
THRESHOLD = 0.90

with col_result:
    st.subheader("🎯 نتيجة التقييم والتوصية")
    st.metric(label="احتمالية مغادرة العميل (Churn Probability)", value=f"{churn_prob * 100:.1f}%")
    st.progress(churn_prob)

    if churn_prob >= THRESHOLD:
        st.error("🚨 **خطر مرتفع جداً (High Risk - سيغادر غالباً)**")
    elif churn_prob >= 0.30:
        st.warning("⚠️ **خطر متوسط (Medium Risk - يحتاج متابعة)**")
    else:
        st.success("✅ **عميل مستقر (Low Risk - سيجدد غالباً)**")

    st.markdown("### 💡 الإجراء المقترح لفريق خدمة العملاء:")
    if is_cancel == 1:
        st.info("📞 **مكالمة استعادة فورية (Win-back Call):** العميل قام بالإلغاء مؤخراً؛ يُنصح بعرض خصم خاص أو باقة تناسب استخدامه.")
    elif is_auto_renew == 0:
        st.info("📩 **رسالة تذكير + حافز:** التجديد التلقائي مغلق؛ أرسل تذكيراً قبل انتهاء الباقة مع مكافأة لتفعيل التجديد التلقائي.")
    elif payment_plan_days > 30:
        st.info("🎁 **عرض تجديد مبكر:** باقة طويلة بدون تجديد تلقائي؛ تواصل معه بعرض ولاء قبل انتهاء المدة.")
    elif n_transactions >= 3:
        st.info("🤝 **مكالمة اطمئنان:** تعدد المعاملات قد يشير لمشكلة في الدفع أو الباقة؛ تأكد من رضاه عن الخدمة.")
    else:
        st.info("🌟 **حفاظ عادي:** العميل في حالة مستقرة؛ أرسل له محتوى ومقترحات موسيقية مخصصة لزيادة تفاعله.")
