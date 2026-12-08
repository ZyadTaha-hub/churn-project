# Customer Churn Prediction — مشروع التخرج

مشروع تخرج DEPI / ITC — تراك Data Science & AI.
الهدف: التنبؤ بمغادرة العملاء (Churn) وتحويل النتيجة لتوصية إجرائية لفريق خدمة العملاء.

## التشغيل والديبلويمنت
```
pip install -r requirements.txt
streamlit run app.py
```
الديبلويمنت على Streamlit Community Cloud: ارفع الريبو، اختار `app.py` كـ main file، ثم Deploy.

## محتويات الريبو
| المسار | إيه ده |
|---|---|
| `app.py` | واجهة Streamlit للتنبؤ (المستخدم يدخل بيانات العميل ويطلع احتمالية المغادرة + الإجراء المقترح) |
| `artifacts/` | ملفات الموديل: `xgboost_model.joblib`، `standard_scaler.joblib`، `feature_columns.joblib` |
| `notebooks/KKBox_Churn_Modeling.ipynb` | النوتبوك الرئيسي: تحميل الداتا، تنظيف، Feature Engineering، فحص التسريب، EDA، تدريب ٤ موديلات + Baseline، ضبط العتبة، تفسير الموديل، MLflow |
| `notebooks/phases/` | المشروع مقسّم مراحل: 01 تنظيف، 02 EDA، 03 ميزات، 04 نمذجة، 05 تسجيل النتائج وتجهيز الداشبورد |
| `dashboard/retention_dashboard.py` | داشبورد Plotly/Streamlit لفريق الاحتفاظ بالعملاء |
| `training/build_artifacts.py` | السكربت اللي بيبني ملفات الموديل من الداتا الخام |
| `mlflow/mlflow_churn.db` | قاعدة MLflow: ٢١ تجربة و٦ موديلات مسجّلة |
| `docs/project-guide-ar.pdf` | دليل المشروع وشرح النتائج وأسئلة لجنة المناقشة |

## الداتا
الداتا الخام مش مرفوعة (حجمها ~١٦٠ ميجا). بتتحمّل من مسابقة KKBox Churn Prediction
(train_v2 و transactions_v2)، وبعدها شغّل `training/build_artifacts.py` لتوليد ملفات الموديل.

## نتائج الموديل المرفوع
| المقياس | القيمة |
|---|---|
| ROC-AUC | 0.9755 |
| PR-AUC | 0.8666 |
| Accuracy | 0.9792 |
| F1 | 0.8147 |

تدريب على عينة ٣٠٠,٠٠٠ عميل من `train_v2`، ٢٨٨,٤٢٤ صف بعد الدمج، ٢٦ ميزة.

## توزيع الأدوار (من النوتبوك)
- يوسف هانى: تحميل البيانات وفهمها، التنظيف، Feature Engineering
- محمد سعيد: فحص تسريب البيانات، تجهيز الموديل، تدريب وتقييم ٤ موديلات + Baseline، ضبط العتبة، تفسير الموديل
- محمود منير: التحليل الاستكشافي (EDA)، داشبورد خدمة العملاء، توصيات الاحتفاظ بالعملاء
