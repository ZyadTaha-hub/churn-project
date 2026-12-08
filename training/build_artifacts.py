import zipfile, json, time, os
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score
from xgboost import XGBClassifier

t0=time.time()
TX="/downloads/file-12a6b4de.bin"; TR="/downloads/file-91c069ae.bin"
OUT="/downloads/build/artifacts"; os.makedirs(OUT, exist_ok=True)

with zipfile.ZipFile(TR) as z:
    lab = pd.read_csv(z.open('data/churn_comp_refresh/train_v2.csv'))
print("labels", lab.shape, flush=True)

rng = np.random.default_rng(42)
keep_n = 300000
idx = rng.choice(len(lab), size=min(keep_n,len(lab)), replace=False)
keep = set(lab['msno'].values[idx])
print("sampled customers", len(keep), flush=True)

usecols=['msno','payment_method_id','payment_plan_days','plan_list_price','actual_amount_paid',
         'is_auto_renew','transaction_date','membership_expire_date','is_cancel']
chunks=[]
with zipfile.ZipFile(TX) as z:
    for ch in pd.read_csv(z.open('data/churn_comp_refresh/transactions_v2.csv'), usecols=usecols, chunksize=250000):
        ch = ch[ch['msno'].isin(keep)]
        if len(ch): chunks.append(ch)
df = pd.concat(chunks, ignore_index=True); del chunks
print("transactions subset", df.shape, flush=True)

for c in ['transaction_date','membership_expire_date']:
    df[c]=pd.to_datetime(df[c], format='%Y%m%d')
for c in ['payment_method_id','payment_plan_days','plan_list_price','actual_amount_paid','is_auto_renew','is_cancel']:
    df[c]=pd.to_numeric(df[c], errors='coerce').astype('float32')

df = df.sort_values(['msno','transaction_date','membership_expire_date']).reset_index(drop=True)
df['discount'] = df['plan_list_price'] - df['actual_amount_paid']
df['price_per_day'] = np.where(df['payment_plan_days']>0,
                               df['actual_amount_paid']/df['payment_plan_days'].replace(0,np.nan), 0).astype('float32')
by_user = df.groupby('msno', observed=True)
df['previous_plan_days'] = by_user['payment_plan_days'].shift(1)
df['plan_changed'] = ((df['previous_plan_days'].notna()) & (df['previous_plan_days']!=df['payment_plan_days'])).astype('int8')

by_user = df.groupby('msno', observed=True)
history = by_user.agg(
    n_transactions=('transaction_date','count'),
    n_cancels=('is_cancel','sum'),
    auto_renew_rate=('is_auto_renew','mean'),
    n_payment_methods=('payment_method_id','nunique'),
    n_plan_types=('payment_plan_days','nunique'),
    n_plan_changes=('plan_changed','sum'),
    avg_paid=('actual_amount_paid','mean'),
    total_paid=('actual_amount_paid','sum'),
    avg_discount=('discount','mean'),
    first_transaction=('transaction_date','min'),
)
history['cancel_rate'] = history['n_cancels']/history['n_transactions']

latest = df.drop_duplicates('msno', keep='last').set_index('msno')
latest = latest[['payment_method_id','payment_plan_days','plan_list_price','actual_amount_paid',
                 'is_auto_renew','is_cancel','discount','price_per_day','transaction_date','membership_expire_date']]
features = history.join(latest)
del history, latest
features['membership_length'] = (features['membership_expire_date']-features['transaction_date']).dt.days.clip(-60,1100)
DATA_END = pd.Timestamp('2017-03-31')
features['days_to_expiry'] = (features['membership_expire_date']-DATA_END).dt.days.clip(-60,1100)
features['days_since_last_txn'] = (DATA_END-features['transaction_date']).dt.days
features['days_since_first_txn'] = (DATA_END-features['first_transaction']).dt.days
features = features.reset_index()
del df

model_df = lab.merge(features, on='msno', how='inner')
del features, lab
print("model_df", model_df.shape, "churn %.4f"%model_df['is_churn'].mean(), flush=True)

numeric_features = ['n_transactions','n_cancels','cancel_rate','auto_renew_rate','n_payment_methods',
                    'n_plan_types','n_plan_changes','avg_paid','total_paid','avg_discount',
                    'payment_plan_days','plan_list_price','actual_amount_paid','is_auto_renew',
                    'is_cancel','discount','price_per_day']
data = model_df.copy(); del model_df
top_methods = data['payment_method_id'].value_counts().head(8).index
data['payment_method'] = np.where(data['payment_method_id'].isin(top_methods),
                                  'pm_'+data['payment_method_id'].astype(int).astype(str), 'pm_other')
X = pd.concat([data[numeric_features].astype('float32'),
               pd.get_dummies(data['payment_method'], dtype='int8')], axis=1)
y = data['is_churn'].astype('int8')
feature_columns = list(X.columns)
print("features", X.shape, flush=True)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
scaler = StandardScaler()
Xtr_s = scaler.fit_transform(Xtr).astype('float32'); Xte_s = scaler.transform(Xte).astype('float32')

model = XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.1, subsample=0.8,
                      colsample_bytree=0.8, tree_method='hist', eval_metric='auc',
                      n_jobs=1, random_state=42)
model.fit(Xtr_s, ytr)
prob = model.predict_proba(Xte_s)[:,1]; pred=(prob>=0.5).astype(int)
metrics = {"roc_auc": float(roc_auc_score(yte,prob)), "pr_auc": float(average_precision_score(yte,prob)),
           "accuracy": float(accuracy_score(yte,pred)), "f1": float(f1_score(yte,pred))}
print("METRICS", json.dumps(metrics), flush=True)

joblib.dump(model, f"{OUT}/xgboost_model.joblib", compress=3)
joblib.dump(scaler, f"{OUT}/standard_scaler.joblib", compress=3)
joblib.dump(feature_columns, f"{OUT}/feature_columns.joblib", compress=3)
json.dump({"metrics":metrics,"customers_sampled":len(keep),"features":feature_columns},
          open("/downloads/build/metrics.json","w"), indent=2)
print("DONE in %.1fs"%(time.time()-t0), flush=True)
