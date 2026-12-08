"""Score the sampled KKBox customers with the deployed artifacts.

Same sampling seed (42) and same 26-feature pipeline as training/build_artifacts.py,
so the scores line up with the model that ships in artifacts/.

Inputs are the two raw Kaggle archives the project was built from. Override the
paths with environment variables when they live somewhere else:

    CHURN_TRAIN=/path/train_v2.csv.zip \
    CHURN_TX=/path/transactions_v2.csv.zip \
    python score_customers.py

Output: customers_scored.csv.gz in the repo root, the table the app reads.
"""
import os
import time
import zipfile

import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
TX = os.environ.get("CHURN_TX", "/downloads/file-12a6b4de.bin")
TR = os.environ.get("CHURN_TRAIN", "/downloads/file-91c069ae.bin")
ART = os.path.join(HERE, "artifacts")
OUT = os.path.join(HERE, "customers_scored.csv.gz")
t0 = time.time()

with zipfile.ZipFile(TR) as z:
    lab = pd.read_csv(z.open('data/churn_comp_refresh/train_v2.csv'))
rng = np.random.default_rng(42)
keep_n = 300000
idx = rng.choice(len(lab), size=min(keep_n, len(lab)), replace=False)
keep = set(lab['msno'].values[idx])

usecols = ['msno', 'payment_method_id', 'payment_plan_days', 'plan_list_price', 'actual_amount_paid',
           'is_auto_renew', 'transaction_date', 'membership_expire_date', 'is_cancel']
chunks = []
with zipfile.ZipFile(TX) as z:
    for ch in pd.read_csv(z.open('data/churn_comp_refresh/transactions_v2.csv'), usecols=usecols, chunksize=250000):
        ch = ch[ch['msno'].isin(keep)]
        if len(ch):
            chunks.append(ch)
df = pd.concat(chunks, ignore_index=True)
del chunks
for c in ['transaction_date', 'membership_expire_date']:
    df[c] = pd.to_datetime(df[c], format='%Y%m%d')
for c in ['payment_method_id', 'payment_plan_days', 'plan_list_price', 'actual_amount_paid', 'is_auto_renew', 'is_cancel']:
    df[c] = pd.to_numeric(df[c], errors='coerce').astype('float32')
df = df.sort_values(['msno', 'transaction_date', 'membership_expire_date']).reset_index(drop=True)
df['discount'] = df['plan_list_price'] - df['actual_amount_paid']
df['price_per_day'] = np.where(df['payment_plan_days'] > 0,
                               df['actual_amount_paid'] / df['payment_plan_days'].replace(0, np.nan), 0).astype('float32')
by_user = df.groupby('msno', observed=True)
df['previous_plan_days'] = by_user['payment_plan_days'].shift(1)
df['plan_changed'] = ((df['previous_plan_days'].notna()) & (df['previous_plan_days'] != df['payment_plan_days'])).astype('int8')
by_user = df.groupby('msno', observed=True)
history = by_user.agg(
    n_transactions=('transaction_date', 'count'), n_cancels=('is_cancel', 'sum'),
    auto_renew_rate=('is_auto_renew', 'mean'), n_payment_methods=('payment_method_id', 'nunique'),
    n_plan_types=('payment_plan_days', 'nunique'), n_plan_changes=('plan_changed', 'sum'),
    avg_paid=('actual_amount_paid', 'mean'), total_paid=('actual_amount_paid', 'sum'),
    avg_discount=('discount', 'mean'), first_transaction=('transaction_date', 'min'))
history['cancel_rate'] = history['n_cancels'] / history['n_transactions']
latest = df.drop_duplicates('msno', keep='last').set_index('msno')
latest = latest[['payment_method_id', 'payment_plan_days', 'plan_list_price', 'actual_amount_paid',
                 'is_auto_renew', 'is_cancel', 'discount', 'price_per_day']]
features = history.join(latest)
features = features.reset_index()
del df, history, latest

model_df = lab.merge(features, on='msno', how='inner')
numeric_features = ['n_transactions', 'n_cancels', 'cancel_rate', 'auto_renew_rate', 'n_payment_methods',
                    'n_plan_types', 'n_plan_changes', 'avg_paid', 'total_paid', 'avg_discount',
                    'payment_plan_days', 'plan_list_price', 'actual_amount_paid', 'is_auto_renew',
                    'is_cancel', 'discount', 'price_per_day']
data = model_df.copy()
top_methods = data['payment_method_id'].value_counts().head(8).index
data['payment_method'] = np.where(data['payment_method_id'].isin(top_methods),
                                  'pm_' + data['payment_method_id'].astype(int).astype(str), 'pm_other')
X = pd.concat([data[numeric_features].astype('float32'),
               pd.get_dummies(data['payment_method'], dtype='int8')], axis=1)

model = joblib.load(f"{ART}/xgboost_model.joblib")
scaler = joblib.load(f"{ART}/standard_scaler.joblib")
cols = joblib.load(f"{ART}/feature_columns.joblib")
X = X.reindex(columns=cols, fill_value=0)
risk = model.predict_proba(scaler.transform(X))[:, 1]

out = pd.DataFrame({
    'customer_id': ['C%06d' % (i + 1) for i in range(len(data))],
    'risk_score': np.round(risk, 4),
    'risk_tier': np.where(risk >= 0.90, 'High', np.where(risk >= 0.30, 'Medium', 'Low')),
    'is_churn': data['is_churn'].astype(int).values,
    'n_transactions': data['n_transactions'].astype(int).values,
    'total_paid': np.round(data['total_paid'], 1).values,
    'avg_paid': np.round(data['avg_paid'], 1).values,
    'auto_renew': data['is_auto_renew'].astype(int).values,
    'cancelled_last': data['is_cancel'].astype(int).values,
    'plan_days': data['payment_plan_days'].astype(int).values,
    'payment_method_id': data['payment_method_id'].astype(int).values,
})
out.to_csv(OUT, index=False, compression='gzip')
print("rows", len(out), "tiers", out['risk_tier'].value_counts().to_dict())
print("actual churn by tier", out.groupby('risk_tier')['is_churn'].mean().round(3).to_dict())
print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB in %.1fs" % (time.time() - t0))
