import json, os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

RAW = os.environ.get("SYNTHETIC_CSV", "synthetic_customer_churn_100k.csv")
OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT + "/artifacts", exist_ok=True)

df = pd.read_csv(RAW)
print("raw shape", df.shape)
print("negative TotalCharges:", int((df["TotalCharges"] < 0).sum()))

clean = df[df["TotalCharges"] >= 0].copy()
clean["Churn"] = clean["Churn"].map({"No": 0, "Yes": 1})
print("clean shape", clean.shape, "churn rate", round(clean["Churn"].mean(), 4))

def add_features(data):
    data = data.copy()
    data["IsFirstYear"] = (data["Tenure"] <= 12).astype(int)
    data["HighCharge"] = (data["MonthlyCharges"] > 90).astype(int)
    data["IsMonthToMonth"] = (data["Contract"] == "Month-to-month").astype(int)
    data["RiskCombo"] = data["IsFirstYear"] * data["HighCharge"] * data["IsMonthToMonth"]
    data["TenureGroup"] = pd.cut(data["Tenure"], [0, 6, 12, 24, 48, 72],
                                 labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
    return data

model_df = add_features(clean.drop(columns="CustomerID"))
X = model_df.drop(columns="Churn")
y = model_df["Churn"]
print("feature columns:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

preprocess = ColumnTransformer([
    ("scale", StandardScaler(), ["Age", "Tenure", "MonthlyCharges", "TotalCharges"]),
    ("order", OrdinalEncoder(categories=[["Month-to-month", "One year", "Two year"],
                                         ["0-6", "7-12", "13-24", "25-48", "49-72"]]),
     ["Contract", "TenureGroup"]),
    ("onehot", OneHotEncoder(drop="first"), ["Gender", "PaymentMethod"]),
], remainder="passthrough")

classifiers = {
    "Dummy": DummyClassifier(strategy="most_frequent"),
    "LogisticRegression": LogisticRegression(class_weight="balanced", max_iter=1000),
    "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                           class_weight="balanced", n_jobs=-1, random_state=42),
    "GradientBoosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                                       max_depth=4, class_weight="balanced",
                                                       random_state=42),
}

results, pipes, probs = {}, {}, {}
for name, clf in classifiers.items():
    pipe = Pipeline([("prep", preprocess), ("model", clf)])
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    pipes[name], probs[name] = pipe, prob
    results[name] = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, prob), 4),
    }
    print(name, results[name])

cv = cross_val_score(pipes["GradientBoosting"], X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1)
print("GB CV AUC %.4f +/- %.4f" % (cv.mean(), cv.std()))
print("GB train AUC %.4f" % roc_auc_score(y_train, pipes["GradientBoosting"].predict_proba(X_train)[:, 1]))

best = pipes["GradientBoosting"]
joblib.dump(best, OUT + "/artifacts/churn_pipeline.joblib")
print("model size KB:", round(os.path.getsize(OUT + "/artifacts/churn_pipeline.joblib") / 1024, 1))

# ---- scoring every cleaned customer
scored = clean.copy()
feats = add_features(scored.drop(columns=["CustomerID", "Churn"]))
scored["TenureGroup"] = feats["TenureGroup"].values
scored["RiskScore"] = best.predict_proba(feats)[:, 1]
scored["RiskTier"] = pd.cut(scored["RiskScore"], [0, 0.40, 0.65, 1.0],
                            labels=["Low", "Medium", "High"], include_lowest=True)
scored["MonthlyValue"] = scored["MonthlyCharges"]
scored["ChurnBin"] = scored["Churn"]

tiers = (scored.groupby("RiskTier", observed=True)
         .agg(customers=("ChurnBin", "size"), actual_churn=("ChurnBin", "mean"),
              monthly_revenue=("MonthlyCharges", "sum")).reset_index())
tiers["RiskTier"] = tiers["RiskTier"].astype(str)
print(tiers)

high = scored[scored["RiskTier"] == "High"]
by_contract = (scored.groupby("Contract")["ChurnBin"].agg(["mean", "size"]).reset_index())
by_contract.columns = ["contract", "churn_rate", "customers"]
by_tenure = scored.copy()
by_tenure["TenureGroup"] = by_tenure["TenureGroup"].astype(str)
by_ten = (by_tenure.groupby("TenureGroup")["ChurnBin"].agg(["mean", "size"]).reset_index())
by_ten.columns = ["tenure_group", "churn_rate", "customers"]

top = scored.sort_values(["RiskScore", "MonthlyCharges"], ascending=[False, False]).head(500)
top_records = [{
    "customer_id": int(r.CustomerID),
    "risk_score": round(float(r.RiskScore), 4),
    "risk_tier": r.RiskTier,
    "age": int(r.Age), "gender": r.Gender, "tenure": int(r.Tenure),
    "monthly_charges": round(float(r.MonthlyCharges), 2),
    "total_charges": round(float(r.TotalCharges), 2),
    "contract": r.Contract, "payment_method": r.PaymentMethod,
    "actual_churn": int(r.Churn),
} for r in top.itertuples()]

stats = {
    "source_rows": int(len(df)),
    "rows_dropped_negative_totalcharges": int((df["TotalCharges"] < 0).sum()),
    "customers_scored": int(len(scored)),
    "churn_rate": round(float(scored["ChurnBin"].mean()), 4),
    "high_risk_customers": int(len(high)),
    "high_risk_share": round(float(len(high) / len(scored)), 4),
    "medium_risk_customers": int((scored["RiskTier"] == "Medium").sum()),
    "low_risk_customers": int((scored["RiskTier"] == "Low").sum()),
    "monthly_revenue_at_risk": round(float(high["MonthlyCharges"].sum()), 2),
    "monthly_revenue_total": round(float(scored["MonthlyCharges"].sum()), 2),
    "avg_tenure_high": round(float(high["Tenure"].mean()), 2),
    "tier_thresholds": {"High": 0.65, "Medium": 0.40},
    "by_tier": [{"tier": r.RiskTier, "customers": int(r.customers),
                 "churn_rate": round(float(r.actual_churn), 4),
                 "monthly_revenue": round(float(r.monthly_revenue), 2)} for r in tiers.itertuples()],
    "by_contract": [{"contract": r.contract, "customers": int(r.customers),
                     "churn_rate": round(float(r.churn_rate), 4)} for r in by_contract.itertuples()],
    "by_tenure_group": [{"tenure_group": r.tenure_group, "customers": int(r.customers),
                         "churn_rate": round(float(r.churn_rate), 4)} for r in by_ten.itertuples()],
    "model_comparison": results,
    "chosen_model": "HistGradientBoosting (Pipeline: ColumnTransformer + HistGradientBoostingClassifier)",
    "test_roc_auc": results["GradientBoosting"]["roc_auc"],
    "top50": top_records[:50],
}
with open(OUT + "/dashboard_stats.json", "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=1)

pd.DataFrame(top_records).to_csv(OUT + "/call_list.csv", index=False)
print("stats size KB:", round(os.path.getsize(OUT + "/dashboard_stats.json")/1024, 1))
print("call list size KB:", round(os.path.getsize(OUT + "/call_list.csv")/1024, 1))
print(json.dumps({k: v for k, v in stats.items() if k not in ("top50","by_tier","by_contract","by_tenure_group","model_comparison")}, ensure_ascii=False, indent=1))
