import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)

# 1. Load preprocessed splits
data = joblib.load("train_test_data.joblib")
X_train = data["X_train"]
X_test = data["X_test"]
X_train_scaled = data["X_train_scaled"]
X_test_scaled = data["X_test_scaled"]
y_train = data["y_train"]
y_test = data["y_test"]

# 2. Define models (name -> (model, use_scaled_data))
models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, random_state=42),
        True,
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        False,
    ),
    "XGBoost": (
        XGBClassifier(
            n_estimators=100,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1,
        ),
        False,
    ),
}

results = []
best_model = None
best_name = None
best_f1 = -1.0

# 3. Train and evaluate each model
for name, (model, use_scaled) in models.items():
    print(f"\nTraining {name}...")
    X_tr = X_train_scaled if use_scaled else X_train
    X_te = X_test_scaled if use_scaled else X_test

    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results.append(
        {
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "ROC-AUC": round(auc, 4),
        }
    )

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_name = name

# 4. Print comparison table
results_df = pd.DataFrame(results).sort_values(by="F1", ascending=False)
print("\n--- Model Comparison ---")
print(results_df.to_string(index=False))

# 5. Save the best model
joblib.dump(
    {"model": best_model, "model_name": best_name, "feature_names": data["feature_names"]},
    "best_phishing_model.joblib",
)
print(f"\nBest model: {best_name} (F1 = {best_f1:.4f}) -> saved to best_phishing_model.joblib")
