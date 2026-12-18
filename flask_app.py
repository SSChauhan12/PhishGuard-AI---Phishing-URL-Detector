from flask import Flask, render_template, jsonify, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and sample dataset
artifact = joblib.load("best_phishing_model.joblib")
model = artifact["model"]
model_name = artifact["model_name"]
feature_names = artifact["feature_names"]

df = pd.read_csv("cleaned_phishing_dataset.csv")
sample_df = df.sample(n=100, random_state=42).reset_index(drop=True)

@app.route("/")
def home():
    return render_template("index.html", model_name=model_name, total_samples=len(sample_df))

@app.route("/api/sample/<int:idx>")
def get_sample(idx):
    idx = max(0, min(idx, len(sample_df) - 1))
    row = sample_df.iloc[idx]
    # Pick a clean subset of interesting features to display in the UI
    display_cols = [
        "URLLength", "DomainLength", "IsDomainIP", "URLSimilarityIndex",
        "NoOfSubDomain", "HasObfuscation", "NoOfDegitsInURL",
        "IsHTTPS", "HasTitle", "HasFavicon", "HasHiddenFields",
        "URLTitleMatchScore"
    ]
    features = {col: round(float(row[col]), 4) for col in display_cols if col in row}
    return jsonify({
        "index": idx,
        "features": features,
        "actual_label": int(row["label"])
    })

@app.route("/api/predict/<int:idx>", methods=["POST"])
def predict(idx):
    idx = max(0, min(idx, len(sample_df) - 1))
    row = sample_df.iloc[[idx]]
    X_input = row[feature_names]

    pred = int(model.predict(X_input)[0])
    proba = model.predict_proba(X_input)[0]
    confidence = round(float(proba[pred]) * 100, 2)
    actual_label = int(row["label"].values[0])

    return jsonify({
        "prediction": pred,
        "label_text": "Legitimate" if pred == 1 else "Phishing",
        "confidence": confidence,
        "actual_label": actual_label,
        "actual_text": "Legitimate" if actual_label == 1 else "Phishing",
        "is_match": pred == actual_label
    })

if __name__ == "__main__":
    app.run(debug=True)
