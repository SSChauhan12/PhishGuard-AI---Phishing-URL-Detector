# PhishGuard AI — Phishing URL Detector

An end-to-end machine learning pipeline and Flask web application for classifying URLs as **Legitimate** or **Phishing**, trained on the **PhiUSIIL Phishing URL Dataset** (235,795 records).

## Project Structure

```text
Phishing-Detector/
├── 01_eda_and_cleaning.py        # Step 1: Load dataset, inspect shape, dtypes, nulls, and duplicates
├── 02_clean_data.py              # Step 2: Drop duplicates & non-numeric text columns; export cleaned CSV
├── 03_eda.py                     # Step 3: Class balance plot & top-15 feature correlation heatmap
├── 04_preprocess_and_split.py    # Step 4: Stratified 80/20 train-test split & StandardScaler
├── 05_train_and_evaluate.py      # Step 5: Train & compare Logistic Regression, Random Forest, XGBoost
├── app.py                        # Optional Streamlit prototype UI
├── flask_app.py                  # Flask backend API & web server
├── templates/
│   └── index.html                # Dark glassmorphism dashboard UI
├── class_distribution.png        # Generated EDA plot
├── correlation_heatmap.png       # Generated EDA plot
├── best_phishing_model.joblib    # Saved best model artifact (Random Forest)
├── scaler.joblib                 # Saved StandardScaler artifact
├── requirements.txt              # Python dependencies
├── .gitignore
└── README.md
