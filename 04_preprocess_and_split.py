import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# 1. Load cleaned dataset
df = pd.read_csv("cleaned_phishing_dataset.csv")

X = df.drop(columns=["label"])
y = df["label"]

# 2. Train/Test Split (80/20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("Train class ratio:\n", y_train.value_counts(normalize=True))
print("Test class ratio:\n", y_test.value_counts(normalize=True))

# 3. Scale features (fit ONLY on X_train to prevent data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Save processed artifacts for Step 5 (Model Training)
joblib.dump(
    {
        "X_train": X_train,
        "X_test": X_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": X.columns.tolist(),
    },
    "train_test_data.joblib",
)
joblib.dump(scaler, "scaler.joblib")

print("\nSaved train_test_data.joblib and scaler.joblib")
