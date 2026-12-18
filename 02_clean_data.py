import pandas as pd

# 1. Load the raw dataset
df = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")
print("Original shape:", df.shape)

# 2. Drop duplicate rows (if any)
duplicates = df.duplicated().sum()
if duplicates > 0:
    df = df.drop_duplicates()
    print(f"Dropped {duplicates} duplicate rows.")
else:
    print("No duplicate rows found.")

# 3. Drop non-numeric identifier / raw text columns for baseline modeling
cols_to_drop = ["FILENAME", "URL", "Domain", "TLD", "Title"]
existing_drops = [c for c in cols_to_drop if c in df.columns]
df_clean = df.drop(columns=existing_drops)
print(f"Dropped columns: {existing_drops}")

# 4. Handle any remaining missing values (if present)
missing_total = df_clean.isnull().sum().sum()
if missing_total > 0:
    df_clean = df_clean.dropna()
    print(f"Dropped rows with missing values ({missing_total} total nulls).")
else:
    print("No missing values found.")

# 5. Verify target column and data types
print("\nTarget distribution (label):")
print(df_clean["label"].value_counts())

print("\nRemaining non-numeric columns:")
print(df_clean.select_dtypes(exclude=["number"]).columns.tolist())

print("\nCleaned shape:", df_clean.shape)

# 6. Save the cleaned dataset for the next steps
df_clean.to_csv("cleaned_phishing_dataset.csv", index=False)
print("\nSaved to cleaned_phishing_dataset.csv")
