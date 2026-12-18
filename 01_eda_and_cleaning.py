import pandas as pd

# Load the dataset
df = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")

# 1. Shape (rows, columns)
print("Shape:", df.shape)

# 2. First 5 rows
print("\n--- Head ---")
print(df.head())

# 3. Column names and data types
print("\n--- Info ---")
print(df.info())

# 4. Missing values per column
print("\n--- Missing Values ---")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 5. Duplicate rows
print("\n--- Duplicates ---")
print("Duplicate rows:", df.duplicated().sum())

# 6. Target column distribution (adjust 'label' if named differently)
if "label" in df.columns:
    print("\n--- Target Distribution ---")
    print(df["label"].value_counts(dropna=False))
