import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("cleaned_phishing_dataset.csv")

# 1. Class balance plot
plt.figure(figsize=(6, 4))
sns.countplot(x="label", data=df)
plt.title("Class Distribution (0 = Phishing, 1 = Legitimate)")
plt.tight_layout()
plt.savefig("class_distribution.png")
plt.close()

# 2. Top features correlated with the target label
corr = df.corr()["label"].drop("label").sort_values(key=abs, ascending=False)
print("--- Top 15 Features Correlated with label ---")
print(corr.head(15))

# 3. Correlation heatmap for top 15 features + label
top_cols = corr.head(15).index.tolist() + ["label"]
plt.figure(figsize=(12, 10))
sns.heatmap(df[top_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap (Top 15 Features)")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.close()

print("\nSaved class_distribution.png and correlation_heatmap.png")
