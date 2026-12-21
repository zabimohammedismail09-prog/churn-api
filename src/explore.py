import pandas as pd

df = pd.read_csv("data/churn.csv")

print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
print(df["Churn"].value_counts(normalize=True))