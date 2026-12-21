import pandas as pd

df = pd.read_csv("data/churn.csv")

# Convert text to numbers; blanks become missing, then 0
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Blank TotalCharges:", df["TotalCharges"].isnull().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# An ID doesn't help predict churn
df = df.drop(columns=["customerID"])

# Target: Yes = 1, No = 0
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

df.to_csv("data/clean_churn.csv", index=False)
print(df.shape)
print(df["Churn"].value_counts())