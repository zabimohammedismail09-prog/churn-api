import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/clean_churn.csv")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, col in zip(axes[0], ["Contract", "InternetService"]):
    rate = df.groupby(col)["Churn"].mean() * 100
    print(rate.round(1), "\n")
    rate.plot(kind="bar", ax=ax, rot=0, title=f"Churn % by {col}")

for ax, col in zip(axes[1], ["tenure", "MonthlyCharges"]):
    sns.histplot(data=df, x=col, hue="Churn", ax=ax)

plt.tight_layout()
plt.savefig("notebooks/eda.png")
plt.show()