import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("data/clean_churn.csv")
X = df.drop(columns=["Churn"])
y = df["Churn"]

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

# Feature engineering: scale numbers, encode text
prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=42),
}

scores, pipes = {}, {}
for name, model in models.items():
    pipes[name] = Pipeline([("prep", prep), ("model", model)])
    scores[name] = cross_val_score(pipes[name], X_train, y_train, cv=5, scoring="f1").mean()
    print(name, "F1:", round(scores[name], 3))

best = max(scores, key=scores.get)
pipe = pipes[best].fit(X_train, y_train)

print("\nBest model:", best)
print(classification_report(y_test, pipe.predict(X_test)))

joblib.dump(pipe, "models/model.pkl")
print("Saved models/model.pkl")