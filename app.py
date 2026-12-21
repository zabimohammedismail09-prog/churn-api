from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Churn Prediction API")
model = joblib.load("models/model.pkl")

YesNo = Literal["Yes", "No"]
Net = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: Literal[0, 1] = 0
    Partner: YesNo = "No"
    Dependents: YesNo = "No"
    tenure: int = 2
    PhoneService: YesNo = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Net = "No"
    OnlineBackup: Net = "No"
    DeviceProtection: Net = "No"
    TechSupport: Net = "No"
    StreamingTV: Net = "No"
    StreamingMovies: Net = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: YesNo = "Yes"
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"] = "Electronic check"
    MonthlyCharges: float = 85.0
    TotalCharges: float = 170.0


@app.post("/predict")
def predict(customer: Customer):
    data = pd.DataFrame([customer.model_dump()])
    score = float(model.predict_proba(data)[0][1])
    risk = "High" if score >= 0.7 else "Medium" if score >= 0.4 else "Low"
    return {
        "churn": "Yes" if score >= 0.5 else "No",
        "risk": f"{risk} Risk",
        "probability": f"{score:.0%}",
    }