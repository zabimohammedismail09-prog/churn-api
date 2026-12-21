# Telecom Customer Churn Prediction

Predicts whether a telecom customer is likely to leave, so the retention team can contact them early.

**Live API:** https://churn-api-5twz.onrender.com/docs

## Steps
1. Data cleaning
2. Exploratory data analysis
3. Feature engineering (scaling and one-hot encoding)
4. Train/test split (80/20)
5. Model comparison (Logistic Regression and Random Forest)
6. Model saved as a .pkl file
7. FastAPI with a POST /predict endpoint
8. Deployment on Render

## Results (test set)
- Accuracy: 76%
- Churn recall: 78%
- Churn precision: 54%
- Churn F1 score: 0.64

## Key findings
- Fiber optic customers churn the most (41.9%).
- Two-year contract customers rarely churn (2.8%).

## Run locally
    pip install -r requirements.txt
    python src/clean.py
    python src/train.py
    uvicorn app:app

Create a `models` folder before training if it does not exist.
