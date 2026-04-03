# Customer Churn Prediction

This project trains a logistic regression model to predict customer churn from a CSV dataset.

## Files

- `churn_project.py`: Loads the dataset, preprocesses features, trains the model, and prints model accuracy plus the top 5 churn-related features using model coefficients.
- `churn.csv`: Input dataset used by the script.

## Requirements

- Python 3.x
- `pandas`
- `scikit-learn`

Install dependencies with:

```bash
pip install pandas scikit-learn
```

## Dataset

The script expects a file named `churn.csv` in the same folder as `churn_project.py`.

Expected columns:

- `customerID`
- `gender`
- `SeniorCitizen`
- `tenure`
- `MonthlyCharges`
- `TotalCharges`
- `Contract`
- `InternetService`
- `PaymentMethod`
- `Churn`

The `Churn` column should contain `Yes` or `No`.

## Run

```bash
python churn_project.py
```

## Current Output

Example output from the current dataset:

```text
Model Accuracy: 0.6667

Top 5 features affecting churn:
TotalCharges        -0.068877
MonthlyCharges       0.005511
tenure              -0.002623
gender_Male          0.000336
Contract_One year   -0.000308
dtype: float64
```
