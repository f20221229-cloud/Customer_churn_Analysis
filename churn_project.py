from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


DATA_FILE = Path(__file__).resolve().with_name("churn.csv")


def load_and_prepare_data() -> tuple[pd.DataFrame, pd.Series]:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Place 'churn.csv' in the same folder as this script and run it again."
        )

    df = pd.read_csv(DATA_FILE)

    if "Churn" not in df.columns:
        raise KeyError("The dataset must contain a 'Churn' column.")

    df = df.copy()

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df = df.dropna().copy()
    if df.empty:
        raise ValueError("The dataset is empty after removing missing values.")

    df["Churn"] = df["Churn"].astype(str).str.strip().str.title().map({"Yes": 1, "No": 0})
    if df["Churn"].isna().any():
        raise ValueError("The 'Churn' column must contain only 'Yes' or 'No' values.")

    df = pd.get_dummies(df, drop_first=True)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    if X.empty:
        raise ValueError("No input features remain after preprocessing.")
    if y.nunique() < 2:
        raise ValueError("The target column must contain at least two classes.")

    return X, y


def main() -> None:
    X, y = load_and_prepare_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    print("Model Accuracy:", round(accuracy, 4))

    coefficients = pd.Series(model.coef_[0], index=X.columns)
    top_features = coefficients.reindex(coefficients.abs().sort_values(ascending=False).head(5).index)
    print("\nTop 5 features affecting churn:")
    print(top_features)


if __name__ == "__main__":
    main()
