import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import mlflow
import mlflow.sklearn


def main():
    # Base directory (folder modelling.py berada)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # Load data (AMAN dari mana pun dijalankan)
    X = pd.read_csv(os.path.join(BASE_DIR, "telco_churn_preprocessing", "X.csv"))
    y = pd.read_csv(
        os.path.join(BASE_DIR, "telco_churn_preprocessing", "y.csv")
    )["Churn"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # MLflow autolog
    mlflow.autolog()

    with mlflow.start_run(run_name="LogReg_Basic"):
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        print("Accuracy:", acc)
        print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
