import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
import mlflow
import mlflow.sklearn
import dagshub


def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # 🔥 INIT DAGSHUB (ONLINE MLFLOW)
    dagshub.init(
        repo_owner="muhfauzan-chycn",
        repo_name="Telco_Churn_MLflow",
        mlflow=True
    )

    # Load data
    X = pd.read_csv(os.path.join(BASE_DIR, "telco_churn_preprocessing", "X.csv"))
    y = pd.read_csv(
        os.path.join(BASE_DIR, "telco_churn_preprocessing", "y.csv")
    )["Churn"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Model & grid
    model = LogisticRegression(max_iter=1000)
    param_grid = {
        "C": [0.01, 0.1, 1.0, 10],
        "class_weight": [None, "balanced"],
        "solver": ["liblinear"]
    }

    grid = GridSearchCV(
        model,
        param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1
    )

    with mlflow.start_run(run_name="LogReg_Tuned_DagsHub"):
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)

        # 🔥 Manual logging
        mlflow.log_params(grid.best_params_)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", roc_auc)

        # Confusion matrix as artifact
        cm = confusion_matrix(y_test, y_pred)
        cm_path = os.path.join(BASE_DIR, "confusion_matrix.npy")
        np.save(cm_path, cm)
        mlflow.log_artifact(cm_path)

        # Log model
        mlflow.sklearn.log_model(best_model, artifact_path="model")

        print("Best params:", grid.best_params_)
        print("ROC AUC:", roc_auc)


if __name__ == "__main__":
    main()
