import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def preprocess_data(input_path, output_path):
    df = pd.read_csv(input_path)

    df = df.drop(columns=["customerID"])

    df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"])
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    le = LabelEncoder()
    y = le.fit_transform(y)

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [col for col in X.columns if col not in num_cols]

    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])

    os.makedirs(output_path, exist_ok=True)

    X.to_csv(os.path.join(output_path, "X.csv"), index=False)
    pd.Series(y, name="Churn").to_csv(os.path.join(output_path, "y.csv"), index=False)

    return X, y


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    preprocess_data(
        input_path=os.path.join(
            BASE_DIR, "..", "telco_churn_raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        ),
        output_path=os.path.join(BASE_DIR, "telco_churn_preprocessing")
    )
