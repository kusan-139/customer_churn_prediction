import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import joblib
import os

def train_and_evaluate():
    # Load original cleaned data
    print("Loading original cleaned data...")
    df = pd.read_csv("data/cleaned_data.csv")

    # DROP TotalCharges to fix Multicollinearity
    X = df.drop(['Churn', 'TotalCharges'], axis=1)
    y = (df['Churn'] == 'Yes').astype(int)

    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # Train Logistic Regression with strong L2 penalty to further suppress multicollinearity
    print("Training Logistic Regression...")
    model = LogisticRegression(C=0.1, max_iter=1000, class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)

    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"ROC-AUC: {auc:.4f}")

    # Generate fresh classification report and coefficients
    from sklearn.metrics import classification_report
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/classification_report.txt", "w") as f:
        f.write("--- Final Logistic Regression ---\n")
        f.write(classification_report(y_test, model.predict(X_test)))
        
        f.write("\n\n--- Coefficients ---\n")
        coef_df = pd.DataFrame({'Feature': X_train.columns, 'Coef': model.coef_[0]})
        coef_df = coef_df.sort_values('Coef', ascending=False)
        f.write(coef_df.to_string())

    # Save everything for app.py
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/best_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(X_train.columns.tolist(), "models/feature_names.pkl")
    print("\nSaved best_model.pkl, scaler.pkl, and feature_names.pkl to models/")

if __name__ == "__main__":
    train_and_evaluate()
