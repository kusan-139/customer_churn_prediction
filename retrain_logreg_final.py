import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib

# Load original cleaned data
df = pd.read_csv("data/cleaned_data.csv")

# DROP TotalCharges to fix Multicollinearity completely!
X = df.drop(['Churn', 'TotalCharges'], axis=1)
y = (df['Churn'] == 'Yes').astype(int)

cat_cols = X.select_dtypes(include=['object']).columns.tolist()
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

# Train on FULL dataset for production
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# Save the updated scaler and feature names
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(X.columns.tolist(), "models/feature_names.pkl")

# Train Robust Logistic Regression
model = LogisticRegression(C=0.1, max_iter=1000, class_weight='balanced', random_state=42)
model.fit(X, y)

print(f"ROC-AUC on Training Data: {roc_auc_score(y, model.predict_proba(X)[:, 1]):.4f}")

# Save the model
joblib.dump(model, "models/best_model.pkl")
print("Saved Final Logistic Regression model to models/best_model.pkl")
