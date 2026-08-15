import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

# Load original cleaned data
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
model = LogisticRegression(C=0.1, max_iter=1000, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

print(f"ROC-AUC: {roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]):.4f}")

print("\n--- Coefficients ---")
coef_df = pd.DataFrame({'Feature': X_train.columns, 'Coef': model.coef_[0]})
print(coef_df.sort_values('Coef', ascending=False))

# Test extreme prices
def test_price(price):
    test_dict = {
        'gender': 'Male', 'SeniorCitizen': 0, 'Partner': 'Yes', 'Dependents': 'Yes',
        'tenure': 30, 'Contract': 'One year', 'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Bank transfer (automatic)', 'MonthlyCharges': price,
        'PhoneService': 'Yes', 'MultipleLines': 'Yes', 'InternetService': 'Fiber optic',
        'OnlineSecurity': 'Yes', 'OnlineBackup': 'Yes', 'DeviceProtection': 'Yes',
        'TechSupport': 'Yes', 'StreamingTV': 'Yes', 'StreamingMovies': 'Yes'
    }
    df_test = pd.DataFrame([test_dict])
    df_test['MonthlyCharges'] = pd.to_numeric(df_test['MonthlyCharges'])
    df_encoded = pd.get_dummies(df_test)
    df_encoded = df_encoded.reindex(columns=X_train.columns, fill_value=0).astype(float)
    df_encoded[num_cols] = scaler.transform(df_encoded[num_cols])
    
    prob = model.predict_proba(df_encoded)[0][1]
    print(f"Monthly Charge: ${price} -> Churn Prob: {prob*100:.1f}%")

print("\n--- Extrapolation Test ---")
test_price(50)
test_price(100)
test_price(150)
test_price(500)
