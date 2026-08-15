import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import joblib
import os

def engineer_features(filepath="data/cleaned_data.csv"):
    """
    Performs feature engineering:
    1. Splits data into features (X) and target (y).
    2. Encodes categorical variables.
    3. Scales numerical features.
    4. Handles class imbalance using SMOTE.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Cleaned dataset not found at {filepath}")
        
    df = pd.read_csv(filepath)
    
    # Target variable and drop TotalCharges (Multicollinearity fix)
    X = df.drop(['Churn', 'TotalCharges'], axis=1)
    y = df['Churn']
    
    # Label encode target
    le = LabelEncoder()
    y = le.fit_transform(y)
    
    # Identify numerical and categorical columns
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    # One-Hot Encode categorical variables
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    
    # Train-test split before SMOTE (to prevent data leakage)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale numerical features
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])
    
    # Do NOT use SMOTE. It hallucinates fake churners in high-dimensional space.
    # We will handle imbalance directly inside XGBoost using scale_pos_weight.
    
    # Save the preprocessed data and the scaler/encoder for later use
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    X_train.to_csv("data/X_train.csv", index=False)
    X_test.to_csv("data/X_test.csv", index=False)
    pd.DataFrame(y_train, columns=['Churn']).to_csv("data/y_train.csv", index=False)
    pd.DataFrame(y_test, columns=['Churn']).to_csv("data/y_test.csv", index=False)
    
    feature_names = X_train.columns.tolist()
    joblib.dump(feature_names, "models/feature_names.pkl")
    
    # Save preprocessing objects
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(le, "models/label_encoder.pkl")
    
    print("Feature engineering completed.")
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    engineer_features()
