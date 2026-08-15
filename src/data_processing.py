import pandas as pd
import numpy as np
import os

def load_data(filepath="data/Telco-Customer-Churn.csv"):
    """Loads the dataset."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    df = pd.read_csv(filepath)
    return df

def clean_data(df):
    """
    Cleans the dataset by handling missing values and correcting data types.
    """
    df = df.copy()
    
    # 1. Drop customerID as it's not useful for prediction
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
        
    # 2. TotalCharges is object type because of blank spaces. Convert to numeric.
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # 3. Handle missing values created by coercion
    # Since it's only a small number of rows (usually ~11 out of 7043), we can drop them
    df = df.dropna(subset=['TotalCharges'])
    
    # Reset index after dropping rows
    df = df.reset_index(drop=True)
    
    # 4. Standardize text columns (optional but good practice)
    # Convert 'No internet service' or 'No phone service' to 'No' for simplicity in some columns if desired,
    # but for now we leave them as distinct categories.
    
    return df

if __name__ == "__main__":
    df = load_data()
    print("Original shape:", df.shape)
    df_clean = clean_data(df)
    print("Cleaned shape:", df_clean.shape)
    print("Missing values after cleaning:")
    print(df_clean.isnull().sum().sum())
    
    # Save cleaned data
    os.makedirs("data", exist_ok=True)
    df_clean.to_csv("data/cleaned_data.csv", index=False)
    print("Cleaned data saved to data/cleaned_data.csv")
