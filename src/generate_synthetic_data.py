import pandas as pd
import os

def generate_synthetic_data():
    """
    Generates a synthetic dataset containing specific customer personas 
    for the 'Load Random Customer' dashboard feature.
    """
    data = [
        # Persona 1: High Risk (Month-to-month, Fiber Optic, No Tech Support, Short Tenure)
        ['Female', 0, 'No', 'No', 2, 'Yes', 'No', 'Fiber optic', 'No', 'No', 'No', 'No', 'Yes', 'Yes', 'Month-to-month', 'Yes', 'Electronic check', 90.00, 180.00],
        
        # Persona 2: Very Loyal (Two-year, DSL, High Tech Support, Long Tenure)
        ['Male', 0, 'Yes', 'Yes', 72, 'Yes', 'Yes', 'DSL', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'Two year', 'No', 'Credit card (automatic)', 85.50, 6150.00],
        
        # Persona 3: New Customer (Month-to-month, DSL, Basic Services)
        ['Female', 0, 'No', 'No', 1, 'Yes', 'No', 'DSL', 'No', 'No', 'No', 'No', 'No', 'No', 'Month-to-month', 'Yes', 'Mailed check', 45.00, 45.00],
        
        # Persona 4: Senior Citizen on Fiber (One-year, Fiber Optic)
        ['Male', 1, 'Yes', 'No', 30, 'Yes', 'Yes', 'Fiber optic', 'No', 'Yes', 'Yes', 'No', 'Yes', 'Yes', 'One year', 'Yes', 'Bank transfer (automatic)', 100.20, 3000.00],
        
        # Persona 5: Budget User (No internet, long tenure)
        ['Female', 0, 'Yes', 'Yes', 50, 'Yes', 'No', 'No', 'No internet service', 'No internet service', 'No internet service', 'No internet service', 'No internet service', 'No internet service', 'Two year', 'No', 'Mailed check', 20.00, 1000.00],
        
        # Persona 6: The "Repaired" Low Risk (One-year, Fiber Optic, All Addons, Realistic Price)
        ['Female', 0, 'Yes', 'Yes', 8, 'Yes', 'Yes', 'Fiber optic', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'One year', 'Yes', 'Bank transfer (automatic)', 115.00, 920.00]
    ]
    
    columns = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 
        'MonthlyCharges', 'TotalCharges'
    ]
    
    df = pd.DataFrame(data, columns=columns)
    
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/test_customer.csv", index=False)
    print("Synthetic test_customer.csv generated successfully!")

if __name__ == "__main__":
    generate_synthetic_data()
