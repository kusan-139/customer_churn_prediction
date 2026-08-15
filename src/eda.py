import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_eda(filepath="data/cleaned_data.csv"):
    if not os.path.exists(filepath):
        print(f"Data not found at {filepath}")
        return
        
    df = pd.read_csv(filepath)
    os.makedirs("images", exist_ok=True)
    
    # 1. Target Variable Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='Churn')
    plt.title('Target Variable Distribution (Churn)')
    plt.tight_layout()
    plt.savefig('images/churn_distribution.png')
    plt.close()
    
    # 2. Tenure vs Churn
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x='tenure', hue='Churn', kde=True)
    plt.title('Tenure Distribution by Churn')
    plt.tight_layout()
    plt.savefig('images/tenure_vs_churn.png')
    plt.close()
    
    # 3. Monthly Charges vs Churn
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x='MonthlyCharges', hue='Churn', kde=True)
    plt.title('Monthly Charges Distribution by Churn')
    plt.tight_layout()
    plt.savefig('images/monthly_charges_vs_churn.png')
    plt.close()
    
    # 4. Contract Type vs Churn
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='Contract', hue='Churn')
    plt.title('Contract Type vs Churn')
    plt.tight_layout()
    plt.savefig('images/contract_vs_churn.png')
    plt.close()
    
    # 5. Correlation Heatmap (Numerical features)
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap (Numerical Features)')
    plt.tight_layout()
    plt.savefig('images/correlation_heatmap.png')
    plt.close()
    
    print("EDA Visualizations generated and saved to images/")

if __name__ == "__main__":
    run_eda()
