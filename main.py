import pandas as pd
import joblib
import os
import shap
import matplotlib.pyplot as plt

def run_prediction_simulation():
    """
    Simulates predicting churn for new/unseen data.
    """
    print("Loading pre-trained models and preprocessors...")
    if not os.path.exists("models/best_model.pkl"):
        print("Model not found. Please run the training pipeline first.")
        return
        
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    # For a real pipeline, we'd also load the OneHotEncoder if we used one instead of pd.get_dummies,
    # but since we used pd.get_dummies, we'll align columns with feature_names.pkl
    feature_names = joblib.load("models/feature_names.pkl")
    
    # Simulate new data (taking top 5 rows from X_test)
    X_test = pd.read_csv("data/X_test.csv")
    new_data = X_test.head(5).copy()
    
    print("\n--- Simulating Predictions for New Customers ---")
    predictions = model.predict(new_data)
    predict_probs = model.predict_proba(new_data)[:, 1] if hasattr(model, "predict_proba") else predictions
    
    results = new_data.copy()
    results['Churn_Prediction'] = predictions
    results['Churn_Probability'] = predict_probs
    
    # Print results clearly
    for i, row in results.iterrows():
        churn_status = "Yes" if row['Churn_Prediction'] == 1 else "No"
        print(f"Customer {i+1} - Churn Prediction: {churn_status} (Probability: {row['Churn_Probability']:.2f})")
        
    os.makedirs("outputs", exist_ok=True)
    results.to_csv("outputs/predictions.csv", index=False)
    print("\nPredictions saved to outputs/predictions.csv")
    
    # SHAP Explanation for the first customer
    print("\nGenerating SHAP explanation for Customer 1...")
    explainer = shap.TreeExplainer(model) if type(model).__name__ in ['RandomForestClassifier', 'XGBClassifier'] else shap.LinearExplainer(model, X_test)
    shap_values = explainer.shap_values(new_data)
    
    shap.initjs()
    plt.figure()
    
    # Handle different SHAP value formats for binary classification
    if isinstance(shap_values, list):
        shap_val = shap_values[1][0] # class 1
    else:
        # Some models return 2D array, XGBoost often returns 2D (samples, features)
        if len(shap_values.shape) == 3:
            shap_val = shap_values[0,:,1]
        else:
            shap_val = shap_values[0]
            
    # Try to generate waterfall plot, fallback to bar if issues
    try:
        # Create an Explanation object
        exp = shap.Explanation(values=shap_val, base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) or isinstance(explainer.expected_value, np.ndarray) else explainer.expected_value, data=new_data.iloc[0].values, feature_names=new_data.columns)
        shap.waterfall_plot(exp, show=False)
    except Exception as e:
        shap.summary_plot(shap_values, new_data, show=False, plot_type="bar")
        
    os.makedirs("images", exist_ok=True)
    plt.savefig("images/shap_explanation_customer_1.png", bbox_inches='tight')
    plt.close()
    print("SHAP explanation saved to images/shap_explanation_customer_1.png")

if __name__ == "__main__":
    run_prediction_simulation()
