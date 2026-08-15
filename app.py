from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import os
import random
import io

app = Flask(__name__)

# Load models and preprocessing tools globally
try:
    MODEL = joblib.load("models/best_model.pkl")
    SCALER = joblib.load("models/scaler.pkl")
    FEATURE_NAMES = joblib.load("models/feature_names.pkl")
except Exception as e:
    print("Error loading models. Make sure you ran the training pipeline.")
    MODEL, SCALER, FEATURE_NAMES = None, None, None

def preprocess_data(df):
    """
    Applies the exact same preprocessing as in features.py
    """
    df = df.copy()
    
    # Convert numeric columns safely
    num_cols = ['SeniorCitizen', 'tenure', 'MonthlyCharges']
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            
    # Apply one-hot encoding
    df_encoded = pd.get_dummies(df)
    
    # Align columns with training data (add missing columns with 0)
    df_encoded = df_encoded.reindex(columns=FEATURE_NAMES, fill_value=0)
    
    # Convert booleans to float (pd.get_dummies creates bools, model expects float)
    df_encoded = df_encoded.astype(float)
    
    # Scale numerical columns
    df_encoded[num_cols] = SCALER.transform(df_encoded[num_cols])
    
    return df_encoded

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        # Convert dictionary to DataFrame (1 row)
        df = pd.DataFrame([data])
        
        # Preprocess
        X_processed = preprocess_data(df)
        
        # Predict
        prediction = MODEL.predict(X_processed)[0]
        probability = MODEL.predict_proba(X_processed)[0][1] if hasattr(MODEL, "predict_proba") else prediction
        
        result = {
            'churn_prediction': "Yes" if prediction == 1 else "No",
            'churn_probability': round(float(probability), 4)
        }
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict_bulk', methods=['POST'])
def predict_bulk():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
            
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
            
        # Read CSV
        stream = io.StringIO(file.stream.read().decode("UTF8"), newline=None)
        df = pd.read_csv(stream)
        
        # Drop customerID if it exists for prediction, but keep it for display
        predict_df = df.drop('customerID', axis=1, errors='ignore')
        
        # Preprocess and predict
        X_processed = preprocess_data(predict_df)
        predictions = MODEL.predict(X_processed)
        probabilities = MODEL.predict_proba(X_processed)[:, 1] if hasattr(MODEL, "predict_proba") else predictions
        
        # Append results
        df['Churn_Prediction'] = ["Yes" if p == 1 else "No" for p in predictions]
        df['Churn_Probability'] = [round(float(p), 4) for p in probabilities]
        
        # Return as JSON list of dicts for the data table
        return jsonify(df.to_dict(orient='records'))
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/get_random_customer', methods=['GET'])
def get_random_customer():
    try:
        filepath = "data/test_customer.csv"
        if not os.path.exists(filepath):
            return jsonify({'error': 'Synthetic data not found'}), 404
            
        df = pd.read_csv(filepath)
        random_row = df.sample(n=1).iloc[0].to_dict()
        return jsonify(random_row)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5001)
