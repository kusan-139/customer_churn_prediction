# Customer Churn Prediction & Retention Engine 📊

![Churn Prediction](https://img.shields.io/badge/Status-Complete-success)
![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-Web%20App-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-blueviolet)

An enterprise-grade Customer Churn Prediction platform featuring a modern web dashboard and a highly robust, mathematically-sound Machine Learning engine. 

This project goes beyond simple model execution by strictly evaluating model outputs against real-world business logic and addressing deep data science pitfalls like Multicollinearity and SMOTE Hallucinations, all while offering Explainable AI (SHAP) insights.

## 🎯 Project Objective
Customer churn is a critical metric for subscription-based businesses. Retaining an existing customer is significantly cheaper than acquiring a new one. This project provides a beautiful, interactive UI for stakeholders to test hypothetical customer profiles and upload bulk CSVs to identify high-risk customers before they leave.

## 🛠️ Tech Stack & Tools
- **Backend & API:** `Flask`
- **Data Manipulation:** `pandas`, `numpy`
- **Visualization & Explainability:** `matplotlib`, `seaborn`, `shap`
- **Machine Learning:** `scikit-learn`
- **Frontend:** HTML5, Vanilla CSS (Custom Variables/Themes), JavaScript

## ✨ Key Features
- **Modern Web Dashboard:** Beautiful UI featuring multiple professional CSS themes (Glassmorphism, Financial Editorial, Swiss Utilitarian, Organic Minimalism).
- **Interactive Single Prediction:** Manually tweak customer parameters and watch the churn probability update instantly.
- **Bulk CSV Analysis & Export:** Upload datasets, receive a fully processed prediction table, and instantly download the results to CSV.
- **Synthetic Data Generator:** "Load Random Customer" button to instantly test logically-sound generated personas.

## 🧠 The Machine Learning Journey (Architecture)
Building a model that "scores high" is easy. Building a model that makes logical business sense is hard. Here is how the ML architecture evolved:

1. **Handling Missing Values:** Cleaned raw data by handling empty strings in `TotalCharges`.
2. **The Multicollinearity Trap:** Initially, a Logistic Regression model failed catastrophically (predicting 0.7% churn for obvious high-risk customers) because `TotalCharges` is highly correlated with `MonthlyCharges * tenure`. 
3. **The SMOTE Hallucination:** We switched to tree-based models and balanced the dataset using SMOTE. However, SMOTE created synthetic high-risk customers in the premium tier, blurring the decision boundaries and causing massive false positives.
4. **The Final Solution (Robust Logistic Regression):** We dropped `TotalCharges` to completely eliminate multicollinearity and discarded SMOTE to prevent data hallucination. The final model is a purely data-driven, robust Logistic Regression. It excels at **Linear Extrapolation** (smoothly scaling churn risk up if a user inputs an outrageous price like $500/month) and perfectly captures logical business rules.

## 📂 Project Structure
```text
Customer-Churn-Prediction/
│
├── app.py              # Flask Backend & API Endpoints
├── data/               # Raw, processed, and synthetic datasets
├── notebooks/          # Exploratory Data Analysis (EDA) notebooks
├── src/                # Source code for data processing, features, and training
│   ├── download_data.py
│   ├── data_processing.py
│   ├── eda.py
│   ├── features.py
│   └── train.py
├── models/             # Saved models, scalers, encoders
├── outputs/            # Evaluation reports, prediction CSVs
├── images/             # Visualizations (EDA plots, SHAP plots)
├── static/             # CSS and JavaScript for the Dashboard
├── templates/          # HTML files (index.html)
├── main.py             # Script for predicting new customers & generating SHAP
└── requirements.txt    # Python dependencies
```

## 🚀 How to Run the Project

1. **Clone the repository and navigate to the project directory**
   ```bash
   git clone <your-repo-url>
   cd Customer-Churn-Prediction
   ```

2. **Set up the virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the Data Pipeline step-by-step**
   ```bash
   # Step 1: Download the dataset
   python src/download_data.py
   
   # Step 2: Clean the data
   python src/data_processing.py
   
   # Step 3: Generate EDA Visualizations (check the images/ folder)
   python src/eda.py
   
   # Step 4: Engineer features (creates training/testing sets)
   python src/features.py
   
   # Step 5: Train models and evaluate
   python src/train.py
   
   # Step 6: Run simulation on unseen data and generate SHAP explanations
   python main.py
   ```

4. **Start the Flask Web Dashboard**
   ```bash
   python app.py
   ```
   Open your web browser and go to: **http://127.0.0.1:5001**

---
*Built by [Kusan Chakraborty](https://github.com/kusan-139)*
