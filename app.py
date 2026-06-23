import os
import pickle
import numpy as np
from statistics import mode
from flask import Flask, render_template, request

app = Flask(__name__)

# Load models and scaler
try:
    with open('modelrf.pkl', 'rb') as f:
        modelrf = pickle.load(f)
    with open('modeldt.pkl', 'rb') as f:
        modeldt = pickle.load(f)
    with open('modelknn.pkl', 'rb') as f:
        modelknn = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError:
    print("Warning: Model files not found. Please run train.py first.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Retrieve form data
        try:
            features = [
                float(request.form['age']),
                float(request.form['sex']),
                float(request.form['cp']),
                float(request.form['trestbps']),
                float(request.form['chol']),
                float(request.form['fbs']),
                float(request.form['restecg']),
                float(request.form['thalach']),
                float(request.form['exang']),
                float(request.form['oldpeak']),
                float(request.form['slope']),
                float(request.form['ca']),
                float(request.form['thal'])
            ]
            
            # Scale features
            features_scaled = scaler.transform([features])
            
            # Get predictions
            pred_rf = modelrf.predict(features_scaled)[0]
            pred_dt = modeldt.predict(features_scaled)[0]
            pred_knn = modelknn.predict(features_scaled)[0]
            
            # Majority vote
            ensemble_pred = mode([pred_rf, pred_dt, pred_knn])
            
            if ensemble_pred == 1:
                result = "POSITIVE"
                message = "We're sorry to inform you that our heart disease predictor has detected that you may have a high risk of heart disease. We strongly recommend that you seek medical attention as soon as possible."
                alert_type = "danger"
            else:
                result = "NEGATIVE"
                message = "We are happy to inform you that our heart disease predictor has not detected high risk signs. However, we recommend maintaining a healthy lifestyle and regular checkups."
                alert_type = "success"
                
            return render_template('result.html', result=result, message=message, alert_type=alert_type)
            
        except Exception as e:
            return f"An error occurred: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True)
