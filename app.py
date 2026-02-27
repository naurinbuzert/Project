from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

# Load model
model = joblib.load('logistic.pkl')

@app.route('/')
def home():
    return render_template('loan.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = [
        int(request.form['Age']),
        int(request.form['Gender']),
        int(request.form['Education']),
        float(request.form['Income']),
        int(request.form['Emp_exp']),
        int(request.form['Home_ownership']),
        int(request.form['loan_amnt']),
        int(request.form['loan_intent']),
        float(request.form['loan_int_rate']),
        float(request.form['loan_percent_income']),
        int(request.form['cb_person_cred_hist_length']),
        float(request.form['credit_score']),
        int(request.form['previous_loan_defaults_on_file'])
    ]

    input_df = pd.DataFrame([data])
    prediction = model.predict(input_df)

    if prediction[0] == 1:
        result = "Loan Approved"
    else:
        result = "Loan Not Approved"

    return render_template('loan.html', prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)