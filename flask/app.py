import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
import pickle

app = Flask(__name__)
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Load dataset to get median values for zero replacement
dataset = pd.read_csv('diabetes.csv')
zero_not_accepted = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
medians = {}
for column in zero_not_accepted:
    medians[column] = dataset[column].replace(0, np.nan).median()


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict',methods=['POST'])
def predict():
    '''
    For rendering results on HTML GUI
    Expects 8 features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
    '''
    float_features = [float(x) for x in request.form.values()]
    
    # Create DataFrame with proper column names
    feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                     'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
    features_df = pd.DataFrame([float_features], columns=feature_names)
    
    # Replace zeros with medians (same preprocessing as training)
    for column in zero_not_accepted:
        if features_df[column].iloc[0] == 0:
            features_df[column] = medians[column]
    
    # Scale and predict
    final_features = scaler.transform(features_df.values)
    prediction = model.predict(final_features)

    if prediction == 1:
        pred = "You have Diabetes, please consult a Doctor."
    elif prediction == 0:
        pred = "You don't have Diabetes."
    output = pred

    return render_template('index.html', prediction_text='{}'.format(output))

if __name__ == "__main__":
    app.run(debug=True)
