
## Diabetes Predictor
> Predict Diabetes using Machine Learning with Enhanced Accuracy

In this project, our objective is to predict whether the patient has diabetes or not based on **all 8 clinical features**: *Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, and Age*. We perform all steps from *Data gathering to Model deployment* with advanced preprocessing techniques. During model evaluation, we compare multiple machine learning algorithms including Logistic Regression, KNN, SVC, Naive Bayes, Decision Tree, **Optimized Random Forest**, and **Gradient Boosting**. The best model achieves **~76-77% accuracy** with balanced class predictions. We then deploy it as a modern web app using Flask.

### Key Features:
- **All 8 features** used for comprehensive prediction
- **Advanced preprocessing**: Median imputation for missing values, StandardScaler
- **Optimized Random Forest**: 200 estimators, max_depth=10, class balancing
- **Modern UI**: Hospital-inspired design with glassmorphism and Meta transparency
- **76.62% accuracy** on test set with balanced predictions for both classes

# Installation

## Prerequisites
- Python 3.8 or higher (tested with Python 3.14.2)
- pip package manager

## Setup Instructions

1. **Clone this repository**
   ```bash
   git clone <repository-url>
   cd Diabetes-Prediction-master
   ```

2. **Navigate to the Flask directory**
   ```bash
   cd flask
   ```

3. **Create and activate a virtual environment** 
   - Windows:
     ```bash
     python -m venv venv
     venv\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

4. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

5. **Train the model** (if model.pkl doesn't exist)
   ```bash
   python model.py
   ```
   This will:
   - Load and preprocess the diabetes dataset
   - Train multiple ML models and compare them
   - Save the best model (Random Forest) and scaler to `model.pkl` and `scaler.pkl`
   - Display accuracy metrics: ~76-77%

6. **Run the Flask application**
   ```bash
   python app.py
   ```

7. **Open your browser and visit**
   ```
   http://127.0.0.1:5000/
   ```

## Usage

Enter the following 8 parameters in the web form:
- **Pregnancies**: Number of times pregnant
- **Glucose**: Plasma glucose concentration (mg/dL)
- **Blood Pressure**: Diastolic blood pressure (mm Hg)
- **Skin Thickness**: Triceps skin fold thickness (mm)
- **Insulin**: 2-Hour serum insulin (mu U/ml)
- **BMI**: Body mass index (weight in kg/(height in m)^2)
- **Diabetes Pedigree Function**: Diabetes pedigree function
- **Age**: Age in years

Click "Predict" to get instant diabetes risk assessment with visual indicators.

## Model Performance

- **Algorithm**: Optimized Random Forest Classifier
- **Test Accuracy**: 76.62%
- **Features Used**: All 8 clinical parameters
- **Preprocessing**: StandardScaler with median imputation for zeros
- **Class Balance**: Achieved through class_weight='balanced'
- **Recall (Diabetes)**: ~67%
- **Recall (No Diabetes)**: ~82%

## Technologies Used

- **Backend**: Python 3, Flask 3.0+
- **Machine Learning**: scikit-learn (Random Forest, Gradient Boosting, Logistic Regression)
- **Data Processing**: pandas, numpy
- **Frontend**: HTML5, CSS3 (Glassmorphism design)
- **Model Persistence**: pickle
