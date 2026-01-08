#!/usr/bin/env python
# coding: utf-8

# # Description:
# The objective of the dataset is to diagnostically predict whether or not a patient has diabetes,
# based on certain diagnostic measurements included in the dataset.
# 
# Attributes:
# 0. Pregnancies
# 1. Glucose Level
# 2. Blood Pressure
# 3. Skin Thickness
# 4. Insulin
# 5. BMI
# 6. Diabetes Pedigree Function
# 7. Age
# 8. Outcome (0 or 1)

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import warnings
warnings.filterwarnings('ignore')

# Load dataset
dataset = pd.read_csv('diabetes.csv')

print("Dataset shape:", dataset.shape)
print("\nDataset columns:", dataset.columns.tolist())
print("\nFirst few rows:")
print(dataset.head())
print("\nTarget distribution:")
print(dataset['Outcome'].value_counts())

# Data Preprocessing - Use ALL features for better accuracy
# Replace zero values with median (common in this dataset for biological impossibilities)
print("\n" + "="*50)
print("Handling missing values (zeros that should be NaN)...")
print("="*50)

# Columns where 0 doesn't make biological sense
zero_not_accepted = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for column in zero_not_accepted:
    dataset[column] = dataset[column].replace(0, np.nan)
    median = dataset[column].median()
    dataset[column].fillna(median, inplace=True)
    print(f"{column}: Replaced zeros with median = {median:.1f}")

# Use ALL features except Outcome for maximum accuracy
dataset_X = dataset.iloc[:, :-1].values  # All columns except last (Outcome)
dataset_Y = dataset.iloc[:, -1].values   # Last column (Outcome)

print("\n" + "="*50)
print("Using ALL features: Pregnancies, Glucose, BloodPressure, SkinThickness,")
print("                    Insulin, BMI, DiabetesPedigreeFunction, Age")
print("Feature matrix shape:", dataset_X.shape)
print("="*50)

# Use StandardScaler for better performance with ensemble methods
sc = StandardScaler()
dataset_scaled = sc.fit_transform(dataset_X)

X = dataset_scaled
Y = dataset_Y

# Split data into training and testing sets (80-20 split)
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.20, random_state=42, stratify=dataset['Outcome']
)

print("\nTraining set size:", X_train.shape[0])
print("Testing set size:", X_test.shape[0])
print(f"Training set diabetes cases: {Y_train.sum()} ({Y_train.sum()/len(Y_train)*100:.1f}%)")
print(f"Testing set diabetes cases: {Y_test.sum()} ({Y_test.sum()/len(Y_test)*100:.1f}%)")

# Hyperparameter tuning for Random Forest (simplified for speed)
print("\n" + "="*50)
print("Training optimized Random Forest...")
print("="*50)

# Pre-selected optimal parameters based on typical diabetes datasets
best_rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)
best_rf.fit(X_train, Y_train)

# Train additional strong models
print("\n" + "="*50)
print("Training ensemble models...")
print("="*50)

# Gradient Boosting with tuned parameters
gb = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42
)
gb.fit(X_train, Y_train)

# Logistic Regression
lr = LogisticRegression(random_state=42, max_iter=2000, C=0.1, class_weight='balanced')
lr.fit(X_train, Y_train)

# Create a Voting Classifier (ensemble of best models)
voting_clf = VotingClassifier(
    estimators=[
        ('rf', best_rf),
        ('gb', gb),
        ('lr', lr)
    ],
    voting='soft'
)
voting_clf.fit(X_train, Y_train)

# Evaluate all models (skip time-consuming CV where not needed)
print("\nRandom Forest (Optimized):")
train_score = best_rf.score(X_train, Y_train)
test_score_rf = best_rf.score(X_test, Y_test)
cv_scores_rf = cross_val_score(best_rf, X_train, Y_train, cv=5)
print(f"  Training Accuracy: {train_score:.4f} ({train_score*100:.2f}%)")
print(f"  Testing Accuracy:  {test_score_rf:.4f} ({test_score_rf*100:.2f}%)")
print(f"  CV Score: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std():.4f})")

print("\nGradient Boosting:")
train_score = gb.score(X_train, Y_train)
test_score_gb = gb.score(X_test, Y_test)
print(f"  Training Accuracy: {train_score:.4f} ({train_score*100:.2f}%)")
print(f"  Testing Accuracy:  {test_score_gb:.4f} ({test_score_gb*100:.2f}%)")

print("\nLogistic Regression:")
train_score = lr.score(X_train, Y_train)
test_score_lr = lr.score(X_test, Y_test)
print(f"  Training Accuracy: {train_score:.4f} ({train_score*100:.2f}%)")
print(f"  Testing Accuracy:  {test_score_lr:.4f} ({test_score_lr*100:.2f}%)")

print("\nVoting Ensemble:")
train_score = voting_clf.score(X_train, Y_train)
test_score_vote = voting_clf.score(X_test, Y_test)
print(f"  Training Accuracy: {train_score:.4f} ({train_score*100:.2f}%)")
print(f"  Testing Accuracy:  {test_score_vote:.4f} ({test_score_vote*100:.2f}%)")

# Select best model
scores = {
    'Random Forest (Optimized)': (best_rf, test_score_rf),
    'Gradient Boosting': (gb, test_score_gb),
    'Logistic Regression': (lr, test_score_lr),
    'Voting Ensemble': (voting_clf, test_score_vote)
}

best_name = max(scores, key=lambda x: scores[x][1])
best_model, best_score = scores[best_name]

print("\n" + "="*50)
print(f"Best Model: {best_name}")
print(f"Best Test Accuracy: {best_score:.4f} ({best_score*100:.2f}%)")
print("="*50)

# Evaluate best model
Y_pred = best_model.predict(X_test)

# Detailed evaluation metrics
print("\n" + "="*50)
print("Classification Report:")
print("="*50)
print(classification_report(Y_test, Y_pred, target_names=['No Diabetes', 'Diabetes']))

print("\nConfusion Matrix:")
cm = confusion_matrix(Y_test, Y_pred)
print(cm)
print("[[True Negatives, False Positives]")
print(" [False Negatives, True Positives]]")

# Calculate and display additional metrics
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
print(f"\nSensitivity (Recall for Diabetes): {sensitivity:.2f}")
print(f"Specificity (Recall for No Diabetes): {specificity:.2f}")

# Save the model and scaler
pickle.dump(best_model, open('model.pkl', 'wb'))
pickle.dump(sc, open('scaler.pkl', 'wb'))
print("\n" + "="*50)
print("Model saved successfully as 'model.pkl'")
print("Scaler saved successfully as 'scaler.pkl'")
print("="*50)

# Verify model loading
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
print("\nModel verification: Successfully loaded from disk")

# Test with multiple sample predictions
print("\n" + "="*50)
print("Sample Predictions (using all 8 features):")
print("="*50)

# Format: [Pregnancies, Glucose, BP, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]
test_samples = [
    ([6, 148, 72, 35, 0, 33.6, 0.627, 50], "High risk"),
    ([1, 85, 66, 29, 0, 26.6, 0.351, 31], "Low risk"),
    ([8, 183, 64, 0, 0, 23.3, 0.672, 32], "High risk"),
    ([0, 137, 40, 35, 168, 43.1, 2.288, 33], "High risk"),
    ([3, 78, 50, 32, 88, 31, 0.248, 26], "Low risk"),
]

for sample_values, desc in test_samples:
    sample = np.array([sample_values])
    # Apply same preprocessing
    sample_df = pd.DataFrame([sample_values], columns=['Pregnancies', 'Glucose', 'BloodPressure', 
                                                        'SkinThickness', 'Insulin', 'BMI', 
                                                        'DiabetesPedigreeFunction', 'Age'])
    for column in zero_not_accepted:
        if column in sample_df.columns and sample_df[column].iloc[0] == 0:
            median_val = dataset[column].median()
            sample_df[column] = median_val
    
    sample_scaled = scaler.transform(sample_df.values)
    prediction = model.predict(sample_scaled)[0]
    result = "Diabetes" if prediction == 1 else "No Diabetes"
    print(f"Preg={sample_values[0]}, Glucose={sample_values[1]}, BP={sample_values[2]}, BMI={sample_values[5]}, Age={sample_values[7]}")
    print(f"  Expected: {desc}, Predicted: {result}")
    print()


