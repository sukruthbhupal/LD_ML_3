import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# Set random seed for reproducibility
np.random.seed(42)

# Create directories if they don't exist
os.makedirs('dataset', exist_ok=True)
os.makedirs('model', exist_ok=True)

# 1. Dataset Generation
def generate_dataset(n_samples=1000):
    # Generate features
    age = np.random.randint(18, 41, n_samples)
    study_hours_per_week = np.random.randint(1, 41, n_samples)
    previous_courses_completed = np.random.randint(0, 11, n_samples)
    platform_visits_per_month = np.random.randint(1, 61, n_samples)
    assignment_completion_rate = np.random.uniform(0, 100, n_samples)

    # Create target with some correlation
    # Higher study hours, previous courses, visits, completion rate -> more likely to purchase
    logit = (-6 + 0.05 * age + 0.1 * study_hours_per_week + 0.3 * previous_courses_completed +
             0.05 * platform_visits_per_month + 0.01 * assignment_completion_rate)
    prob = 1 / (1 + np.exp(-logit))
    purchased_course = np.random.binomial(1, prob, n_samples)

    # Create DataFrame
    data = pd.DataFrame({
        'age': age,
        'study_hours_per_week': study_hours_per_week,
        'previous_courses_completed': previous_courses_completed,
        'platform_visits_per_month': platform_visits_per_month,
        'assignment_completion_rate': assignment_completion_rate,
        'purchased_course': purchased_course
    })

    return data

# Generate and save dataset
data = generate_dataset(1000)
data.to_csv('dataset/student_course_data.csv', index=False)

# 2. Data Exploration
print("First few rows:")
print(data.head())
print("\nDataset information:")
print(data.info())
print("\nBasic statistics:")
print(data.describe())

# Plot correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('correlation_heatmap.png')  # Save plot
plt.show()

# Plot histograms
data.hist(figsize=(12, 10))
plt.tight_layout()
plt.savefig('histograms.png')  # Save plot
plt.show()

# 3. Data Preprocessing
X = data.drop('purchased_course', axis=1)
y = data['purchased_course']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Model Training
# Logistic Regression
lr_model = LogisticRegression(random_state=42, solver='liblinear', max_iter=1000)
lr_model.fit(X_train_scaled, y_train)

# Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)  # Random Forest doesn't need scaling

# 5. Model Evaluation
def evaluate_model(model, X_test, y_test, model_name, scaled=False):
    if scaled:
        y_pred = model.predict(X_test)
    else:
        y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    cr = classification_report(y_test, y_pred)

    print(f"\n{model_name} Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("Classification Report:")
    print(cr)

    return accuracy

lr_accuracy = evaluate_model(lr_model, X_test_scaled, y_test, "Logistic Regression", scaled=True)
rf_accuracy = evaluate_model(rf_model, X_test, y_test, "Random Forest", scaled=False)

# Select best model
if rf_accuracy > lr_accuracy:
    best_model = rf_model
    best_scaler = None
    print("\nRandom Forest selected as best model.")
else:
    best_model = lr_model
    best_scaler = scaler
    print("\nLogistic Regression selected as best model.")

# 6. Model Saving
joblib.dump(best_model, 'model/model.pkl')
if best_scaler:
    joblib.dump(best_scaler, 'model/scaler.pkl')

print("\nModel saved successfully!")