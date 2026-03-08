# Student Course Purchase Prediction System

## Project Overview
This project builds a machine learning model to predict whether a student is likely to purchase an online course based on their learning behavior. The system uses a synthetic dataset and deploys the model via a Streamlit web application.

## Dataset Description
The dataset contains the following features:
- **age**: Age of the student (18-40)
- **study_hours_per_week**: Hours spent studying per week (1-40)
- **previous_courses_completed**: Number of previous courses completed (0-10)
- **platform_visits_per_month**: Number of platform visits per month (1-60)
- **assignment_completion_rate**: Percentage of assignments completed (0-100)
- **purchased_course**: Target variable (0 = No, 1 = Yes)

## How to Train the Model
1. Ensure you have Python installed and install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Run the training script:
   ```
   python train_model.py
   ```
   This will generate the dataset, train models, evaluate them, and save the best model.

## How to Run the Streamlit App
1. After training the model, run the Streamlit application:
   ```
   streamlit run app.py
   ```
2. Open the provided URL in your browser.
3. Enter the student's details in the sidebar and click "Predict" to see the prediction.

## Project Structure
```
course_purchase_prediction/
│
├── dataset/
│   └── student_course_data.csv
│
├── model/
│   └── model.pkl
│
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```