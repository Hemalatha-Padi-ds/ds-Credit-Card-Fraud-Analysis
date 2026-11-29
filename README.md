# ds-Credit-Card-Fraud-Analysis
Credit-Card-Fraud-Anomaly-and-Risk-dashboard-IDS_2026
## Project Overview
Credit card fraud is a major challenge in the financial industry. This project aims to detect fraudulent credit card transactions using DataScience techniques.

The system analyzes transaction data, identifies patterns, handles class imbalance, trains machine learning models, and predicts whether a transaction is fraudulent or legitimate.

An interactive dashboard is also developed to visualize transaction data and fraud detection results.

## Project Objectives

- Perform Exploratory Data Analysis (EDA).
- Clean and preprocess credit card transaction data.
- Apply statistical reasoning and feature engineering.
- Handle class imbalance.
- Train machine learning classification models.
- Compare Logistic Regression and K-Nearest Neighbors (KNN).
- Evaluate model performance using classification metrics.
- Develop an interactive fraud detection dashboard.

##  Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook
- Git and GitHub

##  Project Structure
ds-Credit-Card-Fraud-Analysis/
│
├── data/
│   ├── raw/
│   │   └── creditcard.csv
│   └── processed/
│       ├── creditcard_balanced.csv
│       ├── creditcard_train.csv
│       ├── creditcard_test.csv
│       ├── feature_importance.csv
│       └── model_evaluation_results.csv
│
├── models/
│   ├── knn.pkl
│   ├── logistic_regression.pkl
│   └── scaler.pkl
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_statistical_reasoning_feature_engineering.ipynb
│   ├── 03_class_imbalance_handling.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── knn.py
│   ├── logistic_regression.py
│   ├── train.py
│   └── evaluation/
│       └── check_compatibility.py
│
├── dashboard/
│   ├── app.py
│   ├── fraud_scoring.py
│   └── visualizations.py
│
├── reports/
│   └── figures/
│
├── docs/
├── requirements.txt
├── .gitignore
└── README.md

##  Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis
4. Statistical Reasoning
5. Feature Engineering
6. Class Imbalance Handling
7. Model Training
8. Model Evaluation
9. Fraud Prediction
10. Dashboard Development

##  Machine Learning Algorithms

### 1. Logistic Regression

A supervised machine learning classification algorithm used to predict whether a credit card transaction is fraudulent or legitimate.

### 2. K-Nearest Neighbors (KNN)

A distance-based classification algorithm that classifies transactions based on their nearest neighboring observations.

##  Model Evaluation Metrics

The models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

##  Dashboard Features

- Overview
- Fraud predictor
- Fraud and risk analysis
- transactions explorer

## 🎯 Expected Outcomes

- Identify potentially fraudulent anamaly and risk credit card transactions.
- Understand fraudulent transaction patterns.
- Compare models.
- Evaluate model performance.
- Visualize  results through an interactive dashboard.

## 🚀 Future Enhancements

- Implement Random Forest and XGBoost algorithms.
- Improve fraud detection accuracy.
- Implement real-time fraud detection.
- Deploy the application using Streamlit Cloud.
- Explore advanced anomaly detection techniques.

## 📝 Conclusion

This project demonstrates the application of DataScience techniques in detecting fraudulent credit card transactions.

By combining data preprocessing, exploratory data analysis, feature engineering, class imbalance handling, and classification algorithms, the project aims to build an effective fraud detection system.
