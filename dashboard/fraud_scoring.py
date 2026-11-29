
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
MODEL_DIR = os.path.join(BASE_DIR, "models")
FEATURE_COLUMNS = [
    "Time",
    "V1", "V2", "V3", "V4", "V5",
    "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15",
    "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25",
    "V26", "V27", "V28",
    "Amount"
]
@st.cache_resource
def load_models():
    model_paths = {
        "Logistic Regression": os.path.join(
            MODEL_DIR,
            "logistic_regression.pkl"
        ),
        "KNN": os.path.join(
            MODEL_DIR,
            "knn.pkl"
        ),
        "Scaler": os.path.join(
            MODEL_DIR,
            "scaler.pkl"
        )
    }
    models = {}
    for name, path in model_paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{name} model not found: {path}"
            )
        models[name] = joblib.load(path)
    return models
def validate_transaction(transaction):
    if isinstance(transaction, pd.DataFrame):
        if len(transaction) != 1:
            raise ValueError(
                "Exactly one transaction must be supplied."
            )
        transaction = transaction.copy()
        missing = [
            col for col in FEATURE_COLUMNS
            if col not in transaction.columns
        ]
        if missing:
            raise ValueError(
                f"Missing features: {missing}"
            )
        transaction = transaction[FEATURE_COLUMNS]
    elif isinstance(transaction, dict):
        missing = [
            col for col in FEATURE_COLUMNS
            if col not in transaction
        ]
        if missing:
            raise ValueError(
                f"Missing features: {missing}"
            )
        transaction = pd.DataFrame(
            [transaction],
            columns=FEATURE_COLUMNS
        )
    else:
        raise TypeError(
            "Transaction must be a dictionary or DataFrame."
        )
    transaction = transaction.astype(float)
    if not np.isfinite(transaction.to_numpy()).all():
        raise ValueError(
            "Transaction contains invalid numerical values."
        )
    if transaction["Amount"].iloc[0] < 0:
        raise ValueError(
            "Transaction amount cannot be negative."
        )
    if transaction["Time"].iloc[0] < 0:
        raise ValueError(
            "Transaction time cannot be negative."
        )
    return transaction
def preprocess_transaction(transaction, scaler):
    transaction = validate_transaction(transaction)
    scaled = scaler.transform(transaction)
    return scaled
def get_fraud_probability(model, features):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        classes = list(model.classes_)
        if 1 not in classes:
            raise ValueError(
                "Model does not contain fraud class (1)."
            )
        fraud_index = classes.index(1)
        probability = probabilities[0][fraud_index]
    elif hasattr(model, "decision_function"):
        score = model.decision_function(features)
        probability = 1 / (1 + np.exp(-np.clip(score[0], -500, 500)))
    else:
        raise ValueError("Model cannot generate a fraud probability.")
    return float(probability)
def classify_risk(probability):
    if probability < 0.20:
        return "Low Risk"
    elif probability < 0.50:
        return "Medium Risk"
    elif probability < 0.80:
        return "High Risk"
    else:
        return "Critical Risk"
def predict_fraud(
    transaction,
    model_name="Logistic Regression",
    threshold=0.50
):
    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )
    if model_name not in [
        "Logistic Regression",
        "KNN"
    ]:
        raise ValueError(
            "Invalid model selection."
        )
    models = load_models()
    model = models[model_name]
    scaler = models["Scaler"]
    features = preprocess_transaction(
        transaction,
        scaler
    )
    probability = get_fraud_probability(
        model,
        features
    )
    prediction = int(probability >= threshold)
    risk = classify_risk(probability)
    result = {
        "prediction": prediction,
        "prediction_label": (
            "Fraudulent Transaction"
            if prediction == 1
            else "Legitimate Transaction"
        ),
        "fraud_probability": probability,

        "risk_level": risk,

        "threshold": threshold,

        "model_used": model_name
    }
    return result
