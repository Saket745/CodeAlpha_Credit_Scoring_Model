"""
Prediction pipeline for the Credit Scoring Model.
End-to-end: raw input → preprocessing → feature engineering → prediction.
"""
import os
import joblib
import pandas as pd
import numpy as np
from typing import Tuple


def load_pipeline(models_dir: str = "models") -> Tuple:
    """Load the trained model and scaler."""
    model = joblib.load(os.path.join(models_dir, "best_model.joblib"))
    scaler = joblib.load(os.path.join(models_dir, "best_scaler.joblib"))
    return model, scaler


def predict_creditworthiness(
    applicant_data: dict,
    model=None, scaler=None,
    models_dir: str = "models"
) -> dict:
    """Predict creditworthiness for a single applicant.

    Args:
        applicant_data: Dict with applicant features.
        model: Pre-loaded model (optional).
        scaler: Pre-loaded scaler (optional).

    Returns:
        Dict with prediction, probability, and risk level.
    """
    if model is None or scaler is None:
        model, scaler = load_pipeline(models_dir)

    # Convert to DataFrame
    df = pd.DataFrame([applicant_data])

    # Encode categoricals (must match training encoding)
    df = pd.get_dummies(df, drop_first=True, dtype=int)

    # Align columns with training data
    training_cols = scaler.feature_names_in_
    for col in training_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[training_cols]

    # Scale
    df_scaled = pd.DataFrame(
        scaler.transform(df), columns=training_cols
    )

    # Predict
    prediction = model.predict(df_scaled)[0]
    probability = model.predict_proba(df_scaled)[0]

    return {
        "prediction": "GOOD" if prediction == 1 else "BAD",
        "confidence": f"{max(probability) * 100:.1f}%",
        "probability_good": f"{probability[1]:.4f}",
        "probability_bad": f"{probability[0]:.4f}",
        "risk_level": _get_risk_level(probability[1]),
    }


def _get_risk_level(good_probability: float) -> str:
    """Map probability to risk level."""
    if good_probability >= 0.8:
        return "LOW RISK"
    elif good_probability >= 0.6:
        return "MEDIUM RISK"
    elif good_probability >= 0.4:
        return "HIGH RISK"
    else:
        return "VERY HIGH RISK"


if __name__ == "__main__":
    # Example usage
    sample = {
        "duration": 24, "credit_amount": 5000, "age": 35,
        "installment_commitment": 2, "residence_since": 3,
        "existing_credits": 1, "num_dependents": 1,
        "credit_per_month": 208.3, "high_installment": 0,
    }
    result = predict_creditworthiness(sample)
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Risk Level: {result['risk_level']}")
