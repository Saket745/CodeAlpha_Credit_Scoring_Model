import os
import sys
import joblib

from src.download_data import download_german_credit
from src.feature_engineering import engineer_features, select_features_mi
from src.preprocessing import preprocess_pipeline, scale_features
from src.model import split_data, train_logistic_regression, train_decision_tree, train_random_forest, save_model
from src.evaluation import calculate_metrics, print_metrics
from src.prediction_pipeline import predict_creditworthiness

def test_everything():
    print("=== 1. Downloading Data ===")
    df = download_german_credit()
    
    print("\n=== 2. Feature Engineering ===")
    df = engineer_features(df)
    
    print("\n=== 3. Preprocessing ===")
    df = preprocess_pipeline(df)
    
    print("\n=== 4. Model Training ===")
    X = df.drop('class', axis=1)
    y = df['class']
    
    # Feature Selection
    top_features = select_features_mi(X, y, k=15)
    X = X[top_features]
    
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Save the scaler so the prediction pipeline can use it
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/best_scaler.joblib")
    print("Scaler saved to models/best_scaler.joblib")
    
    # Train Models
    lr_model = train_logistic_regression(X_train_scaled, y_train)
    dt_model = train_decision_tree(X_train_scaled, y_train)
    rf_model = train_random_forest(X_train_scaled, y_train)
    
    # Save the best model (Random Forest as an example)
    save_model(rf_model, "best_model")
    
    print("\n=== 5. Evaluation ===")
    lr_preds = lr_model.predict(X_test_scaled)
    lr_proba = lr_model.predict_proba(X_test_scaled)[:, 1]
    metrics = calculate_metrics(y_test, lr_preds, lr_proba)
    print_metrics("Logistic Regression", metrics)
    
    rf_preds = rf_model.predict(X_test_scaled)
    rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
    metrics = calculate_metrics(y_test, rf_preds, rf_proba)
    print_metrics("Random Forest", metrics)
    
    print("\n=== 6. Prediction Pipeline Test ===")
    # We will test a sample observation
    sample = {
        # Raw features before dummy encoding or scaling
        "duration": 24, "credit_amount": 5000, "age": 35,
        "installment_commitment": 2, "residence_since": 3,
        "existing_credits": 1, "num_dependents": 1,
        "credit_per_month": 208.3, "high_installment": 0,
        "duration_category_medium": 1, "age_group_adult": 1,
    }
    
    result = predict_creditworthiness(sample)
    print(f"Prediction result: {result}")
    
    print("\n✅ All code modules ran successfully!")

if __name__ == "__main__":
    test_everything()
