"""
Model training module for the Credit Scoring Model.
Trains Logistic Regression, Decision Tree, and Random Forest classifiers.
"""
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from typing import Tuple


def split_data(
    X: pd.DataFrame, y: pd.Series,
    test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size,
        random_state=random_state, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Train target dist: {y_train.value_counts().to_dict()}")
    print(f"Test target dist:  {y_test.value_counts().to_dict()}")
    return X_train, X_test, y_train, y_test


def train_logistic_regression(X_train, y_train) -> LogisticRegression:
    """Train a Logistic Regression with balanced class weights."""
    model = LogisticRegression(
        class_weight='balanced', max_iter=1000, random_state=42
    )
    model.fit(X_train, y_train)
    print(f"Logistic Regression trained. Accuracy (train): {model.score(X_train, y_train):.4f}")
    return model


def train_decision_tree(X_train, y_train, max_depth: int = 5) -> DecisionTreeClassifier:
    """Train a Decision Tree classifier."""
    model = DecisionTreeClassifier(
        max_depth=max_depth, class_weight='balanced', random_state=42
    )
    model.fit(X_train, y_train)
    print(f"Decision Tree trained (depth={max_depth}). Accuracy (train): {model.score(X_train, y_train):.4f}")
    return model


def train_random_forest(
    X_train, y_train,
    n_estimators: int = 100, max_depth: int = 10
) -> RandomForestClassifier:
    """Train a Random Forest classifier."""
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    print(f"Random Forest trained (n={n_estimators}, depth={max_depth}). Accuracy (train): {model.score(X_train, y_train):.4f}")
    return model


def save_model(model, name: str, output_dir: str = "models") -> str:
    """Save a trained model using joblib."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{name}.joblib")
    joblib.dump(model, path)
    print(f"Model saved: {path}")
    return path
