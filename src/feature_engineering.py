"""
Feature Engineering module for the Credit Scoring Model.
Creates derived features and selects the most important ones.
"""
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_classif


def create_age_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Bin age into meaningful groups."""
    df = df.copy()
    bins = [0, 25, 35, 45, 55, 100]
    labels = ['young', 'adult', 'middle_aged', 'senior', 'elderly']
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels)
    df['age_group'] = df['age_group'].astype(str)
    print(f"  age_group distribution: {df['age_group'].value_counts().to_dict()}")
    return df


def create_credit_per_month(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate monthly credit burden = credit_amount / duration."""
    df = df.copy()
    df['credit_per_month'] = df['credit_amount'] / df['duration'].replace(0, 1)
    print(f"  credit_per_month: mean={df['credit_per_month'].mean():.1f}")
    return df


def create_amount_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Bin credit amount into quartile-based categories."""
    df = df.copy()
    df['credit_amount_bin'] = pd.qcut(
        df['credit_amount'], q=4,
        labels=['low', 'medium', 'high', 'very_high']
    ).astype(str)
    print(f"  credit_amount_bin distribution: {df['credit_amount_bin'].value_counts().to_dict()}")
    return df


def create_duration_category(df: pd.DataFrame) -> pd.DataFrame:
    """Categorize loan duration into short/medium/long."""
    df = df.copy()
    bins = [0, 12, 24, 72]
    labels = ['short', 'medium', 'long']
    df['duration_category'] = pd.cut(df['duration'], bins=bins, labels=labels).astype(str)
    print(f"  duration_category: {df['duration_category'].value_counts().to_dict()}")
    return df


def create_installment_burden(df: pd.DataFrame) -> pd.DataFrame:
    """Flag high installment commitment (>=4 means high burden)."""
    df = df.copy()
    df['high_installment'] = (df['installment_commitment'] >= 4).astype(int)
    print(f"  high_installment: {df['high_installment'].value_counts().to_dict()}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature engineering pipeline."""
    print("=" * 50)
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 50)
    print(f"\nInput shape: {df.shape}")

    df = create_age_bins(df)
    df = create_credit_per_month(df)
    df = create_amount_bins(df)
    df = create_duration_category(df)
    df = create_installment_burden(df)

    print(f"\nOutput shape: {df.shape}")
    print(f"New features added: {df.shape[1] - (df.shape[1] - 5)}")
    print("=" * 50)
    return df


def select_features_mi(X: pd.DataFrame, y: pd.Series, k: int = 15) -> list:
    """Select top-k features using Mutual Information."""
    mi_scores = mutual_info_classif(X, y, random_state=42)
    mi_df = pd.DataFrame({
        'feature': X.columns,
        'mi_score': mi_scores
    }).sort_values('mi_score', ascending=False)

    selected = mi_df.head(k)['feature'].tolist()
    print(f"\nTop {k} features by Mutual Information:")
    for _, row in mi_df.head(k).iterrows():
        print(f"  {row['feature']}: {row['mi_score']:.4f}")
    return selected
