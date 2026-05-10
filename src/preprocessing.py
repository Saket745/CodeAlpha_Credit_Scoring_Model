"""
Preprocessing module for the Credit Scoring Model.
Handles missing values, outliers, encoding, and feature scaling.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values: median for numeric, mode for categorical."""
    df = df.copy()
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        if df[col].dtype in [np.number, 'int64', 'float64']:
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)
    print(f"Missing values after imputation: {df.isnull().sum().sum()}")
    return df


def handle_outliers(df: pd.DataFrame, cols: list = None, method: str = 'iqr') -> pd.DataFrame:
    """Cap outliers using IQR method on specified numerical columns."""
    df = df.copy()
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()

    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        before = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower=lower, upper=upper)
        print(f"  {col}: capped {before} outliers (range: {lower:.1f} - {upper:.1f})")
    return df


def encode_target(df: pd.DataFrame, target_col: str = 'class') -> pd.DataFrame:
    """Encode target: good=1, bad=0."""
    df = df.copy()
    df[target_col] = df[target_col].map({'good': 1, 'bad': 0})
    print(f"Target encoded: good->1, bad->0")
    return df


def encode_categoricals(df: pd.DataFrame, target_col: str = 'class') -> pd.DataFrame:
    """One-hot encode categorical features (drop first to avoid multicollinearity)."""
    df = df.copy()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if target_col in cat_cols:
        cat_cols.remove(target_col)

    print(f"Encoding {len(cat_cols)} categorical columns: {cat_cols}")
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    print(f"Shape after encoding: {df.shape}")
    return df


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Scale features using StandardScaler. Fit on train only."""
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    print(f"Features scaled. Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")
    return X_train_scaled, X_test_scaled, scaler


def preprocess_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full preprocessing pipeline (before train/test split)."""
    print("=" * 50)
    print("PREPROCESSING PIPELINE")
    print("=" * 50)
    print(f"\nInput shape: {df.shape}")

    # Step 1: Missing values
    print("\n--- Step 1: Missing Values ---")
    df = handle_missing_values(df)

    # Step 2: Encode target
    print("\n--- Step 2: Target Encoding ---")
    df = encode_target(df)

    # Step 3: Outliers (numerical only)
    print("\n--- Step 3: Outlier Capping ---")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c != 'class']
    df = handle_outliers(df, cols=num_cols)

    # Step 4: Encode categoricals
    print("\n--- Step 4: Categorical Encoding ---")
    df = encode_categoricals(df)

    print(f"\nOutput shape: {df.shape}")
    print("=" * 50)
    return df
