"""Download the German Credit Dataset from OpenML (UCI) and save to data/raw/."""
import os
from sklearn.datasets import fetch_openml
import pandas as pd

def download_german_credit():
    """Fetch German Credit Dataset and save as CSV."""
    print("Downloading German Credit Dataset from OpenML...")
    data = fetch_openml(name="credit-g", version=1, as_frame=True, parser="auto")
    df = data.frame

    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Target distribution:\n{df['class'].value_counts()}")

    # Ensure directories exist
    os.makedirs("data/raw", exist_ok=True)

    # Save
    output_path = "data/raw/german_credit_data.csv"
    df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")
    return df

if __name__ == "__main__":
    download_german_credit()
