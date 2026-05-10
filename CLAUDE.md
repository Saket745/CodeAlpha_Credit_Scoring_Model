# Credit Scoring Model — CodeAlpha ML Internship (Task 1)

## Project
- **Goal:** Predict creditworthiness (good/bad) using ML classification
- **Dataset:** German Credit Data (UCI/OpenML) — 1000 records, 21 features
- **Target:** `class` column (good=700, bad=300 — imbalanced)
- **Stack:** Python 3.14, scikit-learn, pandas, numpy, matplotlib, seaborn

## Architecture
- `notebooks/` → Jupyter .ipynb files (numbered 01-06)
- `src/` → Reusable Python modules (preprocessing, model, evaluation)
- `data/raw/` → NEVER modify original CSV
- `data/processed/` → Write all transformed data here
- `models/` → Saved with joblib, named descriptively
- `visualizations/` → All plots saved as PNG

## Commands
- **Install:** `pip install -r requirements.txt`
- **Run notebook:** `jupyter notebook`
- **Run tests:** `pytest tests/ -v`
- **Activate venv:** `.\venv\Scripts\activate`

## Coding Rules
- snake_case for all functions and variables
- Docstrings on every function (Google style)
- Max 20 lines per function body
- Type hints on function signatures
- Print shapes before/after every transformation
- Use `random_state=42` for all reproducibility

## Anti-Patterns
- NEVER use `from sklearn import *` — always import specific modules
- NEVER modify files in `data/raw/`
- NEVER train on test data
- NEVER commit models > 50MB to git
- NEVER hardcode file paths — use `os.path.join()`
- NEVER skip the train/test split before scaling
