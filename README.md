# 🏦 Credit Scoring Model — CodeAlpha ML Internship (Task 1)

A machine learning system that predicts creditworthiness based on financial history, built as part of the CodeAlpha Machine Learning Internship (Month 1).

## 📋 Problem Statement

Financial institutions need to assess whether a loan applicant is creditworthy before approving a loan. This project builds a **binary classification model** that predicts credit risk using features like income, debt levels, payment history, and employment data.

## 📊 Dataset

- **Source:** German Credit Dataset (UCI/OpenML — Statlog)
- **Records:** 1,000
- **Features:** 21 (7 numerical, 13 categorical + 1 target)
- **Target:** Credit Risk (`good` = 70%, `bad` = 30%)
- **Class Imbalance:** 2.33:1 ratio — handled with `class_weight='balanced'`

## 🛠️ Tech Stack

- **Python 3.14** — Runtime
- **pandas / numpy** — Data manipulation
- **scikit-learn** — ML models & evaluation
- **matplotlib / seaborn** — Visualization
- **joblib** — Model persistence

## 🏗️ Architecture Workflow

```mermaid
graph TD
    subgraph Data Acquisition
        A[download_data.py] -->|Downloads| B[(Raw Data: german.data)]
        B -->|Preprocesses| C[(Processed Data: german_credit.csv)]
    end

    subgraph Feature Engineering
        C -->|Input Data| D[feature_engineering.py]
        D -->|Feature Scaling & Encoding| E[(X_train, X_test, y_train, y_test)]
        D -->|Saves Preprocessors| S1[scaler.joblib & encoder.joblib]
    end

    subgraph Model Training
        E -->|Feeds Data| F[model.py]
        F -->|Trains Models| G1(Logistic Regression)
        F -->|Trains Models| G2(Decision Tree)
        F -->|Trains Models| G3(Random Forest)
        
        G1 -->|Saves Best Model| S2[logistic_regression.joblib]
        G2 -->|Saves Best Model| S3[decision_tree.joblib]
        G3 -->|Saves Best Model| S4[random_forest.joblib]
    end

    subgraph Inference & Prediction
        S1 -->|Loads| P[prediction_pipeline.py]
        S2 -->|Loads| P
        S3 -->|Loads| P
        S4 -->|Loads| P
        
        U((New User Data)) --> P
        P -->|Outputs| O{Credit Risk Prediction: Good/Bad}
    end

    classDef python fill:#f9f0ff,stroke:#333,stroke-width:1px;
    classDef data fill:#e6f7ff,stroke:#333,stroke-width:1px;
    classDef model fill:#fff2e8,stroke:#333,stroke-width:1px;
    class A,D,F,P python;
    class B,C,E data;
    class G1,G2,G3,S1,S2,S3,S4 model;
```

## 📁 Project Structure

```
Task 1/
├── CLAUDE.md              # Agent instructions (Agentic Coding)
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── data/
│   ├── raw/               # Original dataset (immutable)
│   └── processed/         # Cleaned & engineered data
├── notebooks/
│   ├── 01_eda.ipynb                  # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb        # Data cleaning pipeline
│   ├── 03_feature_engineering.ipynb  # Feature creation & selection
│   ├── 04_model_training.ipynb       # Train 3 classifiers
│   ├── 05_evaluation.ipynb           # Full evaluation & comparison
│   └── 06_tuning_and_insights.ipynb  # GridSearchCV & business insights
├── src/
│   ├── preprocessing.py          # Missing values, outliers, encoding, scaling
│   ├── feature_engineering.py    # Age bins, credit/month, duration category
│   ├── model.py                  # Train LR, DT, RF models
│   ├── evaluation.py             # Metrics, ROC curves, confusion matrices
│   └── prediction_pipeline.py    # End-to-end prediction pipeline
├── models/                # Saved trained models (.joblib)
└── visualizations/        # 13 generated plots (PNG)
```

## 📈 Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.6800 | 0.8167 | 0.7000 | 0.7538 | 0.7518 |
| Decision Tree | 0.6250 | 0.8421 | 0.5714 | 0.6809 | 0.6946 |
| Random Forest | 0.7250 | 0.7742 | 0.8571 | 0.8136 | 0.7750 |
| **Random Forest (Tuned)** | **0.7200** | **0.8182** | **0.7714** | **0.7941** | **0.7783** |

**🏆 Best Model:** Random Forest (Tuned) — AUC = 0.7783

### Sample Visualizations

- **ROC Curves** — All models compared on one plot
- **Confusion Matrices** — Per-model TP/TN/FP/FN breakdown
- **Feature Importance** — Top 15 predictive features
- **Correlation Heatmap** — Numerical feature relationships

## 🚀 Getting Started

### 1. Create & Activate Virtual Environment
```bash
cd "Task 1"
python -m venv venv
.\venv\Scripts\activate       # Windows
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Notebooks (in order)
```bash
jupyter notebook
# Open notebooks 01 → 06 sequentially
```

### 4. Use Prediction Pipeline
```python
from src.prediction_pipeline import predict_creditworthiness

result = predict_creditworthiness({
    "duration": 24, "credit_amount": 5000, "age": 35,
    "installment_commitment": 2, "residence_since": 3,
    "existing_credits": 1, "num_dependents": 1,
    "credit_per_month": 208.3, "high_installment": 0,
})
print(result)
# {'prediction': 'GOOD', 'confidence': '73.2%', 'risk_level': 'MEDIUM RISK'}
```

## 📌 Key Deliverables

- [x] Project structure initialized
- [x] Dataset loaded & explored (EDA)
- [x] Data preprocessing pipeline
- [x] Feature engineering (5 derived features)
- [x] Model training (LR, DT, RF)
- [x] Model evaluation & comparison
- [x] Hyperparameter tuning (GridSearchCV)
- [x] Business insights & feature importance
- [x] Prediction pipeline
- [x] Final documentation

## 📝 License

This project is part of the CodeAlpha ML Internship program.
