"""
Evaluation module for the Credit Scoring Model.
Calculates metrics, plots ROC curves, confusion matrices, and feature importance.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)


def calculate_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Calculate all classification metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
    }
    if y_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
    return metrics


def print_metrics(name: str, metrics: dict) -> None:
    """Pretty print a model's metrics."""
    print(f"\n{'=' * 40}")
    print(f"  {name}")
    print(f"{'=' * 40}")
    for k, v in metrics.items():
        print(f"  {k:>12}: {v:.4f}")


def plot_confusion_matrix(y_true, y_pred, title: str, save_path: str = None) -> None:
    """Plot a single confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Bad (0)', 'Good (1)'],
                yticklabels=['Bad (0)', 'Good (1)'], ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title, fontweight='bold')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_roc_curves(results: dict, save_path: str = None) -> None:
    """Plot ROC curves for all models on one figure."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

    for i, (name, data) in enumerate(results.items()):
        if 'y_proba' in data and data['y_proba'] is not None:
            fpr, tpr, _ = roc_curve(data['y_true'], data['y_proba'])
            auc = data['metrics']['roc_auc']
            ax.plot(fpr, tpr, color=colors[i % len(colors)],
                    linewidth=2, label=f"{name} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random (AUC=0.500)')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves — Model Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_feature_importance(model, feature_names: list, top_n: int = 15, save_path: str = None) -> None:
    """Plot feature importance from tree-based models."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(indices)), importances[indices], color='#3498db', edgecolor='black', linewidth=0.5)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Importance')
    ax.set_title(f'Top {top_n} Feature Importances', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def compare_models(results: dict, save_path: str = None) -> pd.DataFrame:
    """Create a comparison table and bar chart of all models."""
    rows = []
    for name, data in results.items():
        row = {'Model': name, **data['metrics']}
        rows.append(row)

    comparison_df = pd.DataFrame(rows).set_index('Model')
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(comparison_df.round(4).to_string())

    # Bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    comparison_df.plot(kind='bar', ax=ax, edgecolor='black', linewidth=0.5)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_ylabel('Score')
    ax.set_xticklabels(comparison_df.index, rotation=0)
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

    return comparison_df
