"""
utils.py
--------
Shared helper functions for the Heart Disease Prediction ANN project.
Used by both train.py and predict.py.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, auc, f1_score, precision_score, recall_score
)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

COLS = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']

CAT_FEATURES  = ['cp', 'restecg', 'slope', 'thal']
CONT_FEATURES = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']


def load_dataset() -> pd.DataFrame:
    """
    Load the UCI Cleveland Heart Disease dataset.
    Tries ucimlrepo first, falls back to direct URL.

    Returns
    -------
    pd.DataFrame  (303 rows × 14 columns, target binarised to 0/1)
    """
    try:
        from ucimlrepo import fetch_ucirepo
        heart = fetch_ucirepo(id=45)
        df = pd.concat([heart.data.features, heart.data.targets], axis=1)
        df.columns = COLS
        print("Dataset loaded via ucimlrepo.")
    except Exception:
        url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
               "heart-disease/processed.cleveland.data")
        df = pd.read_csv(url, names=COLS)
        print("Dataset loaded via URL.")

    df['target'] = (df['target'].astype(str)
                    .str.replace(r'[^0-9.]', '', regex=True)
                    .astype(float) > 0).astype(int)
    df.replace('?', np.nan, inplace=True)
    df = df.apply(pd.to_numeric, errors='coerce')
    return df


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> tuple:
    """
    Full preprocessing pipeline.

    Steps
    -----
    1. Median imputation for missing values
    2. One-hot encode categorical features
    3. Cap outliers at 1st / 99th percentile

    Parameters
    ----------
    df : raw DataFrame (output of load_dataset)

    Returns
    -------
    X_encoded : pd.DataFrame
    y         : pd.Series
    """
    # Impute
    for col in df.columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    X = df.drop('target', axis=1)
    y = df['target']

    # One-hot encode
    X_encoded = pd.get_dummies(X, columns=CAT_FEATURES, drop_first=False)
    X_encoded = X_encoded.astype(float)

    # Cap outliers
    for col in CONT_FEATURES:
        if col in X_encoded.columns:
            lo, hi = X_encoded[col].quantile([0.01, 0.99])
            X_encoded[col] = X_encoded[col].clip(lo, hi)

    print(f"Preprocessed shape: {X_encoded.shape}")
    return X_encoded, y


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def print_metrics(y_true, y_pred, y_prob, label="Model") -> dict:
    """
    Print and return a dict of evaluation metrics.

    Parameters
    ----------
    y_true : array-like  true labels
    y_pred : array-like  predicted labels (0/1)
    y_prob : array-like  predicted probabilities
    label  : str         model name for display

    Returns
    -------
    dict with accuracy, auc_roc, f1, precision, recall
    """
    acc  = accuracy_score(y_true, y_pred)
    auc_ = roc_auc_score(y_true, y_prob)
    f1   = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec  = recall_score(y_true, y_pred)

    print(f"\n{'='*48}")
    print(f"  {label} — TEST SET RESULTS")
    print(f"{'='*48}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  AUC-ROC   : {auc_:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"{'='*48}")
    print()
    print(classification_report(y_true, y_pred,
          target_names=['No Disease', 'Disease']))

    return {'accuracy': acc, 'auc_roc': auc_, 'f1': f1,
            'precision': prec, 'recall': rec}


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """Plot and optionally save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'],
                linewidths=2, linecolor='white',
                annot_kws={'size': 16, 'weight': 'bold'}, ax=ax)
    tn, fp, fn, tp = cm.ravel()
    ax.set_xlabel(f'Predicted  |  TP={tp}  FP={fp}  TN={tn}  FN={fn}')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_roc_curve(y_true, y_prob, label='ANN', save_path=None):
    """Plot and optionally save an ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc_val = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color='#E24B4A', lw=2.5,
            label=f'{label} (AUC = {roc_auc_val:.4f})')
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5)
    ax.fill_between(fpr, tpr, alpha=0.08, color='#E24B4A')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return roc_auc_val


def find_optimal_threshold(y_true, y_prob) -> float:
    """
    Find the classification threshold that maximises Youden's J statistic
    (sensitivity + specificity - 1).

    Returns
    -------
    float  optimal threshold
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_thresh = float(thresholds[best_idx])
    print(f"Optimal threshold (Youden's J): {best_thresh:.4f}")
    return best_thresh
