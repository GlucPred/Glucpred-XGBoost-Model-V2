"""
evaluator.py — Comprehensive evaluation metrics for GlucPred v2.

Provides F1/precision/recall per class, confusion matrix, and
per-dataset breakdown. Used by trainer.py during training and
separately for held-out test evaluation.
"""

import json
import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

logger = logging.getLogger(__name__)

CLASS_NAMES = ["Normal", "Hypoglycemia", "Hyperglycemia"]
TARGET_F1_MIN = 0.90
TARGET_F1_MAX = 0.95


def evaluate_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Optional[list] = None,
    split_name: str = "evaluation",
    print_report: bool = True,
    custom_preds: Optional[np.ndarray] = None,
) -> dict:
    """
    Evaluate a trained XGBoost model.

    Args:
        model: Trained XGBClassifier.
        X: Feature matrix.
        y: True labels (0=Normal, 1=Hypo, 2=Hyper).
        feature_names: List of feature names for importance display.
        split_name: Label for logging (e.g. 'validation', 'test').
        print_report: Whether to log the classification report.
        custom_preds: If provided, use these predictions instead of model.predict(X).

    Returns:
        dict with all metrics.
    """
    y_pred = custom_preds if custom_preds is not None else model.predict(X)
    y_proba = model.predict_proba(X)

    accuracy = accuracy_score(y, y_pred)
    f1_macro = f1_score(y, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y, y_pred, average="weighted", zero_division=0)

    precision, recall, f1, support = precision_recall_fscore_support(
        y, y_pred, labels=[0, 1, 2], zero_division=0
    )

    cm = confusion_matrix(y, y_pred, labels=[0, 1, 2])

    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        per_class[str(i)] = {
            "name": name,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    metrics = {
        "split": split_name,
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }

    if print_report:
        _log_report(metrics, cm)

    return metrics


def evaluate_by_dataset(
    model,
    df: pd.DataFrame,
    feature_names: list,
) -> dict:
    """
    Evaluate model separately for each source dataset.
    Useful for detecting which real-world data generalizes well.

    Args:
        model: Trained XGBClassifier.
        df: DataFrame with features, targets, and 'dataset' column.
        feature_names: Feature column names.

    Returns:
        dict mapping dataset_name → metrics dict.
    """
    from src.features import prepare_training_matrix

    results = {}
    for dataset_name, group in df.groupby("dataset"):
        try:
            X, y, _ = prepare_training_matrix(group)
            if len(y) < 10:
                logger.warning("Dataset %s has too few samples (%d), skipping", dataset_name, len(y))
                continue
            metrics = evaluate_model(model, X, y, feature_names, split_name=dataset_name, print_report=False)
            results[dataset_name] = metrics
            logger.info(
                "Dataset %s — F1-macro: %.4f | Hypo recall: %.4f | Hyper recall: %.4f",
                dataset_name,
                metrics["f1_macro"],
                metrics["per_class"]["1"]["recall"],
                metrics["per_class"]["2"]["recall"],
            )
        except Exception as exc:
            logger.warning("Could not evaluate dataset %s: %s", dataset_name, exc)

    return results


def check_target(f1_macro: float) -> str:
    """Return status string relative to the 90-95% target."""
    if f1_macro < TARGET_F1_MIN:
        gap = TARGET_F1_MIN - f1_macro
        return f"❌ BELOW TARGET by {gap:.3f} — retrain with adjusted params"
    elif f1_macro > TARGET_F1_MAX:
        return f"⚠️ ABOVE TARGET ({f1_macro:.3f}) — possible overfitting, check test set"
    else:
        return f"✅ TARGET MET ({f1_macro:.3f}) — in range [{TARGET_F1_MIN:.0%}, {TARGET_F1_MAX:.0%}]"


def save_evaluation_report(metrics: dict, path: str):
    """Save full evaluation metrics to JSON."""
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Evaluation report saved to %s", path)


def _log_report(metrics: dict, cm: np.ndarray):
    split = metrics["split"]
    logger.info("─" * 50)
    logger.info("Evaluation: %s", split.upper())
    logger.info("  Accuracy:    %.4f", metrics["accuracy"])
    logger.info("  F1-macro:    %.4f", metrics["f1_macro"])
    logger.info("  F1-weighted: %.4f", metrics["f1_weighted"])
    logger.info("  Per-class:")
    for cls_str, cls_data in metrics["per_class"].items():
        logger.info(
            "    %-15s  P=%.3f  R=%.3f  F1=%.3f  (n=%d)",
            cls_data["name"],
            cls_data["precision"],
            cls_data["recall"],
            cls_data["f1"],
            cls_data["support"],
        )
    logger.info("  Confusion matrix (rows=true, cols=pred):")
    headers = "         " + "  ".join(f"{n[:5]:>6}" for n in CLASS_NAMES)
    logger.info(headers)
    for i, row in enumerate(cm):
        logger.info("  %-10s %s", CLASS_NAMES[i][:10], "  ".join(f"{v:>6}" for v in row))
    logger.info("  %s", check_target(metrics["f1_macro"]))
    logger.info("─" * 50)
