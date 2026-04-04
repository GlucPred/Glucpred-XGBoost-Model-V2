"""
eval_test_set.py — Evaluate the saved best model on the held-out test split.

Usage:
    python scripts/eval_test_set.py --processed-dir data/processed --horizon 10

Produces:
    models/test_set_metrics.json
"""

import argparse
import json
import logging
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features import create_features, create_targets, prepare_training_matrix
from src.preprocessor import get_patient_splits
from src.trainer import _cascade_predict

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

CLASS_NAMES = ["Normal", "Hypoglycemia", "Hyperglycemia"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate best model on test set")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--model", default="models/episode_predictor.joblib")
    parser.add_argument("--output", default="models/test_set_metrics.json")
    args = parser.parse_args()

    processed_path = os.path.join(args.processed_dir, "combined.parquet")
    logger.info("Loading data from %s", processed_path)
    df = pd.read_parquet(processed_path)

    logger.info("Creating features + targets (horizon=%d min)...", args.horizon)
    df = create_features(df)
    df = create_targets(df, horizon_minutes=args.horizon)

    _, _, test_df = get_patient_splits(df)

    X_test, y_test, feature_names = prepare_training_matrix(test_df)
    logger.info("Test set: %d samples | Hypo=%d | Hyper=%d | Normal=%d",
                len(y_test),
                (y_test == 1).sum(),
                (y_test == 2).sum(),
                (y_test == 0).sum())

    logger.info("Loading model from %s", args.model)
    artifact = joblib.load(args.model)

    model_s1     = artifact["stage1"]
    s2_hypos     = artifact["stage2_hypo"]
    s2_hypers    = artifact["stage2_hyper"]
    s1_thresh    = artifact["s1_threshold"]
    s2_thresholds = artifact["s2_thresholds"]

    logger.info("Running cascade inference on test set...")
    hypo_thresh  = s2_thresholds.get("hypo",  0.32)
    hyper_thresh = s2_thresholds.get("hyper", 0.58)
    y_pred, _ = _cascade_predict(
        model_s1, s2_hypos, s2_hypers,
        X_test, s1_thresh, hypo_thresh, hyper_thresh
    )

    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_per = f1_score(y_test, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    logger.info("\n" + "─" * 55)
    logger.info("TEST SET RESULTS  (horizon=%d min, %d patients)", args.horizon, test_df["patient_id"].nunique())
    logger.info("─" * 55)
    logger.info(classification_report(y_test, y_pred,
                                       target_names=CLASS_NAMES,
                                       zero_division=0))
    logger.info("F1-macro: %.4f", f1_macro)
    logger.info("─" * 55)
    logger.info("Confusion matrix (rows=true, cols=pred):")
    header = "         " + "  ".join(f"{n[:5]:>6}" for n in CLASS_NAMES)
    logger.info(header)
    for i, row in enumerate(cm):
        logger.info("  %-10s %s", CLASS_NAMES[i][:10], "  ".join(f"{v:>6}" for v in row))
    logger.info("─" * 55)

    per_class_dict = {}
    from sklearn.metrics import precision_recall_fscore_support
    prec, rec, f1, supp = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1, 2], zero_division=0
    )
    for i, name in enumerate(CLASS_NAMES):
        per_class_dict[str(i)] = {
            "name": name,
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(supp[i]),
        }

    metrics = {
        "split": "test",
        "horizon_minutes": args.horizon,
        "n_patients": int(test_df["patient_id"].nunique()),
        "n_samples": int(len(y_test)),
        "f1_macro": float(f1_macro),
        "per_class": per_class_dict,
        "confusion_matrix": cm.tolist(),
        "thresholds": {
            "s1": float(s1_thresh),
            "s2_hypo": float(s2_thresholds.get("hypo", 0)),
            "s2_hyper": float(s2_thresholds.get("hyper", 0)),
        },
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("\nTest metrics saved to %s", args.output)

    if f1_macro >= 0.90:
        logger.info("🎉 TARGET MET: F1=%.4f ≥ 0.90 — run scripts/notify.py", f1_macro)
    else:
        logger.info("⚠️  F1=%.4f below 0.90 target (gap=%.4f)", f1_macro, 0.90 - f1_macro)

    return metrics


if __name__ == "__main__":
    main()
