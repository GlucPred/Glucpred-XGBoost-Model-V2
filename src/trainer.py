"""
trainer.py — XGBoost training pipeline for GlucPred v2.

Usage:
    python -m src.trainer --data-dir data/processed --output-dir models

Runs training WITHOUT executing automatically. Call main() or use CLI.
Target: F1-macro 90-95% on real data with patient-based splits.
"""

import argparse
import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.features import prepare_training_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Hyperparameters (proven from v1, tuned for real data)
# ─────────────────────────────────────────────
DEFAULT_PARAMS = {
    "n_estimators": 1000,
    "max_depth": 6,
    "learning_rate": 0.02,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "gamma": 0.2,
    "min_child_weight": 5,
    "reg_alpha": 0.3,
    "reg_lambda": 1.5,
    "max_delta_step": 1,
    "eval_metric": "mlogloss",
    "use_label_encoder": False,
    "random_state": 42,
    "tree_method": "hist",   # Fast CPU training
    "early_stopping_rounds": 50,
}

CLASS_NAMES = {0: "Normal", 1: "Hypoglycemia", 2: "Hyperglycemia"}
CLASS_WEIGHTS = {0: 1.05, 1: 1.15, 2: 1.10}  # boost minority classes


def train(
    train_df,
    val_df,
    horizon_minutes: int = 10,
    output_dir: str = "models",
    params: dict = None,
    use_smote: bool = True,
    model_name: str = "episode_predictor",
) -> dict:
    """
    Train XGBoost on train_df, evaluate on val_df.

    Args:
        train_df: Training DataFrame (features + targets already created).
        val_df:   Validation DataFrame (features + targets already created).
        horizon_minutes: Prediction horizon (used only for logging/metadata).
        output_dir: Directory to save the trained model.
        params: XGBoost hyperparameters (defaults to DEFAULT_PARAMS).
        use_smote: Apply SMOTE to oversample minority classes.
        model_name: Filename prefix for saved model.

    Returns:
        dict with metrics and model path.
    """
    from src.evaluator import evaluate_model

    params = {**DEFAULT_PARAMS, **(params or {})}
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Preparing training matrix...")
    X_train, y_train, feature_names = prepare_training_matrix(train_df)
    X_val, y_val, _ = prepare_training_matrix(val_df)

    logger.info("Train: %d samples | Val: %d samples", len(y_train), len(y_val))

    if use_smote:
        X_train, y_train = _apply_smote(X_train, y_train)

    sample_weights = _compute_sample_weights(y_train)

    # Separate early_stopping_rounds from init params
    early_stopping_rounds = params.pop("early_stopping_rounds", 50)

    model = XGBClassifier(**params, n_jobs=-1)

    logger.info("Training XGBoost (n_estimators=%d, lr=%.3f)...", params.get("n_estimators", 1000), params.get("learning_rate", 0.02))
    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        verbose=50,
        early_stopping_rounds=early_stopping_rounds,
    )

    # Restore early_stopping_rounds for later reference
    params["early_stopping_rounds"] = early_stopping_rounds

    metrics = evaluate_model(model, X_val, y_val, feature_names, split_name="validation")

    model_path = os.path.join(output_dir, f"{model_name}.joblib")
    joblib.dump(model, model_path)
    logger.info("Model saved to %s", model_path)

    importance_path = os.path.join(output_dir, f"{model_name}_feature_importance.json")
    _save_feature_importance(model, feature_names, importance_path)

    metrics_path = os.path.join(output_dir, f"{model_name}_metrics.json")
    _save_metrics(metrics, horizon_minutes, params, metrics_path)

    result = {
        "model_path": model_path,
        "f1_macro": metrics["f1_macro"],
        "metrics": metrics,
    }

    _log_summary(metrics)
    return result


def train_with_cv(
    df,
    n_splits: int = 5,
    horizon_minutes: int = 10,
    output_dir: str = "models",
    params: dict = None,
) -> dict:
    """
    Patient-based cross-validation for robust evaluation.
    Splits patients into folds — no patient appears in both train and val.
    """
    from src.evaluator import evaluate_model

    params = {**DEFAULT_PARAMS, **(params or {})}
    os.makedirs(output_dir, exist_ok=True)

    patients = df["patient_id"].unique()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Use patient-level labels for stratification (majority class per patient)
    patient_labels = (
        df.groupby("patient_id")["dataset"]
        .first()
        .reset_index()
    )
    all_fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(patients, np.zeros(len(patients)))):
        train_patients = patients[train_idx]
        val_patients = patients[val_idx]

        train_df = df[df["patient_id"].isin(train_patients)]
        val_df = df[df["patient_id"].isin(val_patients)]

        logger.info("Fold %d/%d — Train: %d patients, Val: %d patients",
                    fold + 1, n_splits, len(train_patients), len(val_patients))

        result = train(
            train_df, val_df,
            horizon_minutes=horizon_minutes,
            output_dir=output_dir,
            params=params,
            model_name=f"episode_predictor_fold{fold + 1}",
        )
        all_fold_metrics.append(result["f1_macro"])

    avg_f1 = np.mean(all_fold_metrics)
    std_f1 = np.std(all_fold_metrics)
    logger.info("CV Result: F1-macro = %.3f ± %.3f", avg_f1, std_f1)

    return {"cv_f1_mean": avg_f1, "cv_f1_std": std_f1, "fold_f1s": all_fold_metrics}


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _apply_smote(X: np.ndarray, y: np.ndarray) -> tuple:
    """Oversample minority classes with SMOTE."""
    unique, counts = np.unique(y, return_counts=True)
    logger.info("Before SMOTE: %s", dict(zip(unique, counts)))

    min_count = counts.min()
    k_neighbors = min(5, min_count - 1)

    if k_neighbors < 1:
        logger.warning("Not enough samples for SMOTE, skipping")
        return X, y

    smote = SMOTE(k_neighbors=k_neighbors, random_state=42)
    X_res, y_res = smote.fit_resample(X, y)

    unique2, counts2 = np.unique(y_res, return_counts=True)
    logger.info("After SMOTE: %s", dict(zip(unique2, counts2)))
    return X_res, y_res


def _compute_sample_weights(y: np.ndarray) -> np.ndarray:
    """Compute per-sample weights boosting minority classes."""
    base_weights = compute_sample_weight("balanced", y)
    boost = np.vectorize(CLASS_WEIGHTS.get)(y)
    return base_weights * boost


def _save_feature_importance(model, feature_names: list, path: str):
    importance = model.feature_importances_
    fi = sorted(
        zip(feature_names, importance),
        key=lambda x: x[1], reverse=True
    )
    fi_dict = {name: float(imp) for name, imp in fi}
    with open(path, "w") as f:
        json.dump(fi_dict, f, indent=2)
    logger.info("Feature importance saved to %s", path)


def _save_metrics(metrics: dict, horizon: int, params: dict, path: str):
    output = {
        "horizon_minutes": horizon,
        "hyperparameters": {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool))},
        "metrics": metrics,
    }
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info("Metrics saved to %s", path)


def _log_summary(metrics: dict):
    logger.info("=" * 50)
    logger.info("TRAINING COMPLETE")
    logger.info("  F1-macro:  %.4f", metrics["f1_macro"])
    logger.info("  Accuracy:  %.4f", metrics["accuracy"])
    logger.info("  Per-class F1:")
    for cls, name in CLASS_NAMES.items():
        f1 = metrics.get("per_class", {}).get(str(cls), {}).get("f1", 0)
        logger.info("    %s: %.4f", name, f1)
    target_met = "✅ TARGET MET (90-95%)" if 0.90 <= metrics["f1_macro"] <= 0.95 else \
                 "⚠️ ABOVE TARGET" if metrics["f1_macro"] > 0.95 else "❌ BELOW TARGET — retrain needed"
    logger.info("  %s", target_met)
    logger.info("=" * 50)


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train GlucPred XGBoost v2")
    parser.add_argument("--processed-dir", default="data/processed",
                        help="Directory with processed parquet/CSV data")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--horizon", type=int, default=10,
                        help="Prediction horizon in minutes")
    parser.add_argument("--no-smote", action="store_true",
                        help="Disable SMOTE oversampling")
    parser.add_argument("--cv", action="store_true",
                        help="Run cross-validation instead of single split")
    args = parser.parse_args()

    import pandas as pd
    from src.preprocessor import get_patient_splits
    from src.features import create_features, create_targets

    # Load processed data
    processed_path = Path(args.processed_dir) / "combined.parquet"
    if not processed_path.exists():
        processed_path = Path(args.processed_dir) / "combined.csv"
    if not processed_path.exists():
        raise FileNotFoundError(f"No processed data found in {args.processed_dir}")

    logger.info("Loading processed data from %s", processed_path)
    if str(processed_path).endswith(".parquet"):
        df = pd.read_parquet(processed_path)
    else:
        df = pd.read_csv(processed_path, parse_dates=["time"])

    logger.info("Creating features...")
    df = create_features(df)

    logger.info("Creating targets (horizon=%d min)...", args.horizon)
    df = create_targets(df, horizon_minutes=args.horizon)

    if args.cv:
        train_with_cv(df, horizon_minutes=args.horizon, output_dir=args.output_dir)
    else:
        train_df, val_df, test_df = get_patient_splits(df)
        result = train(
            train_df, val_df,
            horizon_minutes=args.horizon,
            output_dir=args.output_dir,
            use_smote=not args.no_smote,
        )
        logger.info("Final F1-macro on validation: %.4f", result["f1_macro"])


if __name__ == "__main__":
    main()
