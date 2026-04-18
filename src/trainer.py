"""
trainer.py — XGBoost/LightGBM training pipeline for GlucPred v2.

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
    "n_estimators": 3000,
    "max_depth": 8,
    "learning_rate": 0.01,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "gamma": 0.3,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "max_delta_step": 1,
    "eval_metric": "mlogloss",
    "use_label_encoder": False,
    "random_state": 42,
    "tree_method": "hist",
    "early_stopping_rounds": 100,
}

CLASS_NAMES = {0: "Normal", 1: "Hypoglycemia", 2: "Hyperglycemia"}
# Moderate minority class weights — now that extrapolation features carry the signal
CLASS_WEIGHTS = {0: 1.0, 1: 2.5, 2: 2.5}

# Two-stage params: Stage1 detects any episode, Stage2 classifies Hypo vs Hyper
PARAMS_STAGE1 = {
    "n_estimators": 3000,
    "max_depth": 7,
    "learning_rate": 0.008,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "gamma": 0.2,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "eval_metric": "logloss",
    "use_label_encoder": False,
    "random_state": 42,
    "tree_method": "hist",
    "early_stopping_rounds": 100,
}

# LightGBM Stage 1 — leaf-wise growth, native class imbalance handling
PARAMS_STAGE1_LGBM = {
    "n_estimators": 3000,
    "num_leaves": 127,       # ≈ max_depth 7 equivalent (2^7 - 1)
    "learning_rate": 0.008,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "is_unbalance": True,    # Native class imbalance — no SMOTE needed
    "random_state": 42,
    "verbosity": -1,
    "n_jobs": -1,
    "early_stopping_rounds": 100,
}

PARAMS_STAGE2 = {
    "n_estimators": 1500,
    "max_depth": 6,
    "learning_rate": 0.01,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "gamma": 0.1,
    "min_child_weight": 3,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "use_label_encoder": False,
    "random_state": 42,
    "tree_method": "hist",
    "early_stopping_rounds": 75,
}

# Binary S2 params — one per episode class; scale_pos_weight set at runtime
# Best config: iter 24 (lr=0.005, n=4000) — F1=0.8748
PARAMS_STAGE2_BINARY = {
    "n_estimators": 4000,
    "max_depth": 6,
    "learning_rate": 0.005,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "gamma": 0.3,
    "min_child_weight": 1,
    "reg_alpha": 0.2,
    "reg_lambda": 2.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "use_label_encoder": False,
    "random_state": 42,
    "tree_method": "hist",
    "early_stopping_rounds": 200,
}

# Number of S2 ensemble members — trains N models with different seeds and averages probas
N_ENSEMBLE_S2 = 5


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

    # In XGBoost >= 2.0 early_stopping_rounds goes in the constructor
    early_stopping_rounds = params.pop("early_stopping_rounds", 50)

    model = XGBClassifier(**params, n_jobs=-1, early_stopping_rounds=early_stopping_rounds)

    logger.info("Training XGBoost (n_estimators=%d, lr=%.3f)...", params.get("n_estimators", 1000), params.get("learning_rate", 0.02))
    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    # Restore early_stopping_rounds for later reference
    params["early_stopping_rounds"] = early_stopping_rounds

    metrics = evaluate_model(model, X_val, y_val, feature_names, split_name="validation")

    # Optimize per-class probability thresholds to maximize F1-macro
    best_thresholds, metrics_thresh = _optimize_thresholds(model, X_val, y_val)
    logger.info("Threshold-optimized F1-macro: %.4f (thresholds: %s)",
                metrics_thresh["f1_macro"], best_thresholds)

    # Use threshold-optimized metrics if better
    if metrics_thresh["f1_macro"] > metrics["f1_macro"]:
        logger.info("Using threshold-optimized predictions")
        metrics = metrics_thresh
        metrics["thresholds"] = best_thresholds

    model_path = os.path.join(output_dir, f"{model_name}.joblib")
    # Save model alongside optimized thresholds
    joblib.dump({"model": model, "thresholds": best_thresholds}, model_path)
    logger.info("Model saved to %s", model_path)

    importance_path = os.path.join(output_dir, f"{model_name}_feature_importance.json")
    _save_feature_importance(model, feature_names, importance_path)

    metrics_path = os.path.join(output_dir, f"{model_name}_metrics.json")
    _save_metrics(metrics, horizon_minutes, params, metrics_path)

    result = {
        "model_path": model_path,
        "f1_macro": metrics["f1_macro"],
        "metrics": metrics,
        "thresholds": best_thresholds,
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


def train_two_stage(
    train_df,
    val_df,
    horizon_minutes: int = 10,
    output_dir: str = "models",
    model_name: str = "episode_predictor",
) -> dict:
    """
    Two-stage cascade with binary S2 classifiers (iter 15+):
      Stage 1 — Binary: Normal vs Episode (any), XGBoost + SMOTE 7%
      Stage 2 — Two binary models: S2_hypo (Hypo vs rest) + S2_hyper (Hyper vs rest)
                Hard Normal mining for S2 training sets.
    """
    from src.evaluator import evaluate_model
    from sklearn.metrics import f1_score, classification_report

    os.makedirs(output_dir, exist_ok=True)

    logger.info("Preparing training matrix...")
    X_train, y_train, feature_names = prepare_training_matrix(train_df)
    X_val, y_val, _ = prepare_training_matrix(val_df)

    logger.info("Train: %d samples | Val: %d samples", len(y_train), len(y_val))
    logger.info("Train class dist — Normal: %d, Hypo: %d, Hyper: %d",
                (y_train == 0).sum(), (y_train == 1).sum(), (y_train == 2).sum())

    # ── Stage 1: Normal vs Episode ──────────────────────────────────────
    logger.info("─" * 50)
    logger.info("STAGE 1: Normal vs Episode  [XGBoost + SMOTE 7%%]")
    logger.info("─" * 50)

    y_train_s1 = (y_train > 0).astype(int)
    y_val_s1 = (y_val > 0).astype(int)

    # SMOTE: episode → 7% of Normal count (proven best from iter 10)
    X_s1, y_s1 = _apply_smote(X_train, y_train_s1, smote_ratio=0.07)
    early_s1 = PARAMS_STAGE1.pop("early_stopping_rounds", 100)
    model_s1 = XGBClassifier(**PARAMS_STAGE1, n_jobs=-1, early_stopping_rounds=early_s1)
    PARAMS_STAGE1["early_stopping_rounds"] = early_s1
    model_s1.fit(
        X_s1, y_s1,
        eval_set=[(X_val, y_val_s1)],
        verbose=50,
    )

    # Store Stage 1 proba for joint optimization after Stage 2 is trained
    proba_s1_val = model_s1.predict_proba(X_val)[:, 1]

    # ── Stage 2: Binary Hypo + Binary Hyper classifiers ────────────────
    logger.info("─" * 50)
    logger.info("STAGE 2: Binary Hypo + Binary Hyper (separate classifiers)")
    logger.info("─" * 50)

    # Hard Normal mining — Normal samples Stage 1 would confuse for episodes
    # Iter 22: threshold 0.08 → more Hard Normals; strong S2 regularization prevents overfit
    proba_s1_train = model_s1.predict_proba(X_train)[:, 1]
    normal_train_mask = (y_train == 0)
    hard_normal_mask_tr = normal_train_mask & (proba_s1_train >= 0.08)
    X_hard_normal_tr = X_train[hard_normal_mask_tr]
    hard_n_cap = 6000
    if len(X_hard_normal_tr) > hard_n_cap:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_hard_normal_tr), hard_n_cap, replace=False)
        X_hard_normal_tr = X_hard_normal_tr[idx]

    normal_val_mask = (y_val == 0)
    hard_normal_mask_val = normal_val_mask & (proba_s1_val >= 0.08)
    X_hard_normal_val = X_val[hard_normal_mask_val]
    val_cap = 1500
    if len(X_hard_normal_val) > val_cap:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_hard_normal_val), val_cap, replace=False)
        X_hard_normal_val = X_hard_normal_val[idx]

    # Episode subsets
    X_hypo_tr  = X_train[y_train == 1];  X_hypo_val  = X_val[y_val == 1]
    X_hyper_tr = X_train[y_train == 2];  X_hyper_val = X_val[y_val == 2]

    logger.info(
        "Stage 2: HardNormal_tr=%d, HardNormal_val=%d | Hypo_tr=%d, Hyper_tr=%d",
        len(X_hard_normal_tr), len(X_hard_normal_val), len(X_hypo_tr), len(X_hyper_tr),
    )

    # S2_hypo: Hypo(1) vs HardNormal+Hyper(0) — ensemble of N_ENSEMBLE models
    X_s2h_tr = np.vstack([X_hard_normal_tr, X_hypo_tr,  X_hyper_tr])
    y_s2h_tr = np.concatenate([
        np.zeros(len(X_hard_normal_tr), dtype=int),
        np.ones(len(X_hypo_tr), dtype=int),
        np.zeros(len(X_hyper_tr), dtype=int),
    ])
    X_s2h_val = np.vstack([X_hard_normal_val, X_hypo_val,  X_hyper_val])
    y_s2h_val = np.concatenate([
        np.zeros(len(X_hard_normal_val), dtype=int),
        np.ones(len(X_hypo_val), dtype=int),
        np.zeros(len(X_hyper_val), dtype=int),
    ])
    spw_hypo = (y_s2h_tr == 0).sum() / max((y_s2h_tr == 1).sum(), 1)
    early_s2 = PARAMS_STAGE2_BINARY.get("early_stopping_rounds", 75)
    logger.info("S2_Hypo: %d Neg | %d Pos | scale_pos_weight=%.2f | ensemble=%d",
                (y_s2h_tr == 0).sum(), (y_s2h_tr == 1).sum(), spw_hypo, N_ENSEMBLE_S2)

    s2_hypo_models = []
    for seed in range(42, 42 + N_ENSEMBLE_S2):
        params = {k: v for k, v in PARAMS_STAGE2_BINARY.items() if k != "early_stopping_rounds"}
        params["random_state"] = seed
        m = XGBClassifier(**params, scale_pos_weight=spw_hypo, n_jobs=-1, early_stopping_rounds=early_s2)
        m.fit(X_s2h_tr, y_s2h_tr, eval_set=[(X_s2h_val, y_s2h_val)], verbose=False)
        logger.info("  S2_Hypo seed=%d  best_iter=%d  logloss=%.5f",
                    seed, m.best_iteration, m.best_score)
        s2_hypo_models.append(m)

    # S2_hyper: Hyper(1) vs HardNormal+Hypo(0) — ensemble of N_ENSEMBLE models
    X_s2hr_tr = np.vstack([X_hard_normal_tr, X_hypo_tr,  X_hyper_tr])
    y_s2hr_tr = np.concatenate([
        np.zeros(len(X_hard_normal_tr), dtype=int),
        np.zeros(len(X_hypo_tr), dtype=int),
        np.ones(len(X_hyper_tr), dtype=int),
    ])
    X_s2hr_val = np.vstack([X_hard_normal_val, X_hypo_val,  X_hyper_val])
    y_s2hr_val = np.concatenate([
        np.zeros(len(X_hard_normal_val), dtype=int),
        np.zeros(len(X_hypo_val), dtype=int),
        np.ones(len(X_hyper_val), dtype=int),
    ])
    spw_hyper = (y_s2hr_tr == 0).sum() / max((y_s2hr_tr == 1).sum(), 1)
    logger.info("S2_Hyper: %d Neg | %d Pos | scale_pos_weight=%.2f | ensemble=%d",
                (y_s2hr_tr == 0).sum(), (y_s2hr_tr == 1).sum(), spw_hyper, N_ENSEMBLE_S2)

    s2_hyper_models = []
    for seed in range(42, 42 + N_ENSEMBLE_S2):
        params = {k: v for k, v in PARAMS_STAGE2_BINARY.items() if k != "early_stopping_rounds"}
        params["random_state"] = seed
        m = XGBClassifier(**params, scale_pos_weight=spw_hyper, n_jobs=-1, early_stopping_rounds=early_s2)
        m.fit(X_s2hr_tr, y_s2hr_tr, eval_set=[(X_s2hr_val, y_s2hr_val)], verbose=False)
        logger.info("  S2_Hyper seed=%d  best_iter=%d  logloss=%.5f",
                    seed, m.best_iteration, m.best_score)
        s2_hyper_models.append(m)

    # ── Joint threshold optimization (after all models trained) ─────────
    logger.info("─" * 50)
    logger.info("JOINT THRESHOLD OPTIMIZATION (S1 + S2_hypo + S2_hyper)")
    logger.info("─" * 50)

    # Precompute all val probas once — average over ensemble, then threshold search is pure numpy (fast)
    # S2 ensemble: average probability across all N_ENSEMBLE_S2 models
    X_val_with_s1 = X_val  # iter 18: no S1 proba appended (reverted)
    proba_s2_hypo_val  = np.mean([m.predict_proba(X_val_with_s1)[:, 1] for m in s2_hypo_models], axis=0)
    proba_s2_hyper_val = np.mean([m.predict_proba(X_val_with_s1)[:, 1] for m in s2_hyper_models], axis=0)

    best_s1_thresh, best_s1_f1 = 0.45, 0.0
    for t in np.arange(0.05, 0.75, 0.025):
        ep_mask = proba_s1_val >= t
        y_pred = np.zeros(len(X_val), dtype=int)
        if ep_mask.sum() > 0:
            y_pred[ep_mask & (proba_s2_hyper_val >= 0.5)] = 2
            y_pred[ep_mask & (proba_s2_hypo_val  >= 0.5)] = 1  # hypo overrides
        f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
        if f1 > best_s1_f1:
            best_s1_f1 = f1
            best_s1_thresh = t

    ep_pred_val = (proba_s1_val >= best_s1_thresh).astype(int)
    ep_recall = ep_pred_val[y_val_s1 == 1].mean() if (y_val_s1 == 1).sum() > 0 else 0
    ep_prec   = (y_val_s1[ep_pred_val == 1] == 1).mean() if ep_pred_val.sum() > 0 else 0
    logger.info("Best S1 threshold=%.3f  Combined-F1=%.4f  EpRecall=%.4f  EpPrec=%.4f",
                best_s1_thresh, best_s1_f1, ep_recall, ep_prec)

    # ── Cascade + Direct blending (iter 28) ─────────────────────────────
    # Direct model (no cascade) has Hypo recall=0.87 vs cascade 0.79.
    # Blend probabilities: final = (1-α)*cascade + α*direct, optimise α on val.
    logger.info("─" * 50)
    logger.info("TRAINING DIRECT MODEL FOR BLENDING")
    logger.info("─" * 50)
    DIRECT_WEIGHTS = {0: 1.0, 1: 30.0, 2: 50.0}
    sample_weights_tr = np.array([DIRECT_WEIGHTS[int(c)] for c in y_train])
    direct_params = {
        "n_estimators": 3000,
        "max_depth": 7,
        "learning_rate": 0.008,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "gamma": 0.2,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "use_label_encoder": False,
        "random_state": 42,
        "tree_method": "hist",
        "n_jobs": -1,
    }
    direct_model = XGBClassifier(**direct_params, early_stopping_rounds=100)
    direct_model.fit(
        X_train, y_train,
        sample_weight=sample_weights_tr,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    logger.info("Direct model: best_iter=%d  mlogloss=%.5f",
                direct_model.best_iteration, direct_model.best_score)

    # Precompute direct probabilities on val once
    proba_direct_val = direct_model.predict_proba(X_val)   # shape (n, 3)

    # Build cascade probabilities matrix from precomputed per-class probas
    # cascade: col0=normal, col1=hypo, col2=hyper
    proba_cascade_val = np.column_stack([
        1.0 - proba_s1_val,              # P(Normal) from S1
        proba_s1_val * proba_s2_hypo_val,   # P(Hypo): S1 episode × S2 hypo
        proba_s1_val * proba_s2_hyper_val,  # P(Hyper): S1 episode × S2 hyper
    ])

    # Grid search: blend ratio α, hypo threshold, hyper threshold
    best_blend_f1 = 0.0
    best_alpha = 0.3
    best_blend_thresholds = {"hypo": 0.5, "hyper": 0.5}

    for alpha in np.arange(0.10, 0.71, 0.05):
        blended = (1.0 - alpha) * proba_cascade_val + alpha * proba_direct_val
        for t_hypo in np.arange(0.10, 0.90, 0.02):
            for t_hyper in np.arange(0.10, 0.90, 0.02):
                y_pred_b = np.zeros(len(y_val), dtype=int)
                ep_mask_b = (blended[:, 1] >= t_hypo) | (blended[:, 2] >= t_hyper)
                y_pred_b[blended[:, 2] >= t_hyper] = 2
                y_pred_b[blended[:, 1] >= t_hypo]  = 1   # Hypo overrides
                f1_b = f1_score(y_val, y_pred_b, average="macro", zero_division=0)
                if f1_b > best_blend_f1:
                    best_blend_f1 = f1_b
                    best_alpha = float(alpha)
                    best_blend_thresholds = {"hypo": float(t_hypo), "hyper": float(t_hyper)}

    blended_val = (1.0 - best_alpha) * proba_cascade_val + best_alpha * proba_direct_val
    y_pred_blend = np.zeros(len(y_val), dtype=int)
    y_pred_blend[blended_val[:, 2] >= best_blend_thresholds["hyper"]] = 2
    y_pred_blend[blended_val[:, 1] >= best_blend_thresholds["hypo"]]  = 1
    f1_blend = f1_score(y_val, y_pred_blend, average="macro", zero_division=0)
    logger.info("Blend α=%.2f thresholds=%s → F1=%.4f", best_alpha, best_blend_thresholds, f1_blend)
    logger.info("\n%s", classification_report(y_val, y_pred_blend,
                target_names=["Normal", "Hypoglycemia", "Hyperglycemia"], zero_division=0))
    logger.info("─" * 50)

    y_pred_combined, probabilities = _cascade_predict(
        model_s1, s2_hypo_models, s2_hyper_models, X_val, best_s1_thresh
    )
    f1 = f1_score(y_val, y_pred_combined, average="macro", zero_division=0)
    logger.info("\n%s", classification_report(y_val, y_pred_combined,
                target_names=["Normal", "Hypoglycemia", "Hyperglycemia"], zero_division=0))
    logger.info("Combined F1-macro: %.4f", f1)

    # Fine-tune S2 thresholds
    best_s2_thresholds = _optimize_binary_s2_thresholds(
        proba_s1_val, proba_s2_hypo_val, proba_s2_hyper_val, y_val, best_s1_thresh
    )
    y_pred_opt, _ = _cascade_predict(
        model_s1, s2_hypo_models, s2_hyper_models, X_val, best_s1_thresh,
        hypo_thresh=best_s2_thresholds["hypo"],
        hyper_thresh=best_s2_thresholds["hyper"],
    )
    f1_opt = f1_score(y_val, y_pred_opt, average="macro", zero_division=0)
    logger.info("Threshold-optimized F1-macro: %.4f  thresholds=%s", f1_opt, best_s2_thresholds)

    if f1_opt > f1:
        y_pred_combined = y_pred_opt
        f1 = f1_opt

    # Use blend if it beats cascade
    use_blend = f1_blend > f1
    if use_blend:
        y_pred_combined = y_pred_blend
        f1 = f1_blend
        logger.info("✅ BLEND beats cascade! F1=%.4f (α=%.2f)", f1, best_alpha)
    else:
        logger.info("Cascade wins over blend: cascade F1=%.4f vs blend F1=%.4f", f1, f1_blend)

    # ── Save ────────────────────────────────────────────────────────────
    model_path = os.path.join(output_dir, f"{model_name}.joblib")
    artifact = {
        "stage1":           model_s1,
        "stage2_hypo":      s2_hypo_models,    # list of N_ENSEMBLE_S2 models
        "stage2_hyper":     s2_hyper_models,   # list of N_ENSEMBLE_S2 models
        "s2_mode":          "binary_split",
        "s2_use_s1_proba":  False,
        "s2_ensemble":      True,
        "s1_threshold":     best_s1_thresh,
        "s2_thresholds":    best_s2_thresholds,
        "feature_names":    feature_names,
        "s1_algo":          "xgboost",
        # Blend components (included regardless — predictor.py decides which to use)
        "direct_model":         direct_model,
        "blend_alpha":          best_alpha if use_blend else 0.0,
        "blend_thresholds":     best_blend_thresholds,
        "use_blend":            use_blend,
    }
    joblib.dump(artifact, model_path)
    logger.info("Two-stage model saved to %s", model_path)

    _save_feature_importance(model_s1, feature_names,
                             os.path.join(output_dir, f"{model_name}_s1_feature_importance.json"))
    _save_feature_importance(s2_hypo_models[0], feature_names,
                             os.path.join(output_dir, f"{model_name}_s2h_feature_importance.json"))
    _save_feature_importance(s2_hyper_models[0], feature_names,
                             os.path.join(output_dir, f"{model_name}_s2hr_feature_importance.json"))

    metrics = {
        "f1_macro": f1,
        "accuracy": float((y_pred_combined == y_val).mean()),
        "s1_threshold": best_s1_thresh,
        "s2_thresholds": best_s2_thresholds,
    }
    metrics_path = os.path.join(output_dir, f"{model_name}_metrics.json")
    with open(metrics_path, "w") as fp:
        json.dump({"horizon_minutes": horizon_minutes, "metrics": metrics}, fp, indent=2)

    _log_summary_two_stage(y_val, y_pred_combined, f1)
    return {"model_path": model_path, "f1_macro": f1, "metrics": metrics}


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _cascade_predict(
    model_s1, model_s2_hypo, model_s2_hyper, X: np.ndarray, s1_thresh: float,
    hypo_thresh: float = 0.5, hyper_thresh: float = 0.5,
    use_s1_proba: bool = False,
) -> tuple:
    """
    Two-stage cascade prediction with binary S2 classifiers (single or ensemble).
    model_s2_hypo / model_s2_hyper may be a single model OR a list of models.
    When a list, probabilities are averaged (ensemble).
    Hypo takes priority when both signals fire above threshold.
    Returns (y_pred, probabilities) where probabilities has shape (n, 3).
    """
    proba_s1 = model_s1.predict_proba(X)[:, 1]   # P(episode)
    ep_mask = proba_s1 >= s1_thresh

    y_pred = np.zeros(len(X), dtype=int)          # Default: Normal
    prob_normal = 1.0 - proba_s1
    prob_hypo   = np.zeros(len(X))
    prob_hyper  = np.zeros(len(X))

    if ep_mask.sum() > 0:
        X_ep = X[ep_mask]
        if use_s1_proba:
            X_ep = np.hstack([X_ep, proba_s1[ep_mask].reshape(-1, 1)])

        # Support single model or list (ensemble)
        hypo_list  = model_s2_hypo  if isinstance(model_s2_hypo,  list) else [model_s2_hypo]
        hyper_list = model_s2_hyper if isinstance(model_s2_hyper, list) else [model_s2_hyper]
        p_h  = np.mean([m.predict_proba(X_ep)[:, 1] for m in hypo_list],  axis=0)
        p_hr = np.mean([m.predict_proba(X_ep)[:, 1] for m in hyper_list], axis=0)

        ep_preds = np.zeros(ep_mask.sum(), dtype=int)           # Default: Normal
        ep_preds[p_hr >= hyper_thresh] = 2                      # Hyper
        ep_preds[p_h  >= hypo_thresh]  = 1                      # Hypo overrides Hyper

        y_pred[ep_mask] = ep_preds
        prob_hypo[ep_mask]  = proba_s1[ep_mask] * p_h
        prob_hyper[ep_mask] = proba_s1[ep_mask] * p_hr

    probabilities = np.column_stack([prob_normal, prob_hypo, prob_hyper])
    return y_pred, probabilities


def _optimize_binary_s2_thresholds(
    proba_s1_val: np.ndarray,
    proba_s2_hypo_val: np.ndarray,
    proba_s2_hyper_val: np.ndarray,
    y_val: np.ndarray,
    s1_thresh: float,
) -> dict:
    """Grid search binary S2 thresholds to maximise combined F1-macro.
    Operates entirely on precomputed probabilities — no model inference calls."""
    from sklearn.metrics import f1_score as _f1_score

    ep_mask = proba_s1_val >= s1_thresh
    best_f1, best = 0.0, {"hypo": 0.5, "hyper": 0.5}

    for t_hypo in np.arange(0.10, 0.90, 0.02):
        for t_hyper in np.arange(0.10, 0.90, 0.02):
            y_pred = np.zeros(len(y_val), dtype=int)
            if ep_mask.sum() > 0:
                # Hyper first, then hypo overrides (hypo is clinically more urgent)
                y_pred[ep_mask & (proba_s2_hyper_val >= t_hyper)] = 2
                y_pred[ep_mask & (proba_s2_hypo_val  >= t_hypo)]  = 1
            f1 = _f1_score(y_val, y_pred, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best = {"hypo": float(t_hypo), "hyper": float(t_hyper)}

    logger.info("Best binary S2 thresholds: Hypo=%.2f Hyper=%.2f → F1=%.4f",
                best["hypo"], best["hyper"], best_f1)
    return best


def _optimize_stage2_thresholds(
    model_s1, model_s2, X_val: np.ndarray, y_val: np.ndarray, s1_thresh: float
) -> dict:
    """Legacy 3-class S2 threshold search — kept for backward compatibility."""
    from sklearn.metrics import f1_score as _f1_score
    n_classes_s2 = model_s2.n_classes_

    # Precompute S1 proba once
    proba_s1 = model_s1.predict_proba(X_val)[:, 1]
    ep_mask = proba_s1 >= s1_thresh

    best_f1 = 0.0

    if n_classes_s2 == 3:
        # Precompute S2 proba on the episode subset once
        proba_s2 = np.zeros((len(X_val), 3))
        if ep_mask.sum() > 0:
            proba_s2[ep_mask] = model_s2.predict_proba(X_val[ep_mask])

        best = {"normal": 0.5, "hypo": 0.5, "hyper": 0.5}
        for t_normal in np.arange(0.30, 0.80, 0.10):
            for t_hypo in np.arange(0.30, 0.90, 0.05):
                for t_hyper in np.arange(0.30, 0.90, 0.05):
                    y_pred = np.zeros(len(y_val), dtype=int)
                    if ep_mask.sum() > 0:
                        # argmax with threshold overrides: assign to class with highest
                        # proba above its threshold; fall back to argmax
                        p_sub = proba_s2[ep_mask]
                        threshed = p_sub.copy()
                        threshed[:, 0] = np.where(p_sub[:, 0] >= t_normal, p_sub[:, 0], -1)
                        threshed[:, 1] = np.where(p_sub[:, 1] >= t_hypo, p_sub[:, 1], -1)
                        threshed[:, 2] = np.where(p_sub[:, 2] >= t_hyper, p_sub[:, 2], -1)
                        s2_pred = np.argmax(threshed, axis=1)
                        y_pred[ep_mask] = s2_pred  # 0=Normal, 1=Hypo, 2=Hyper
                    f1 = _f1_score(y_val, y_pred, average="macro", zero_division=0)
                    if f1 > best_f1:
                        best_f1 = f1
                        best = {"normal": float(t_normal),
                                "hypo": float(t_hypo), "hyper": float(t_hyper)}
        logger.info("Best S2 thresholds (3-class): Normal=%.2f Hypo=%.2f Hyper=%.2f → F1=%.4f",
                    best["normal"], best["hypo"], best["hyper"], best_f1)
    else:
        # Precompute S2 proba on episode subset once
        proba_s2 = np.zeros((len(X_val), 2))
        if ep_mask.sum() > 0:
            proba_s2[ep_mask] = model_s2.predict_proba(X_val[ep_mask])

        best = {"hypo": 0.5, "hyper": 0.5}
        for t_hypo in np.arange(0.30, 0.90, 0.05):
            for t_hyper in np.arange(0.30, 0.90, 0.05):
                y_pred = np.zeros(len(y_val), dtype=int)
                if ep_mask.sum() > 0:
                    p_sub = proba_s2[ep_mask]
                    threshed = p_sub.copy()
                    threshed[:, 0] = np.where(p_sub[:, 0] >= t_hypo, p_sub[:, 0], -1)
                    threshed[:, 1] = np.where(p_sub[:, 1] >= t_hyper, p_sub[:, 1], -1)
                    s2_pred = np.argmax(threshed, axis=1)
                    y_pred[ep_mask] = s2_pred + 1  # 0→Hypo, 1→Hyper
                f1 = _f1_score(y_val, y_pred, average="macro", zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best = {"hypo": float(t_hypo), "hyper": float(t_hyper)}
        logger.info("Best S2 thresholds (2-class): Hypo=%.2f Hyper=%.2f → F1=%.4f",
                    best["hypo"], best["hyper"], best_f1)
    return best


def _log_summary_two_stage(y_true, y_pred, f1_macro: float):
    from sklearn.metrics import classification_report, confusion_matrix
    logger.info("=" * 50)
    logger.info("TWO-STAGE TRAINING COMPLETE")
    logger.info("  F1-macro: %.4f", f1_macro)
    target_met = ("✅ TARGET MET (90-95%)" if 0.90 <= f1_macro <= 0.95
                  else "⚠️  ABOVE TARGET" if f1_macro > 0.95
                  else f"❌ BELOW TARGET — retrain needed (gap={0.90 - f1_macro:.4f})")
    logger.info("  %s", target_met)
    logger.info("=" * 50)


def _apply_smote(X: np.ndarray, y: np.ndarray, smote_ratio: float = 0.10) -> tuple:
    """
    Oversample minority classes with SMOTE.
    smote_ratio: minority target as fraction of majority class.
                 0.10 = minority becomes 10% of majority (proven best from iter 2).
    """
    unique, counts = np.unique(y, return_counts=True)
    count_map = dict(zip(unique.tolist(), counts.tolist()))
    logger.info("Before SMOTE: %s", count_map)

    majority_count = int(counts.max())
    target_count = max(int(majority_count * smote_ratio), int(counts.min()) + 1)

    sampling_strategy = {
        int(cls): max(target_count, int(count))
        for cls, count in zip(unique, counts)
        if int(count) < target_count
    }

    if not sampling_strategy:
        logger.info("SMOTE not needed — all classes at or above target")
        return X, y

    minority_existing = [int(count) for cls, count in zip(unique, counts) if int(cls) in sampling_strategy]
    k_neighbors = min(5, min(minority_existing) - 1) if minority_existing else 1

    if k_neighbors < 1:
        logger.warning("Not enough samples for SMOTE, skipping")
        return X, y

    smote = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=k_neighbors, random_state=42)
    X_res, y_res = smote.fit_resample(X, y)

    unique2, counts2 = np.unique(y_res, return_counts=True)
    logger.info("After SMOTE: %s", dict(zip(unique2.tolist(), counts2.tolist())))
    return X_res, y_res



def _optimize_thresholds(model, X_val: np.ndarray, y_val: np.ndarray) -> tuple:
    """
    Find per-class probability thresholds that maximize F1-macro on validation set.
    Returns (thresholds_dict, metrics_dict).
    """
    from sklearn.metrics import f1_score

    proba = model.predict_proba(X_val)  # shape (n, 3)
    n_classes = proba.shape[1]

    best_thresholds = [0.5] * n_classes
    best_f1 = 0.0

    # Grid search over thresholds for minority classes (1=Hypo, 2=Hyper)
    threshold_grid = np.arange(0.05, 0.90, 0.05)

    for t1 in threshold_grid:
        for t2 in threshold_grid:
            thresholds = [0.5, t1, t2]
            preds = _apply_thresholds(proba, thresholds)
            f1 = f1_score(y_val, preds, average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresholds = thresholds

    logger.info("Best thresholds: Normal=%.2f Hypo=%.2f Hyper=%.2f → F1=%.4f",
                best_thresholds[0], best_thresholds[1], best_thresholds[2], best_f1)

    # Re-evaluate with best thresholds
    from src.evaluator import evaluate_model
    preds = _apply_thresholds(proba, best_thresholds)
    metrics = evaluate_model(model, X_val, y_val, split_name="validation_thresh",
                              print_report=True, custom_preds=preds)

    return {0: best_thresholds[0], 1: best_thresholds[1], 2: best_thresholds[2]}, metrics


def _apply_thresholds(proba: np.ndarray, thresholds: list) -> np.ndarray:
    """Apply per-class probability thresholds. Argmax after scaling by 1/threshold."""
    scaled = proba / np.array(thresholds)
    return np.argmax(scaled, axis=1)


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

def train_direct_multiclass(
    train_df,
    val_df,
    horizon_minutes: int = 10,
    output_dir: str = "models",
    model_name: str = "episode_predictor",
) -> dict:
    """
    Direct 3-class XGBoost (no cascade, no SMOTE).
    Trains on ALL samples with heavy class sample weights.
    Normal=1, Hypo×30, Hyper×50 — brings effective ratio to ~1:3-4.
    Advantage: S1 never filters out borderline episodes before S2 sees them.
    """
    from sklearn.metrics import f1_score, classification_report

    os.makedirs(output_dir, exist_ok=True)

    X_train, y_train, feature_names = prepare_training_matrix(train_df)
    X_val, y_val, _ = prepare_training_matrix(val_df)

    unique_tr, counts_tr = np.unique(y_train, return_counts=True)
    logger.info("Train: %d samples | class dist — %s", len(y_train),
                dict(zip(unique_tr.tolist(), counts_tr.tolist())))
    logger.info("Val:   %d samples | class dist — %s", len(y_val),
                dict(zip(*[v.tolist() for v in np.unique(y_val, return_counts=True)])))

    # Aggressive class weights: bring Hypo/Hyper to ~30-50x to compensate 1:100+ imbalance
    DIRECT_WEIGHTS = {0: 1.0, 1: 30.0, 2: 50.0}
    sample_weights = np.array([DIRECT_WEIGHTS[int(c)] for c in y_train])
    logger.info("Sample weights: Normal=%.0f, Hypo=%.0f, Hyper=%.0f",
                DIRECT_WEIGHTS[0], DIRECT_WEIGHTS[1], DIRECT_WEIGHTS[2])

    params = {
        "n_estimators": 3000,
        "max_depth": 7,
        "learning_rate": 0.008,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "gamma": 0.2,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "use_label_encoder": False,
        "random_state": 42,
        "tree_method": "hist",
        "n_jobs": -1,
    }
    early_stopping = 100
    model = XGBClassifier(**params, early_stopping_rounds=early_stopping)

    logger.info("─" * 50)
    logger.info("DIRECT 3-CLASS XGBoost (n=%d, depth=%d, lr=%.3f)",
                params["n_estimators"], params["max_depth"], params["learning_rate"])
    logger.info("─" * 50)
    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_val, y_val)],
        verbose=200,
    )

    # Pre-threshold eval
    proba_val = model.predict_proba(X_val)
    y_pred_default = np.argmax(proba_val, axis=1)
    f1_default = f1_score(y_val, y_pred_default, average="macro", zero_division=0)
    logger.info("─" * 50)
    logger.info("PRE-THRESHOLD EVALUATION")
    logger.info("─" * 50)
    logger.info("\n%s", classification_report(
        y_val, y_pred_default,
        target_names=["Normal", "Hypoglycemia", "Hyperglycemia"],
        zero_division=0,
    ))
    logger.info("Default F1-macro: %.4f", f1_default)

    # Fine-grain threshold optimization over all 3 classes
    logger.info("─" * 50)
    logger.info("THRESHOLD OPTIMIZATION")
    logger.info("─" * 50)
    best_f1_thresh = 0.0
    best_thresholds = [0.5, 0.5, 0.5]
    # Grid: Normal threshold fixed at 0.5; optimize Hypo (t1) and Hyper (t2)
    for t1 in np.arange(0.10, 0.60, 0.025):
        for t2 in np.arange(0.10, 0.60, 0.025):
            thresholds = [0.5, float(t1), float(t2)]
            scaled = proba_val / np.array(thresholds)
            y_pred_t = np.argmax(scaled, axis=1)
            f1_t = f1_score(y_val, y_pred_t, average="macro", zero_division=0)
            if f1_t > best_f1_thresh:
                best_f1_thresh = f1_t
                best_thresholds = thresholds

    logger.info("Best thresholds: Normal=%.3f Hypo=%.3f Hyper=%.3f → F1=%.4f",
                best_thresholds[0], best_thresholds[1], best_thresholds[2], best_f1_thresh)

    # Final eval with optimized thresholds
    scaled_best = proba_val / np.array(best_thresholds)
    y_pred_final = np.argmax(scaled_best, axis=1)
    f1_final = f1_score(y_val, y_pred_final, average="macro", zero_division=0)
    logger.info("─" * 50)
    logger.info("FINAL EVALUATION (threshold-optimized)")
    logger.info("─" * 50)
    logger.info("\n%s", classification_report(
        y_val, y_pred_final,
        target_names=["Normal", "Hypoglycemia", "Hyperglycemia"],
        zero_division=0,
    ))
    logger.info("Optimized F1-macro: %.4f", f1_final)

    # Save
    model_path = os.path.join(output_dir, f"{model_name}.joblib")
    artifact = {
        "model": model,
        "thresholds": best_thresholds,
        "mode": "direct_multiclass",
        "feature_names": feature_names,
    }
    joblib.dump(artifact, model_path)
    logger.info("Direct multiclass model saved to %s", model_path)

    _save_feature_importance(model, feature_names,
                             os.path.join(output_dir, f"{model_name}_feature_importance.json"))

    metrics = {"f1_macro": f1_final, "thresholds": best_thresholds}
    with open(os.path.join(output_dir, f"{model_name}_metrics.json"), "w") as fp:
        json.dump({"horizon_minutes": horizon_minutes, "metrics": metrics}, fp, indent=2)

    logger.info("=" * 50)
    logger.info("DIRECT MULTICLASS TRAINING COMPLETE")
    logger.info("  F1-macro: %.4f", f1_final)
    target_met = ("✅ TARGET MET (90-95%)" if 0.90 <= f1_final <= 0.95
                  else "⚠️  ABOVE TARGET" if f1_final > 0.95
                  else f"❌ BELOW TARGET — retrain needed (gap={0.90 - f1_final:.4f})")
    logger.info("  %s", target_met)
    logger.info("=" * 50)

    return {"model_path": model_path, "f1_macro": f1_final, "metrics": metrics}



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
    parser.add_argument("--two-stage", action="store_true", default=True,
                        help="Use two-stage cascade (Normal→Episode, Hypo→Hyper). Default: on")
    parser.add_argument("--single-stage", action="store_true",
                        help="Force single-stage multiclass XGBoost")
    parser.add_argument("--direct", action="store_true",
                        help="Direct 3-class XGBoost (no cascade, heavy class weights)")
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
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(processed_path)
        # Check if features already computed (skip re-engineering)
        schema_names = pf.schema_arrow.names
        if "target" in schema_names and "is_predictive" in schema_names and "glucose_velocity" in schema_names:
            logger.info("Features already present in parquet — loading directly (skipping re-engineering)")
            # Sample to fit in RAM: use only predictive rows, read in chunks
            import pyarrow as pa
            chunks = []
            for batch in pf.iter_batches(batch_size=500_000, columns=schema_names):
                tbl = batch.to_pandas()
                tbl = tbl[tbl["is_predictive"] == 1]
                chunks.append(tbl)
                del tbl
            df = pd.concat(chunks, ignore_index=True)
            del chunks
            import gc; gc.collect()
            logger.info("Loaded %d predictive rows, %d patients", len(df), df["patient_id"].nunique())
        else:
            df = pd.read_parquet(processed_path)
            logger.info("Creating features...")
            df = create_features(df)
            logger.info("Creating targets (horizon=%d min)...", args.horizon)
            df = create_targets(df, horizon_minutes=args.horizon)
    else:
        df = pd.read_csv(processed_path, parse_dates=["time"])
        logger.info("Creating features...")
        df = create_features(df)

    if "target" not in df.columns:
        logger.info("Creating targets (horizon=%d min)...", args.horizon)
        df = create_targets(df, horizon_minutes=args.horizon)

    if args.cv:
        train_with_cv(df, horizon_minutes=args.horizon, output_dir=args.output_dir)
    elif args.single_stage:
        train_df, val_df, test_df = get_patient_splits(df)
        result = train(
            train_df, val_df,
            horizon_minutes=args.horizon,
            output_dir=args.output_dir,
            use_smote=not args.no_smote,
        )
        logger.info("Final F1-macro on validation: %.4f", result["f1_macro"])
    elif args.direct:
        train_df, val_df, test_df = get_patient_splits(df)
        result = train_direct_multiclass(
            train_df, val_df,
            horizon_minutes=args.horizon,
            output_dir=args.output_dir,
        )
        logger.info("Final F1-macro on validation: %.4f", result["f1_macro"])
    else:
        # Default: two-stage cascade with binary S2
        train_df, val_df, test_df = get_patient_splits(df)
        result = train_two_stage(
            train_df, val_df,
            horizon_minutes=args.horizon,
            output_dir=args.output_dir,
        )
        logger.info("Final F1-macro on validation: %.4f", result["f1_macro"])


if __name__ == "__main__":
    main()
