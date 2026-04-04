"""
predictor.py — Inference interface for GlucPred v2.

COMPATIBLE with v1 EpisodePredictor interface used by analysis-service.
The Flask analysis-service loads this class and calls predict().
No changes needed to the backend when upgrading model.
"""

import logging
import os
from typing import Union

import joblib
import numpy as np
import pandas as pd

from src.data_loader import _read_csv_auto, _assign_metadata
from src.features import create_features, get_feature_columns

logger = logging.getLogger(__name__)

PRED_LABELS = {
    0: "Sin episodio",
    1: "Futura hipoglucemia",
    2: "Futura hiperglucemia",
}

ALERT_THRESHOLDS = {
    "Bajo": 0.3,
    "Medio": 0.6,
}


class EpisodePredictor:
    """
    Load a trained GlucPred XGBoost model and make predictions.

    Usage (same as v1):
        predictor = EpisodePredictor("models/episode_predictor.joblib")
        results = predictor.predict(df)          # DataFrame input
        results = predictor.predict("data.csv")  # CSV file input
    """

    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        artifact = joblib.load(model_path)
        self.model_path = model_path

        # Two-stage cascade format (iter 8+)
        if isinstance(artifact, dict) and "stage1" in artifact:
            self.two_stage = True
            self.stage1 = artifact["stage1"]
            self.s1_threshold = artifact.get("s1_threshold", 0.5)
            self.s2_thresholds = artifact.get("s2_thresholds", {"hypo": 0.5, "hyper": 0.5})
            self.model = None
            self.thresholds = None
            self.s2_mode = artifact.get("s2_mode", "3class")

            if self.s2_mode == "binary_split":
                # Iter 15+: two binary classifiers; iter 18+: may be ensemble (list)
                raw_hypo  = artifact["stage2_hypo"]
                raw_hyper = artifact["stage2_hyper"]
                # Normalise to list for uniform handling
                self.stage2_hypo  = raw_hypo  if isinstance(raw_hypo,  list) else [raw_hypo]
                self.stage2_hyper = raw_hyper if isinstance(raw_hyper, list) else [raw_hyper]
                self.stage2 = None
                self.s2_use_s1_proba = artifact.get("s2_use_s1_proba", False)
                logger.info("Loaded two-stage binary-split model from %s (ensemble=%d)",
                            model_path, len(self.stage2_hypo))
            else:
                # Iter 8-14: single 3-class or 2-class Stage 2
                self.stage2 = artifact.get("stage2")
                self.stage2_hypo  = None
                self.stage2_hyper = None
                self.s2_use_s1_proba = False
                logger.info("Loaded two-stage 3-class model from %s", model_path)

        # Single-stage dict format (iter 3-7)
        elif isinstance(artifact, dict) and "model" in artifact:
            self.two_stage = False
            self.model = artifact["model"]
            self.thresholds = artifact.get("thresholds", {0: 0.5, 1: 0.5, 2: 0.5})
            self.stage1 = None
            self.stage2 = None
            logger.info("Loaded single-stage model (dict format) from %s", model_path)

        # Legacy: raw XGBClassifier
        else:
            self.two_stage = False
            self.model = artifact
            self.thresholds = {0: 0.5, 1: 0.5, 2: 0.5}
            self.stage1 = None
            self.stage2 = None
            logger.info("Loaded legacy model from %s", model_path)

    def predict(
        self,
        data: Union[str, pd.DataFrame],
        horizon_minutes: int = 10,
        patient_id: str = "live",
    ) -> pd.DataFrame:
        """
        Run episode prediction on CGM data.

        Args:
            data: CSV filepath OR DataFrame with at minimum:
                  [time, glucose] columns. Optional: heart_rate, steps,
                  calories, carbs, insulin.
            horizon_minutes: Unused at inference time (model is fixed),
                             kept for API compatibility.
            patient_id: Label to assign to rows (default "live").

        Returns:
            DataFrame with columns:
                time, glucose, prediction, pred_label,
                prob_no_episode, prob_hypo, prob_hyper, alert_level
            Returns empty DataFrame if no valid samples.
        """
        df = self._load_data(data, patient_id)

        if df.empty:
            logger.warning("No valid data to predict on")
            return pd.DataFrame()

        # Feature engineering
        try:
            df = create_features(df)
        except Exception as exc:
            logger.error("Feature engineering failed: %s", exc)
            return pd.DataFrame()

        X, meta = self._prepare_features(df)

        if X.shape[0] == 0:
            logger.warning("No rows available for prediction after feature prep")
            return pd.DataFrame()

        if self.two_stage:
            predictions, probabilities = self._predict_two_stage(X)
        else:
            probabilities = self.model.predict_proba(X)
            if self.thresholds:
                thresholds = [self.thresholds.get(i, 0.5) for i in range(3)]
                scaled = probabilities / np.array(thresholds)
                predictions = np.argmax(scaled, axis=1)
            else:
                predictions = np.argmax(probabilities, axis=1)

        results = meta.copy()
        results["prediction"] = predictions
        results["pred_label"] = [PRED_LABELS.get(p, "Desconocido") for p in predictions]
        results["prob_no_episode"] = probabilities[:, 0]
        results["prob_hypo"] = probabilities[:, 1]
        results["prob_hyper"] = probabilities[:, 2]
        results["alert_level"] = [
            self._alert_level(ph, phr) for ph, phr in zip(probabilities[:, 1], probabilities[:, 2])
        ]

        return results.reset_index(drop=True)

    def predict_single(
        self,
        glucose: float,
        heart_rate: float = 70.0,
        calories: float = 5.0,
        steps: float = 50.0,
        hour: int = None,
        dayofweek: int = None,
        carbs: float = 0.0,
        insulin: float = 0.0,
    ) -> tuple:
        """
        Predict from a single current glucose reading + context.
        Builds a synthetic 2-hour history using the provided values.

        Returns:
            (prediction_label: str, probabilities: dict)
        """
        import datetime

        now = datetime.datetime.now()
        if hour is None:
            hour = now.hour
        if dayofweek is None:
            dayofweek = now.weekday()

        # Build 2h history (120 rows) with the given values
        timestamps = pd.date_range(end=now, periods=120, freq="1min")
        df = pd.DataFrame({
            "time": timestamps,
            "glucose": np.linspace(max(70, glucose - 5), glucose, 120),  # slight gradient
            "heart_rate": heart_rate,
            "steps": steps,
            "calories": calories,
            "carbs": [carbs if i >= 115 else 0.0 for i in range(120)],  # recent meal
            "insulin": [insulin if i >= 115 else 0.0 for i in range(120)],
            "patient_id": "single",
            "dataset": "live",
        })

        results = self.predict(df, patient_id="single")

        if results.empty:
            return "Sin episodio", {"Normal": 1.0, "Hipoglucemia": 0.0, "Hiperglucemia": 0.0}

        last = results.iloc[-1]
        label = last["pred_label"]
        probs = {
            "Normal": float(last["prob_no_episode"]),
            "Hipoglucemia": float(last["prob_hypo"]),
            "Hiperglucemia": float(last["prob_hyper"]),
        }
        return label, probs

    def get_feature_importance(self) -> pd.DataFrame:
        """Return feature importance as a sorted DataFrame."""
        model = self.stage1 if self.two_stage else self.model
        if model is None or not hasattr(model, "feature_importances_"):
            return pd.DataFrame()
        fi = model.feature_importances_
        names = getattr(model, "feature_names_in_", [f"f{i}" for i in range(len(fi))])
        return (
            pd.DataFrame({"feature": names, "importance": fi})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    # ─────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────

    def _predict_two_stage(self, X: np.ndarray) -> tuple:
        """Cascade inference: Stage1 (Normal vs Episode) → Stage2 (binary Hypo + binary Hyper)."""
        proba_s1 = self.stage1.predict_proba(X)[:, 1]  # P(episode)
        ep_mask = proba_s1 >= self.s1_threshold

        y_pred = np.zeros(len(X), dtype=int)  # Default: Normal
        prob_normal = 1.0 - proba_s1
        prob_hypo   = np.zeros(len(X))
        prob_hyper  = np.zeros(len(X))

        if ep_mask.sum() > 0:
            if self.s2_mode == "binary_split":
                # Iter 15+: binary split; iter 18+: ensemble of models (list)
                t_hypo  = self.s2_thresholds.get("hypo",  0.5)
                t_hyper = self.s2_thresholds.get("hyper", 0.5)
                X_ep = X[ep_mask]
                if self.s2_use_s1_proba:
                    X_ep = np.hstack([X_ep, proba_s1[ep_mask].reshape(-1, 1)])
                # Average across ensemble members
                p_h  = np.mean([m.predict_proba(X_ep)[:, 1] for m in self.stage2_hypo],  axis=0)
                p_hr = np.mean([m.predict_proba(X_ep)[:, 1] for m in self.stage2_hyper], axis=0)

                ep_preds = np.zeros(ep_mask.sum(), dtype=int)
                ep_preds[p_hr >= t_hyper] = 2         # Hyper
                ep_preds[p_h  >= t_hypo]  = 1         # Hypo overrides Hyper
                y_pred[ep_mask] = ep_preds
                prob_hypo[ep_mask]  = proba_s1[ep_mask] * p_h
                prob_hyper[ep_mask] = proba_s1[ep_mask] * p_hr

            else:
                # Iter 8-14: single 3-class or 2-class Stage 2 (backward compat)
                proba_s2 = self.stage2.predict_proba(X[ep_mask])
                n_classes_s2 = proba_s2.shape[1]

                if n_classes_s2 == 3:
                    t_normal = self.s2_thresholds.get("normal", 0.5)
                    t_hypo   = self.s2_thresholds.get("hypo",   0.5)
                    t_hyper  = self.s2_thresholds.get("hyper",  0.5)
                    scaled = proba_s2 / np.array([t_normal, t_hypo, t_hyper])
                    s2_pred = np.argmax(scaled, axis=1)
                    y_pred[ep_mask] = s2_pred
                    prob_hypo[ep_mask]  = proba_s1[ep_mask] * proba_s2[:, 1]
                    prob_hyper[ep_mask] = proba_s1[ep_mask] * proba_s2[:, 2]
                    s2_normal_local = (s2_pred == 0)
                    global_norm_mask = np.zeros(len(X), dtype=bool)
                    global_norm_mask[ep_mask] = s2_normal_local
                    prob_normal[global_norm_mask] = (
                        proba_s1[global_norm_mask] * proba_s2[s2_normal_local, 0]
                    )
                else:
                    t_hypo  = self.s2_thresholds.get("hypo",  0.5)
                    t_hyper = self.s2_thresholds.get("hyper", 0.5)
                    hypo_scaled  = proba_s2[:, 0] / t_hypo
                    hyper_scaled = proba_s2[:, 1] / t_hyper
                    s2_pred = np.where(hypo_scaled >= hyper_scaled, 0, 1)
                    y_pred[ep_mask] = s2_pred + 1
                    prob_hypo[ep_mask]  = proba_s1[ep_mask] * proba_s2[:, 0]
                    prob_hyper[ep_mask] = proba_s1[ep_mask] * proba_s2[:, 1]

        probabilities = np.column_stack([prob_normal, prob_hypo, prob_hyper])
        return y_pred, probabilities

    def _load_data(self, data: Union[str, pd.DataFrame], patient_id: str) -> pd.DataFrame:
        """Load and minimally validate input data."""
        if isinstance(data, str):
            raw = _read_csv_auto(data)
            # Map common column names
            col_map = {
                "Timestamp": "time", "timestamp": "time", "datetime": "time",
                "Libre GL": "glucose", "Dexcom GL": "glucose", "glucose_mg_dl": "glucose",
                "HR": "heart_rate", "heart_rate": "heart_rate",
                "Calories (Activity)": "calories",
                "Steps": "steps",
                "Carbs": "carbs",
            }
            raw = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
            df = raw
        else:
            df = data.copy()

        if "time" not in df.columns or "glucose" not in df.columns:
            logger.error("Input must have at least 'time' and 'glucose' columns")
            return pd.DataFrame()

        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        df["glucose"] = pd.to_numeric(df["glucose"], errors="coerce")
        df = df.dropna(subset=["time", "glucose"])

        if "patient_id" not in df.columns:
            df["patient_id"] = patient_id
        if "dataset" not in df.columns:
            df["dataset"] = "live"

        for col in ["heart_rate", "steps", "calories", "carbs", "insulin"]:
            if col not in df.columns:
                df[col] = np.nan

        return df.sort_values("time").reset_index(drop=True)

    def _prepare_features(self, df: pd.DataFrame) -> tuple:
        """Extract X matrix and metadata from featured DataFrame."""
        feature_cols = get_feature_columns(df)

        # Keep only rows with valid glucose
        valid = df[df["glucose"].between(20, 600)].copy()

        meta = valid[["time", "glucose"]].copy()
        X = valid[feature_cols].fillna(0).values.astype(np.float32)

        return X, meta

    @staticmethod
    def _alert_level(prob_hypo: float, prob_hyper: float) -> str:
        """Map probabilities to alert level string."""
        risk = max(prob_hypo, prob_hyper)
        if risk >= ALERT_THRESHOLDS["Medio"]:
            return "Alto"
        elif risk >= ALERT_THRESHOLDS["Bajo"]:
            return "Medio"
        return "Bajo"
