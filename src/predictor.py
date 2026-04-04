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
        self.model = joblib.load(model_path)
        self.model_path = model_path
        logger.info("Loaded model from %s", model_path)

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

        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)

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
        if not hasattr(self.model, "feature_importances_"):
            return pd.DataFrame()
        fi = self.model.feature_importances_
        names = getattr(self.model, "feature_names_in_", [f"f{i}" for i in range(len(fi))])
        return (
            pd.DataFrame({"feature": names, "importance": fi})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    # ─────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────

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
