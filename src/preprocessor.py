"""
preprocessor.py — Normalize and unify all datasets to a common format.

Pipeline:
  1. Resample to 1-minute intervals (forward-fill, within-session gaps only)
  2. Fill missing auxiliary columns with dataset-specific medians
  3. Remove sessions with insufficient data (< MIN_SESSION_MINUTES)
  4. Output: one row per minute per patient
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MIN_SESSION_MINUTES = 60    # Drop sessions shorter than this
MAX_GAP_MINUTES = 30        # Don't interpolate across gaps wider than this
GLUCOSE_RANGE = (20.0, 600.0)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline.

    Args:
        df: Combined output from data_loader.load_all() with unified columns.

    Returns:
        Clean DataFrame resampled to 1-min intervals, ready for feature engineering.
    """
    df = df.copy()
    df = _validate_columns(df)
    df = _drop_outliers(df)

    # Process per patient to avoid cross-patient interpolation
    patient_frames = []
    for pid, group in df.groupby("patient_id"):
        processed = _process_patient(pid, group)
        if processed is not None:
            patient_frames.append(processed)

    if not patient_frames:
        raise RuntimeError("No patient data survived preprocessing.")

    result = pd.concat(patient_frames, ignore_index=True)
    result = result.sort_values(["patient_id", "time"]).reset_index(drop=True)

    logger.info(
        "Preprocessing complete: %d rows, %d patients, %d datasets",
        len(result),
        result["patient_id"].nunique(),
        result["dataset"].nunique(),
    )
    return result


def _validate_columns(df: pd.DataFrame) -> pd.DataFrame:
    required = {"patient_id", "time", "glucose", "dataset"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["glucose"] = pd.to_numeric(df["glucose"], errors="coerce")
    df = df.dropna(subset=["time", "glucose"])
    return df


def _drop_outliers(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df[df["glucose"].between(*GLUCOSE_RANGE)].copy()
    dropped = before - len(df)
    if dropped:
        logger.info("Dropped %d rows with glucose outside %s", dropped, GLUCOSE_RANGE)
    return df


def _process_patient(patient_id: str, df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Resample a single patient's data to 1-min intervals."""
    df = df.sort_values("time").drop_duplicates(subset=["time"])
    df = df.set_index("time")

    # Identify continuous sessions (split on gaps > MAX_GAP_MINUTES)
    time_diffs = df.index.to_series().diff()
    gap_mask = time_diffs > pd.Timedelta(minutes=MAX_GAP_MINUTES)
    session_ids = gap_mask.cumsum()

    session_frames = []
    for sid, session in df.groupby(session_ids):
        if len(session) < 2:
            continue
        duration_min = (session.index[-1] - session.index[0]).total_seconds() / 60
        if duration_min < MIN_SESSION_MINUTES:
            continue

        resampled = _resample_session(session)
        if resampled is not None:
            resampled["patient_id"] = patient_id
            resampled["dataset"] = df["dataset"].iloc[0] if "dataset" in df.columns else "unknown"
            session_frames.append(resampled)

    if not session_frames:
        logger.debug("Patient %s: no sessions survived, skipping", patient_id)
        return None

    result = pd.concat(session_frames).reset_index()
    result = result.rename(columns={"index": "time"}) if "index" in result.columns else result.reset_index()
    if "time" not in result.columns and result.index.name == "time":
        result = result.reset_index()

    return result


def _resample_session(session: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Resample a continuous session DataFrame to 1-minute frequency."""
    numeric_cols = ["glucose", "heart_rate", "steps", "calories", "carbs", "insulin"]
    available = [c for c in numeric_cols if c in session.columns]

    session_numeric = session[available].copy()
    for col in available:
        session_numeric[col] = pd.to_numeric(session_numeric[col], errors="coerce")

    # Resample to 1-min: mean within each minute, then interpolate
    resampled = session_numeric.resample("1min").mean()

    # Interpolate glucose only (not auxiliary sensors — they stay NaN between readings)
    resampled["glucose"] = resampled["glucose"].interpolate(
        method="time", limit=MAX_GAP_MINUTES, limit_direction="forward"
    )

    # Forward-fill auxiliary columns (they're valid until next reading)
    for col in ["heart_rate", "steps", "calories"]:
        if col in resampled.columns:
            resampled[col] = resampled[col].ffill(limit=5).bfill(limit=5)

    # Carbs and insulin: fill with 0 (no meal/dose = 0, not missing)
    for col in ["carbs", "insulin"]:
        if col in resampled.columns:
            resampled[col] = resampled[col].fillna(0.0)
        else:
            resampled[col] = 0.0

    # Drop rows where glucose still NaN after interpolation
    resampled = resampled.dropna(subset=["glucose"])

    if len(resampled) < MIN_SESSION_MINUTES:
        return None

    # Fill remaining NaNs with per-column medians
    for col in ["heart_rate", "steps", "calories"]:
        if col in resampled.columns:
            median = resampled[col].median()
            resampled[col] = resampled[col].fillna(median if pd.notna(median) else 0.0)
        else:
            resampled[col] = 0.0

    return resampled


def get_patient_splits(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> tuple:
    """
    Patient-based train/val/test split to avoid data leakage.

    Splits at the PATIENT level — no patient appears in more than one split.
    This is critical for honest evaluation of generalization.

    Returns:
        (train_df, val_df, test_df)
    """
    rng = np.random.default_rng(random_state)
    patients = df["patient_id"].unique()
    rng.shuffle(patients)

    n = len(patients)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))

    test_patients = patients[:n_test]
    val_patients = patients[n_test:n_test + n_val]
    train_patients = patients[n_test + n_val:]

    train_df = df[df["patient_id"].isin(train_patients)].copy()
    val_df = df[df["patient_id"].isin(val_patients)].copy()
    test_df = df[df["patient_id"].isin(test_patients)].copy()

    logger.info(
        "Split — Train: %d patients (%d rows) | Val: %d patients (%d rows) | Test: %d patients (%d rows)",
        len(train_patients), len(train_df),
        len(val_patients), len(val_df),
        len(test_patients), len(test_df),
    )
    return train_df, val_df, test_df
