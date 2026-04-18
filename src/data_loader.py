"""
data_loader.py — Dataset-specific loaders for GlucPred v2.

Each loader returns a unified DataFrame with columns:
    patient_id  : str   — unique patient identifier
    time        : datetime — UTC timestamp (or date-shifted)
    glucose     : float — mg/dL (CGM or fingerstick)
    heart_rate  : float — bpm (NaN if unavailable)
    steps       : float — steps per minute (NaN if unavailable)
    calories    : float — kcal/min activity expenditure (NaN if unavailable)
    carbs       : float — grams of carbohydrates (NaN if unavailable)
    insulin     : float — units (basal+bolus combined, NaN if unavailable)
    dataset     : str   — source dataset name
"""

import os
import re
import glob
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

GLUCOSE_RANGE = (20.0, 600.0)  # physiologically plausible mg/dL bounds

UNIFIED_COLUMNS = [
    "patient_id", "time", "glucose", "heart_rate",
    "steps", "calories", "carbs", "insulin", "dataset",
]


def _clean_glucose(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with glucose outside physiological bounds."""
    mask = df["glucose"].between(*GLUCOSE_RANGE)
    dropped = (~mask).sum()
    if dropped:
        logger.warning("Dropped %d rows with glucose outside %s", dropped, GLUCOSE_RANGE)
    return df[mask].copy()


# ─────────────────────────────────────────────
# CGMacros (PhysioNet)
# ─────────────────────────────────────────────
CGMACROS_COL_MAP = {
    "Timestamp": "time",
    "Libre GL": "glucose",
    "Dexcom GL": "glucose_dexcom",
    "HR": "heart_rate",
    "Steps": "steps",
    "Calories (Activity)": "calories",
    "Carbs": "carbs",
}


def load_cgmacros(data_dir: str) -> pd.DataFrame:
    """
    Load all CGMacros CSV files from data_dir.
    Patient ID is derived from filename (e.g. CGMacros-001 → patient_001).
    Prefers Libre GL; falls back to Dexcom GL when Libre is NaN.
    """
    pattern = os.path.join(data_dir, "**", "CGMacros-*.csv")
    files = glob.glob(pattern, recursive=True)
    if not files:
        raise FileNotFoundError(f"No CGMacros-*.csv files found in {data_dir}")

    logger.info("CGMacros: found %d files", len(files))
    parts = []

    for fpath in sorted(files):
        patient_id = _extract_patient_id(fpath, prefix="cgmacros")
        try:
            df = _read_csv_auto(fpath)
            df = df.rename(columns={k: v for k, v in CGMACROS_COL_MAP.items() if k in df.columns})

            # Merge glucose columns: prefer Libre GL
            if "glucose" not in df.columns and "glucose_dexcom" in df.columns:
                df = df.rename(columns={"glucose_dexcom": "glucose"})
            elif "glucose" in df.columns and "glucose_dexcom" in df.columns:
                df["glucose"] = df["glucose"].combine_first(df["glucose_dexcom"])
                df = df.drop(columns=["glucose_dexcom"])

            df = _assign_metadata(df, patient_id, "cgmacros")
            parts.append(df)
        except Exception as exc:
            logger.warning("Skipping %s: %s", fpath, exc)

    result = pd.concat(parts, ignore_index=True)
    result = _clean_glucose(result)
    logger.info("CGMacros: loaded %d rows from %d patients", len(result), result["patient_id"].nunique())
    return result[UNIFIED_COLUMNS]


# ─────────────────────────────────────────────
# BIG IDEAs Lab (PhysioNet)
# ─────────────────────────────────────────────
BIGIDEAS_CGM_PATTERN = re.compile(r"(?i)cgm|glucose|dexcom|libre", re.IGNORECASE)
BIGIDEAS_ACC_PATTERN = re.compile(r"(?i)acc|accel", re.IGNORECASE)
BIGIDEAS_HR_PATTERN = re.compile(r"(?i)^hr_|_hr\.|heart", re.IGNORECASE)


def load_bigideas(data_dir: str) -> pd.DataFrame:
    """
    Load BIG IDEAs Lab glycemic + wearable dataset.
    Structure: one folder per patient, each folder contains separate CSVs
    for CGM (glucose), HR (heart rate), ACC (accelerometer).
    """
    data_path = Path(data_dir)
    patient_dirs = [d for d in data_path.iterdir() if d.is_dir()]

    if not patient_dirs:
        # Flat structure: all CSVs in same directory
        patient_dirs = [data_path]

    logger.info("BIG IDEAs: found %d patient directories", len(patient_dirs))
    parts = []

    for pdir in sorted(patient_dirs):
        patient_id = f"bigideas_{pdir.name}"
        csv_files = list(pdir.glob("*.csv"))
        if not csv_files:
            continue

        cgm_df = hr_df = acc_df = None

        for f in csv_files:
            fname = f.name.lower()
            try:
                if BIGIDEAS_CGM_PATTERN.search(fname):
                    cgm_df = _load_bigideas_cgm(f)
                elif BIGIDEAS_HR_PATTERN.search(fname):
                    hr_df = _load_bigideas_hr(f)
                elif BIGIDEAS_ACC_PATTERN.search(fname):
                    acc_df = _load_bigideas_acc(f)
                else:
                    # Try as CGM if no better match
                    tmp = _read_csv_auto(str(f))
                    if any(c.lower() in ("glucose", "gl", "cgm") for c in tmp.columns):
                        cgm_df = _load_bigideas_cgm(f)
            except Exception as exc:
                logger.warning("Skipping %s: %s", f, exc)

        if cgm_df is None:
            logger.warning("No CGM file found for patient %s, skipping", patient_id)
            continue

        merged = _merge_bigideas(cgm_df, hr_df, acc_df)
        merged = _assign_metadata(merged, patient_id, "bigideas")
        parts.append(merged)

    if not parts:
        raise FileNotFoundError(f"No valid BIG IDEAs data found in {data_dir}")

    result = pd.concat(parts, ignore_index=True)
    result = _clean_glucose(result)
    logger.info("BIG IDEAs: loaded %d rows from %d patients", len(result), result["patient_id"].nunique())
    return result[UNIFIED_COLUMNS]


def _load_bigideas_cgm(fpath: Path) -> pd.DataFrame:
    df = _read_csv_auto(str(fpath))
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    # Dexcom format: filter EGV rows (actual glucose readings)
    if "Event Type" in df.columns:
        df = df[df["Event Type"] == "EGV"].copy()
    time_col = _find_col(df, ["Timestamp (YYYY-MM-DDThh:mm:ss)", "time", "timestamp", "datetime", "date"])
    glucose_col = _find_col(df, ["Glucose Value (mg/dL)", "glucose", "gl", "cgm", "mg/dl", "value"])
    df = df.rename(columns={time_col: "time", glucose_col: "glucose"})
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["glucose"] = pd.to_numeric(df["glucose"], errors="coerce")
    return df[["time", "glucose"]].dropna(subset=["time", "glucose"])


def _load_bigideas_hr(fpath: Path) -> pd.DataFrame:
    df = _read_csv_auto(str(fpath))
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    time_col = _find_col(df, ["time", "timestamp", "datetime", "date"])
    hr_col = _find_col(df, ["hr", "heart_rate", "bpm", "value"])
    df = df.rename(columns={time_col: "time", hr_col: "heart_rate"})
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["heart_rate"] = pd.to_numeric(df["heart_rate"], errors="coerce")
    return df[["time", "heart_rate"]].dropna(subset=["time"])


def _load_bigideas_acc(fpath: Path) -> pd.DataFrame:
    df = _read_csv_auto(str(fpath))
    time_col = _find_col(df, ["time", "timestamp", "datetime"])
    df = df.rename(columns={time_col: "time"})
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    # Compute magnitude as proxy for activity
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if len(num_cols) >= 3:
        df["steps"] = np.sqrt((df[num_cols[:3]] ** 2).sum(axis=1))
    elif len(num_cols) >= 1:
        df["steps"] = df[num_cols[0]].abs()
    return df[["time", "steps"]].dropna(subset=["time"])


def _merge_bigideas(cgm: pd.DataFrame, hr=None, acc=None) -> pd.DataFrame:
    """Merge CGM with HR and ACC using nearest-timestamp join (tolerance=5min)."""
    merged = cgm.set_index("time").sort_index()

    if hr is not None:
        hr = hr.set_index("time").sort_index()
        merged = pd.merge_asof(
            merged, hr, left_index=True, right_index=True,
            tolerance=pd.Timedelta("5min"), direction="nearest"
        )

    if acc is not None:
        acc = acc.set_index("time").sort_index()
        merged = pd.merge_asof(
            merged, acc, left_index=True, right_index=True,
            tolerance=pd.Timedelta("5min"), direction="nearest"
        )

    merged = merged.reset_index().rename(columns={"index": "time"})

    for col in ["heart_rate", "steps", "calories", "carbs", "insulin"]:
        if col not in merged.columns:
            merged[col] = np.nan

    return merged


# ─────────────────────────────────────────────
# UCI Diabetes (Pima / Klingensmith)
# ─────────────────────────────────────────────
UCI_COL_MAP = {
    "Date": "date",
    "Time": "time_str",
    "Code": "code",
    "Value": "value",
}

# UCI event codes that carry glucose readings
UCI_GLUCOSE_CODES = {33, 34, 35, 48, 57, 58, 59, 60, 61, 62, 63, 64}
UCI_REGULAR_INSULIN = {48, 57}
UCI_NPH_INSULIN = {33, 34, 35}
UCI_MEAL_CODES = {58, 59, 60, 61, 62, 63, 64}


def load_uci(data_dir: str) -> pd.DataFrame:
    """
    Load UCI Diabetes dataset.
    Format: fixed-width or tab-separated files, one per patient.
    Columns: Date, Time, Code, Value
    """
    data_path = Path(data_dir)
    files = (list(data_path.glob("*.data")) + list(data_path.glob("*.csv")) + list(data_path.glob("data-*")) +
             list(data_path.rglob("data-*")) + list(data_path.rglob("*.data")))
    files = list(set(files))  # deduplicate

    if not files:
        raise FileNotFoundError(f"No UCI diabetes data files found in {data_dir}")

    logger.info("UCI: found %d files", len(files))
    parts = []

    for fpath in sorted(files):
        patient_id = f"uci_{fpath.stem}"
        try:
            df = _load_uci_file(str(fpath))
            if df is not None and not df.empty:
                df = _assign_metadata(df, patient_id, "uci")
                parts.append(df)
        except Exception as exc:
            logger.warning("Skipping %s: %s", fpath, exc)

    if not parts:
        raise FileNotFoundError(f"Could not parse any UCI files in {data_dir}")

    result = pd.concat(parts, ignore_index=True)
    result = _clean_glucose(result)
    logger.info("UCI: loaded %d rows from %d patients", len(result), result["patient_id"].nunique())
    return result[UNIFIED_COLUMNS]


def _load_uci_file(fpath: str) -> pd.DataFrame:
    """Parse a single UCI diabetes log file."""
    try:
        df = pd.read_csv(fpath, sep="\t", header=None, names=["date", "time_str", "code", "value"],
                         na_values=["?", "NA", ""])
    except Exception:
        df = pd.read_csv(fpath, sep=",", header=None, names=["date", "time_str", "code", "value"],
                         na_values=["?", "NA", ""])

    df["code"] = pd.to_numeric(df["code"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])

    # Parse timestamp — UCI uses format "MM-DD-YYYY H:MM" (no leading zero on hour)
    combined = df["date"].astype(str) + " " + df["time_str"].astype(str)
    df["time"] = pd.to_datetime(combined, errors="coerce", format="%m-%d-%Y %H:%M")
    still_null = df["time"].isna()
    if still_null.any():
        df.loc[still_null, "time"] = pd.to_datetime(combined[still_null], errors="coerce")
    df = df.dropna(subset=["time"])

    # Glucose rows: codes 48-64 are glucose measurements in UCI
    glucose_mask = df["code"].between(48, 64)
    glucose_df = df[glucose_mask][["time", "value"]].rename(columns={"value": "glucose"})

    # Insulin rows
    insulin_mask = df["code"].between(33, 47)
    insulin_df = df[insulin_mask][["time", "value"]].rename(columns={"value": "insulin_dose"})

    if glucose_df.empty:
        return None

    # Merge insulin doses onto glucose timestamps (nearest within 30min)
    if not insulin_df.empty:
        merged = pd.merge_asof(
            glucose_df.sort_values("time"),
            insulin_df.sort_values("time"),
            on="time", tolerance=pd.Timedelta("30min"), direction="nearest"
        )
    else:
        merged = glucose_df.copy()
        merged["insulin_dose"] = np.nan

    merged = merged.rename(columns={"insulin_dose": "insulin"})
    for col in ["heart_rate", "steps", "calories", "carbs"]:
        merged[col] = np.nan

    return merged


# ─────────────────────────────────────────────
# Aleppo 2017 (JAEB Center / DCCT/EDIC)
# ─────────────────────────────────────────────

def load_aleppo2017(data_dir: str) -> pd.DataFrame:
    """
    Load the Aleppo 2017 T1D CGM dataset.
    Main file: 'Data Tables/HDeviceCGM.txt'
    Columns of interest:
        PtID                          — patient id
        DeviceDtTmDaysFromEnroll      — days from enrollment (relative date)
        DeviceTm                      — time of day (HH:MM:SS)
        RecordType                    — filter == 'CGM'
        GlucoseValue                  — mg/dL
    """
    cgm_path = os.path.join(data_dir, "Data Tables", "HDeviceCGM.txt")
    if not os.path.isfile(cgm_path):
        raise FileNotFoundError(f"HDeviceCGM.txt not found in {data_dir}/Data Tables/")

    logger.info("Aleppo 2017: loading %s (large file, using chunked read)", cgm_path)
    chunks = []
    for chunk in pd.read_csv(cgm_path, sep="|", low_memory=False, chunksize=500_000):
        chunk = chunk[chunk["RecordType"] == "CGM"].copy()
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)

    # Keep only CGM rows
    df = df[df["RecordType"] == "CGM"].copy()

    df["GlucoseValue"] = pd.to_numeric(df["GlucoseValue"], errors="coerce")
    df["DeviceDtTmDaysFromEnroll"] = pd.to_numeric(df["DeviceDtTmDaysFromEnroll"], errors="coerce")

    # Reconstruct absolute timestamp from a fixed reference epoch
    # We use 2000-01-01 as anchor so times are relative but internally consistent per patient
    base = pd.Timestamp("2000-01-01")
    df["time"] = base + pd.to_timedelta(df["DeviceDtTmDaysFromEnroll"], unit="D")
    df["time"] = pd.to_datetime(
        df["time"].dt.strftime("%Y-%m-%d") + " " + df["DeviceTm"].astype(str),
        errors="coerce",
    )

    df = df.rename(columns={"GlucoseValue": "glucose", "PtID": "_pt"})
    df["patient_id"] = "aleppo_" + df["_pt"].astype(str).str.zfill(4)

    for col in ["heart_rate", "steps", "calories", "carbs", "insulin"]:
        df[col] = np.nan

    df["dataset"] = "aleppo2017"
    df = df.dropna(subset=["time", "glucose"])
    df = _clean_glucose(df)
    df = df.sort_values(["patient_id", "time"]).reset_index(drop=True)

    logger.info(
        "Aleppo 2017: loaded %d rows from %d patients",
        len(df), df["patient_id"].nunique(),
    )
    return df[UNIFIED_COLUMNS]


# ─────────────────────────────────────────────
# Hall 2018 (PLOS Biology)
# ─────────────────────────────────────────────

def load_hall2018(data_dir: str) -> pd.DataFrame:
    """
    Load the Hall 2018 CGM dataset.
    Main file: hall2018_cgm.csv
    Columns: DisplayTime, GlucoseValue, subjectId
    """
    csv_path = os.path.join(data_dir, "hall2018_cgm.csv")
    if not os.path.isfile(csv_path):
        # Try zip
        zip_path = os.path.join(data_dir, "hall2018_cgm.zip")
        if os.path.isfile(zip_path):
            import zipfile
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(data_dir)
        else:
            raise FileNotFoundError(f"hall2018_cgm.csv not found in {data_dir}")

    logger.info("Hall 2018: loading %s", csv_path)
    df = pd.read_csv(csv_path, sep="\t", low_memory=False)

    df = df.rename(columns={"DisplayTime": "time", "GlucoseValue": "glucose", "subjectId": "_sub"})
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["glucose"] = pd.to_numeric(df["glucose"], errors="coerce")
    df["patient_id"] = "hall_" + df["_sub"].astype(str)

    for col in ["heart_rate", "steps", "calories", "carbs", "insulin"]:
        df[col] = np.nan

    df["dataset"] = "hall2018"
    df = df.dropna(subset=["time", "glucose"])
    df = _clean_glucose(df)
    df = df.sort_values(["patient_id", "time"]).reset_index(drop=True)

    logger.info(
        "Hall 2018: loaded %d rows from %d patients",
        len(df), df["patient_id"].nunique(),
    )
    return df[UNIFIED_COLUMNS]


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _read_csv_auto(fpath: str) -> pd.DataFrame:
    """Read CSV with auto-detected separator."""
    for sep in [",", ";", "\t", "|"]:
        try:
            df = pd.read_csv(fpath, sep=sep, low_memory=False, na_values=["?", "NA", "N/A", ""])
            if df.shape[1] >= 2:
                return df
        except Exception:
            continue
    raise ValueError(f"Could not parse {fpath} with any common separator")


def _find_col(df: pd.DataFrame, candidates: list) -> str:
    """Find first matching column name (case-insensitive, whitespace-stripped, partial match)."""
    stripped_map = {c.strip().lower(): c for c in df.columns}
    for candidate in candidates:
        key = candidate.strip().lower()
        # Exact match first
        if key in stripped_map:
            return stripped_map[key]
        # Partial match (candidate is substring of column name)
        for col_lower, col_orig in stripped_map.items():
            if key in col_lower:
                return col_orig
    raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")


def _extract_patient_id(fpath: str, prefix: str) -> str:
    name = Path(fpath).stem
    match = re.search(r"(\d+)", name)
    num = match.group(1) if match else name
    return f"{prefix}_{num.zfill(3)}"


def _assign_metadata(df: pd.DataFrame, patient_id: str, dataset_name: str) -> pd.DataFrame:
    """Ensure all unified columns are present and assign metadata."""
    df = df.copy()

    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
    else:
        raise ValueError("No 'time' column found")

    if "glucose" not in df.columns:
        raise ValueError("No 'glucose' column found")

    df["glucose"] = pd.to_numeric(df["glucose"], errors="coerce")
    df["patient_id"] = patient_id
    df["dataset"] = dataset_name

    for col in ["heart_rate", "steps", "calories", "carbs", "insulin"]:
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["time", "glucose"])
    df = df.sort_values("time").reset_index(drop=True)
    return df


def load_all(
    cgmacros_dir: str = None,
    bigideas_dir: str = None,
    uci_dir: str = None,
    aleppo_dir: str = None,
    hall_dir: str = None,
) -> pd.DataFrame:
    """
    Load all available datasets and return a combined DataFrame.
    Skips any dataset whose directory is None or doesn't exist.
    """
    frames = []

    loaders = [
        (cgmacros_dir, load_cgmacros, "CGMacros"),
        (bigideas_dir, load_bigideas, "BIG IDEAs"),
        (uci_dir, load_uci, "UCI"),
        (aleppo_dir, load_aleppo2017, "Aleppo 2017"),
        (hall_dir, load_hall2018, "Hall 2018"),
    ]

    for data_dir, loader_fn, name in loaders:
        if data_dir is None or not os.path.isdir(data_dir):
            logger.info("%s: directory not available, skipping", name)
            continue
        try:
            df = loader_fn(data_dir)
            frames.append(df)
            logger.info("%s: %d rows, %d patients", name, len(df), df["patient_id"].nunique())
        except Exception as exc:
            logger.error("%s: failed to load — %s", name, exc)

    if not frames:
        raise RuntimeError("No datasets loaded. Check data directories.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["patient_id", "time"]).reset_index(drop=True)
    logger.info("Total: %d rows from %d patients across %d datasets",
                len(combined), combined["patient_id"].nunique(), combined["dataset"].nunique())
    return combined
