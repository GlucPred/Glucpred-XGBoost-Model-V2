"""
scripts/prepare_data.py — Full data preparation pipeline.

Loads all raw datasets, preprocesses them, engineers features,
and saves the result to data/processed/combined.parquet.

Run this BEFORE training:
    python scripts/prepare_data.py
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.data_loader import load_all
from src.preprocessor import preprocess
from src.features import create_features, create_targets

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Prepare GlucPred v2 training data")
    parser.add_argument("--cgmacros-dir", default="data/raw/cgmacros")
    parser.add_argument("--bigideas-dir", default="data/raw/bigideas")
    parser.add_argument("--uci-dir", default="data/raw/uci/Diabetes-Data")
    parser.add_argument("--aleppo-dir", default="data/raw/aleppo2017")
    parser.add_argument("--hall-dir", default="data/raw/hall2018")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--horizon", type=int, default=10, help="Prediction horizon in minutes")
    parser.add_argument("--skip-features", action="store_true", help="Skip feature engineering (save raw preprocessed)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── 1. Load all datasets ──────────────────────────────
    logger.info("Step 1/4: Loading raw datasets...")
    cgmacros_dir = args.cgmacros_dir if os.path.isdir(args.cgmacros_dir) else None
    bigideas_dir = args.bigideas_dir if os.path.isdir(args.bigideas_dir) else None
    uci_dir = args.uci_dir if os.path.isdir(args.uci_dir) else None
    aleppo_dir = args.aleppo_dir if os.path.isdir(args.aleppo_dir) else None
    hall_dir = args.hall_dir if os.path.isdir(args.hall_dir) else None

    df = load_all(
        cgmacros_dir=cgmacros_dir,
        bigideas_dir=bigideas_dir,
        uci_dir=uci_dir,
        aleppo_dir=aleppo_dir,
        hall_dir=hall_dir,
    )
    logger.info("Loaded: %d rows, %d patients, %d datasets", len(df), df["patient_id"].nunique(), df["dataset"].nunique())

    # ── 2. Preprocess ─────────────────────────────────────
    logger.info("Step 2/4: Preprocessing (resample to 1-min intervals)...")
    df = preprocess(df)
    logger.info("Preprocessed: %d rows, %d patients", len(df), df["patient_id"].nunique())

    # Save preprocessed (before features) for EDA notebooks
    preprocessed_path = os.path.join(args.output_dir, "preprocessed.parquet")
    df.to_parquet(preprocessed_path, index=False)
    logger.info("Preprocessed data saved to %s", preprocessed_path)

    if args.skip_features:
        logger.info("Skipping feature engineering (--skip-features)")
        return

    # ── 3. Feature engineering ────────────────────────────
    logger.info("Step 3/4: Engineering features...")
    df = create_features(df)
    logger.info("Features created: %d columns", len(df.columns))

    # ── 4. Create targets ─────────────────────────────────
    logger.info("Step 4/4: Creating targets (horizon=%d min)...", args.horizon)
    df = create_targets(df, horizon_minutes=args.horizon)

    # Show class distribution
    predictive = df[df["is_predictive"] == 1]
    dist = predictive["target"].value_counts().sort_index()
    logger.info("Class distribution (predictive rows only):")
    for cls, count in dist.items():
        names = {0: "Normal", 1: "Hypoglycemia", 2: "Hyperglycemia"}
        logger.info("  %s: %d (%.1f%%)", names.get(cls, cls), count, count / len(predictive) * 100)

    # ── Save ─────────────────────────────────────────────
    output_path = os.path.join(args.output_dir, "combined.parquet")
    df.to_parquet(output_path, index=False)
    logger.info("Combined dataset saved to %s", output_path)
    logger.info("Size on disk: %.1f MB", os.path.getsize(output_path) / 1e6)
    logger.info("Ready for training. Run: python -m src.trainer --processed-dir %s", args.output_dir)


if __name__ == "__main__":
    main()
