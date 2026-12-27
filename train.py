"""Command-line entry point: prepare the data and train/evaluate all models.

Examples
--------
    python train.py                                  # use data/processed/hourly.csv (build it if missing)
    python train.py --raw path/to/household_power_consumption.txt
    python train.py --freq hourly --force            # retrain only the hourly models
"""
from __future__ import annotations

import argparse
import sys
import time

from src.config import HOURLY_CSV, MODELS_DIR, RAW_DIR, RAW_FILE_NAME
from src.data import load_hourly_csv, load_raw_uci, quality_report, save_hourly, to_hourly
from src.forecasting import metrics_wide
from src.pipeline import get_bundle


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", help="Path to the raw UCI household_power_consumption.txt "
                                  f"(default: data/raw/{RAW_FILE_NAME} if present)")
    ap.add_argument("--freq", choices=["hourly", "daily", "both"], default="both")
    ap.add_argument("--force", action="store_true", help="Retrain even if a valid cached model exists")
    args = ap.parse_args()

    raw_path = args.raw or (RAW_DIR / RAW_FILE_NAME)
    if args.raw or not HOURLY_CSV.exists():
        try:
            print(f"Reading raw data: {raw_path}")
            t = time.time()
            hourly = to_hourly(load_raw_uci(raw_path))
            save_hourly(hourly, HOURLY_CSV)
            print(f"  -> saved {HOURLY_CSV} ({len(hourly):,} hourly rows, {time.time() - t:.0f}s)")
        except FileNotFoundError:
            print(f"ERROR: raw file not found at {raw_path}.\n"
                  f"Download the dataset (see README) and put it in data/raw/, or pass --raw PATH.")
            return 1
    else:
        hourly = load_hourly_csv(HOURLY_CSV)
        print(f"Using existing {HOURLY_CSV}")

    q = quality_report(hourly)
    print(f"Data: {q['start']:%Y-%m-%d} -> {q['end']:%Y-%m-%d}, {q['periods']:,} hours, "
          f"{q['missing_pct']:.2f}% missing, {q['imputed']:,} interpolated, longest gap {q['longest_gap']} h")

    freqs = ["hourly", "daily"] if args.freq == "both" else [args.freq]
    for f in freqs:
        t = time.time()
        bundle = get_bundle(hourly, f, MODELS_DIR, force=args.force,
                            progress=lambda p, m: print(f"  [{p * 100:3.0f}%] {m}"))
        print(f"\n=== {f.upper()} - test-set metrics (best model: {bundle['best_model']}) "
              f"[{time.time() - t:.0f}s] ===")
        print(metrics_wide(bundle["metrics"], "test").round(3).to_string())
        print()
    print("Done. Start the dashboard with:  streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
