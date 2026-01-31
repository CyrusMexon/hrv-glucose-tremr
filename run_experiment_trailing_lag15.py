import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from combine_hrv_results import HRVGlucoseCombiner
from glucose_classification_foldwise import run_foldwise_benchmark


WINDOW_METADATA_COLS = [
    "window_mode",
    "lag_minutes",
    "window_minutes",
    "window_start",
    "window_end",
    "horizon_minutes",
    "label_timestamp",
]


def _log(msg):
    print(msg, flush=True)


def _get_log_transform_columns(df):
    target_cols = []
    for col in df.columns:
        col_lower = col.lower()
        if (
            "power" in col_lower
            or col_lower.startswith("welch")
            or col_lower == "poincare_ellipse_area"
        ):
            target_cols.append(col)
    return target_cols


def clean_combined_dataset(input_csv, output_csv, artifact_threshold):
    df = pd.read_csv(input_csv)
    start_rows = len(df)

    all_nan_cols = df.columns[df.isna().all()].tolist()
    if all_nan_cols:
        _log(f"Dropping {len(all_nan_cols)} columns with 100% NaN values.")
        df = df.drop(columns=all_nan_cols)

    if "artifact_percentage" in df.columns:
        before = len(df)
        mask_keep = df["artifact_percentage"].isna() | (
            df["artifact_percentage"] <= artifact_threshold
        )
        df = df[mask_keep].copy()
        dropped = before - len(df)
        _log(
            f"Filtered artifact_percentage > {artifact_threshold}: dropped {dropped} rows."
        )
    else:
        _log("artifact_percentage not found; skipping artifact filter.")

    log_cols = _get_log_transform_columns(df)
    log_cols = [col for col in log_cols if pd.api.types.is_numeric_dtype(df[col])]
    if log_cols:
        neg_row_mask = pd.Series(False, index=df.index)
        negative_counts = {}
        for col in log_cols:
            neg_mask = df[col] < 0
            neg_count = int(neg_mask.sum())
            if neg_count > 0:
                negative_counts[col] = neg_count
            df.loc[neg_mask, col] = np.nan
            neg_row_mask |= neg_mask

        if negative_counts:
            _log("Negative values detected in log1p columns:")
            for col, count in negative_counts.items():
                _log(f"  - {col}: {count}")
        dropped_neg_rows = int(neg_row_mask.sum())
        if dropped_neg_rows > 0:
            df = df.loc[~neg_row_mask].copy()
            _log(f"Dropped {dropped_neg_rows} rows with negative log1p values.")

        df[log_cols] = np.log1p(df[log_cols])
    else:
        _log("No log1p columns found for power/area metrics.")

    # Leakage fix: keep global cleaning non-learning only.
    df.to_csv(output_csv, index=False)

    _log(
        f"Cleaned dataset saved: {output_csv} "
        f"(rows {start_rows} -> {len(df)})"
    )

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Run trailing lag15 HRV classification experiment."
    )
    parser.add_argument(
        "--artifact_threshold",
        type=float,
        default=40,
        help="Artifact percentage threshold for filtering.",
    )
    parser.add_argument(
        "--n_splits",
        type=int,
        default=5,
        help="Number of GroupKFold splits (ignored if --loso).",
    )
    parser.add_argument(
        "--loso",
        action="store_true",
        help="Use leave-one-subject-out CV.",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random state for reproducibility.",
    )
    parser.add_argument(
        "--top_pct",
        type=float,
        default=0.4,
        help="Top percent of features to keep for B1 (ANOVA F-stat).",
    )
    parser.add_argument(
        "--mrmr_mode",
        type=str,
        choices=["difference", "quotient"],
        default="difference",
        help="mRMR scoring mode for B2.",
    )
    parser.add_argument(
        "--force_rebuild",
        action="store_true",
        help="Rebuild combined and cleaned CSVs even if they exist.",
    )
    args = parser.parse_args()

    trailing_raw = Path("combined_hrv_glucose_trailing_lag15_raw.csv")
    trailing_clean = Path("combined_hrv_glucose_trailing_lag15_clean.csv")
    results_dir = Path("results") / "trailing_lag15"

    alignment_summary = (
        Path("aligned_ecg_windows_trailing_lag15")
        / "alignment_summary_all_subjects.csv"
    )
    alignment_path = str(alignment_summary) if alignment_summary.exists() else None

    if args.force_rebuild or not trailing_raw.exists():
        combiner = HRVGlucoseCombiner(hrv_results_dir="HRV_Metrics_trailing_lag15")
        combined_df = combiner.combine_all_results(
            output_file=str(trailing_raw),
            alignment_summary_path=alignment_path,
        )
        if combined_df is None:
            raise RuntimeError("Combine step failed for trailing lag15.")
    else:
        _log(f"Using existing combined dataset: {trailing_raw}")

    if args.force_rebuild or not trailing_clean.exists():
        if not trailing_raw.exists():
            raise RuntimeError("Combined dataset not found for cleaning.")
        clean_combined_dataset(
            input_csv=str(trailing_raw),
            output_csv=str(trailing_clean),
            artifact_threshold=args.artifact_threshold,
        )
    else:
        _log(f"Using existing cleaned dataset: {trailing_clean}")

    run_foldwise_benchmark(
        data_file=str(trailing_clean),
        results_dir=str(results_dir),
        n_splits=args.n_splits,
        loso=args.loso,
        random_state=args.random_state,
        top_pct=args.top_pct,
        mrmr_mode=args.mrmr_mode,
        verbose=True,
    )

    _log(f"Done. Results saved under: {results_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
