import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from combine_hrv_results import HRVGlucoseCombiner
from glucose_classification_foldwise import (
    HYPO_THRESHOLD,
    HYPER_THRESHOLD,
    classify_glucose_three_class,
    run_experiment,
)


WINDOW_METADATA_COLS = [
    "window_mode",
    "lag_minutes",
    "window_minutes",
    "window_start",
    "window_end",
    "horizon_minutes",
    "label_timestamp",
]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="ignore")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="ignore")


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
    log_cols = [
        col
        for col in log_cols
        if pd.api.types.is_numeric_dtype(df[col])
    ]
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

    metadata_cols = ["subject_id", "timestamp", "date", "time"]
    metadata_cols += [col for col in WINDOW_METADATA_COLS if col in df.columns]
    quality_metrics = ["artifacts_detected", "artifacts_corrected", "artifact_percentage"]
    target_cols = ["glucose_mgdl"]
    exclude_cols = set(metadata_cols + quality_metrics + target_cols)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]

    if feature_cols:
        for col in feature_cols:
            series = df[col]
            if series.notna().any():
                lower = series.quantile(0.01)
                upper = series.quantile(0.99)
                df[col] = series.clip(lower, upper)
    else:
        _log("No numeric feature columns found for winsorization.")

    df.to_csv(output_csv, index=False)

    class_counts = df["glucose_mgdl"].apply(classify_glucose_three_class).value_counts()
    class_dist = {
        "0": int(class_counts.get(0, 0)),
        "1": int(class_counts.get(1, 0)),
        "2": int(class_counts.get(2, 0)),
    }

    _log(
        f"Cleaned dataset saved: {output_csv} "
        f"(rows {start_rows} -> {len(df)})"
    )

    return df, class_dist


def run_pipeline(
    name,
    hrv_dir,
    combined_raw_path,
    combined_clean_path,
    alignment_summary,
    artifact_threshold,
    n_splits,
    loso,
    random_state,
    results_output,
):
    _log("=" * 70)
    _log(f"{name} PIPELINE")
    _log("=" * 70)

    combiner = HRVGlucoseCombiner(hrv_results_dir=hrv_dir)
    combined_df = combiner.combine_all_results(
        output_file=combined_raw_path,
        alignment_summary_path=alignment_summary,
    )
    if combined_df is None:
        raise RuntimeError(f"Combine step failed for {name}.")

    cleaned_df, class_dist = clean_combined_dataset(
        combined_raw_path, combined_clean_path, artifact_threshold
    )

    summary, results_df, _all_results_df = run_experiment(
        data_file=combined_clean_path,
        results_output=results_output,
        n_splits=n_splits,
        loso=loso,
        random_state=random_state,
        verbose=True,
    )

    return {
        "name": name,
        "rows_after_cleaning": int(len(cleaned_df)),
        "class_distribution": class_dist,
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run trailing_lag15 vs centered HRV classification experiments."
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
    args = parser.parse_args()

    trailing_raw = "combined_hrv_glucose_trailing_lag15_raw.csv"
    trailing_clean = "combined_hrv_glucose_trailing_lag15_clean.csv"
    trailing_results = "results_trailing_lag15.json"

    centered_raw = "combined_hrv_glucose_centered_raw.csv"
    centered_clean = "combined_hrv_glucose_centered_clean.csv"
    centered_results = "results_centered.json"

    trailing_alignment = (
        Path("aligned_ecg_windows_trailing_lag15")
        / "alignment_summary_all_subjects.csv"
    )
    trailing_alignment_path = (
        str(trailing_alignment) if trailing_alignment.exists() else None
    )

    trailing_info = run_pipeline(
        name="TRAILING_LAG15",
        hrv_dir="HRV_Metrics_trailing_lag15",
        combined_raw_path=trailing_raw,
        combined_clean_path=trailing_clean,
        alignment_summary=trailing_alignment_path,
        artifact_threshold=args.artifact_threshold,
        n_splits=args.n_splits,
        loso=args.loso,
        random_state=args.random_state,
        results_output=trailing_results,
    )

    centered_info = run_pipeline(
        name="CENTERED",
        hrv_dir="HRV_Metrics",
        combined_raw_path=centered_raw,
        combined_clean_path=centered_clean,
        alignment_summary=None,
        artifact_threshold=args.artifact_threshold,
        n_splits=args.n_splits,
        loso=args.loso,
        random_state=args.random_state,
        results_output=centered_results,
    )

    comparison_rows = []
    for info in [centered_info, trailing_info]:
        summary = info["summary"]
        comparison_rows.append(
            {
                "dataset": info["name"].lower(),
                "rows_after_cleaning": info["rows_after_cleaning"],
                "class_0": info["class_distribution"]["0"],
                "class_1": info["class_distribution"]["1"],
                "class_2": info["class_distribution"]["2"],
                "accuracy_mean": summary["metrics"]["accuracy_mean"],
                "accuracy_std": summary["metrics"]["accuracy_std"],
                "macro_f1_mean": summary["metrics"]["f1_macro_mean"],
                "macro_f1_std": summary["metrics"]["f1_macro_std"],
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv("compare_centered_vs_trailing_lag15.csv", index=False)

    _log("=" * 70)
    _log("CENTERED VS TRAILING_LAG15 COMPARISON")
    _log("=" * 70)
    _log(comparison_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    _log("=" * 70)
    _log(
        f"Thresholds: hypo<{HYPO_THRESHOLD} mg/dL, hyper>{HYPER_THRESHOLD} mg/dL"
    )
    _log("Saved comparison to compare_centered_vs_trailing_lag15.csv")


if __name__ == "__main__":
    raise SystemExit(main())
