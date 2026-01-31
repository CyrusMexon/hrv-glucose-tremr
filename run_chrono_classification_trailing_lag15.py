import argparse
from pathlib import Path

from combine_hrv_results import HRVGlucoseCombiner
from glucose_classification_foldwise import run_within_subject_chrono_classification
from run_experiment_trailing_lag15 import clean_combined_dataset


def _log(msg):
    print(msg, flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run trailing lag15 within-subject chrono classification."
    )
    parser.add_argument(
        "--artifact_threshold",
        type=float,
        default=40,
        help="Artifact percentage threshold for filtering.",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7,
        help="Chronological train ratio per subject.",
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
        help="mRMR scoring mode.",
    )
    parser.add_argument(
        "--force_rebuild",
        action="store_true",
        help="Rebuild combined and cleaned CSVs.",
    )
    args = parser.parse_args()

    trailing_raw = Path("combined_hrv_glucose_trailing_lag15_raw.csv")
    trailing_clean = Path("combined_hrv_glucose_trailing_lag15_clean.csv")
    results_dir = Path("results") / "trailing_lag15_chrono"

    if args.force_rebuild:
        alignment_summary = (
            Path("aligned_ecg_windows_trailing_lag15")
            / "alignment_summary_all_subjects.csv"
        )
        alignment_path = str(alignment_summary) if alignment_summary.exists() else None

        combiner = HRVGlucoseCombiner(hrv_results_dir="HRV_Metrics_trailing_lag15")
        combined_df = combiner.combine_all_results(
            output_file=str(trailing_raw),
            alignment_summary_path=alignment_path,
        )
        if combined_df is None:
            raise RuntimeError("Combine step failed for trailing lag15.")

        clean_combined_dataset(
            input_csv=str(trailing_raw),
            output_csv=str(trailing_clean),
            artifact_threshold=args.artifact_threshold,
        )
    else:
        if not trailing_clean.exists():
            raise SystemExit(
                "Cleaned dataset not found. Run with --force_rebuild first."
            )
        _log(f"Using existing cleaned dataset: {trailing_clean}")

    run_within_subject_chrono_classification(
        data_file=str(trailing_clean),
        results_dir=str(results_dir),
        train_ratio=args.train_ratio,
        random_state=args.random_state,
        top_pct=args.top_pct,
        mrmr_mode=args.mrmr_mode,
        verbose=True,
    )

    _log(f"Done. Results saved under: {results_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
