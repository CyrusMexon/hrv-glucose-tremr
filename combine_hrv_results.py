import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import re
import warnings

warnings.filterwarnings("ignore")


class HRVGlucoseCombiner:
    """
    Combine HRV analysis results with glucose data, insulin and food data as features for model training
    """

    def __init__(self, hrv_results_dir):
        """
        Initialize combiner

        Args:
            hrv_results_dir: Directory containing subject folders with HRV CSV files
                            (e.g., 'HRV-Metrics' containing 001/, 002/, etc.)
        """
        self.hrv_results_dir = Path(hrv_results_dir)

    def extract_info_from_filename(self, filename):
        """
        Extract subject, glucose value, and timestamp from HRV filename

        Expected formats:
          - HRV_001_20141001_191400_glucose_185_20251103_001329_metrics.csv
          - 002_20141001_192201_glucose_79.2mgdL_metrics.csv
        Pattern: HRV_{subject}_{YYYYMMDD}_{HHMMSS}_glucose_{value}[_processing_timestamp]_metrics.csv
        """
        # Pattern: HRV_{subject}_{date}_{time}_glucose_{value}_{timestamp}_metrics.csv
        pattern = (
            r"(?:HRV_)?(\d+)_(\d{8})_(\d{6})_glucose_([\d.]+)(?:mgdL)?"
            r"(?:_\d+_\d+)?_metrics\.csv"
        )
        match = re.search(pattern, filename, flags=re.IGNORECASE)

        if match:
            subject_id = match.group(1)
            date_str = match.group(2)
            time_str = match.group(3)
            glucose_mgdl = float(match.group(4))

            # Parse timestamp
            timestamp = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} {time_str[:2]}:{time_str[2:4]}:{time_str[4:6]}"

            return {
                "subject_id": subject_id,
                "timestamp": timestamp,
                "glucose_mgdl": glucose_mgdl,
                "date": date_str,
                "time": time_str,
            }
        else:
            warnings.warn(f"Could not parse filename: {filename}")
            return None

    def load_hrv_file(self, hrv_file_path):
        """
        Load HRV metrics from a single CSV file

        Returns:
            Dictionary of HRV metrics
        """
        try:
            df = pd.read_csv(hrv_file_path)

            if len(df) == 0:
                warnings.warn(f"Empty HRV file: {hrv_file_path}")
                return None

            # Get the first row (your software outputs one row per file)
            metrics = df.iloc[0].to_dict()

            # Remove metadata columns we don't need for modeling
            exclude_cols = ["export_timestamp", "source_file"]
            metrics = {k: v for k, v in metrics.items() if k not in exclude_cols}

            return metrics

        except Exception as e:
            warnings.warn(f"Error loading {hrv_file_path}: {e}")
            return None

    def find_all_hrv_files(self):
        """
        Find all HRV result files organized by subject

        Returns:
            Dictionary: {subject_id: [(filename, filepath), ...]}
        """
        subject_files = {}

        # Iterate through subject directories
        for subject_dir in self.hrv_results_dir.iterdir():
            if subject_dir.is_dir() and subject_dir.name.isdigit():
                subject_id = subject_dir.name

                # Find all HRV metrics files in this subject's folder
                hrv_files = []
                for file in subject_dir.glob("*_metrics.csv"):
                    hrv_files.append((file.name, file))

                if hrv_files:
                    subject_files[subject_id] = hrv_files
                    print(f"   Subject {subject_id}: {len(hrv_files)} HRV files")

        return subject_files

    def combine_all_results(
        self,
        output_file="combined_hrv_glucose_dataset.csv",
        alignment_summary_path=None,
    ):
        """
        Combine all HRV results with glucose data

        Returns:
            DataFrame with all combined data
        """
        print("=" * 70)
        print("🔄 COMBINING HRV RESULTS WITH GLUCOSE DATA")
        print("=" * 70)

        # Find all HRV files organized by subject
        subject_files = self.find_all_hrv_files()

        if len(subject_files) == 0:
            print(f"❌ No HRV result files found in {self.hrv_results_dir}")
            print("\nExpected structure:")
            print("  HRV-Metrics/")
            print("  ├── 001/")
            print("  │   ├── HRV_001_..._metrics.csv")
            print("  │   └── ...")
            print("  ├── 002/")
            print("  └── ...")
            return None

        print(f"\n✓ Found HRV files for {len(subject_files)} subjects:")
        for subject_id in sorted(subject_files.keys()):
            print(f"   Subject {subject_id}: {len(subject_files[subject_id])} files")

        combined_data = []
        skipped = 0

        # Process each subject
        for subject_id, files in subject_files.items():
            print(f"\n   Processing Subject {subject_id}...")

            for filename, filepath in files:
                # Extract glucose info from filename
                info = self.extract_info_from_filename(filename)

                if info is None:
                    skipped += 1
                    continue

                # Load HRV metrics
                hrv_metrics = self.load_hrv_file(filepath)

                if hrv_metrics is None:
                    skipped += 1
                    continue

                # Combine glucose info with HRV metrics
                combined_row = {**info, **hrv_metrics}
                combined_data.append(combined_row)

        print(f"\n✅ Successfully combined: {len(combined_data)} samples")
        if skipped > 0:
            print(f"⚠️  Skipped: {skipped} files (parsing errors)")

        if len(combined_data) == 0:
            print("❌ No valid data to combine!")
            return None

        # Create DataFrame
        df = pd.DataFrame(combined_data)

        # Sort by subject and timestamp
        df = df.sort_values(["subject_id", "timestamp"]).reset_index(drop=True)

        # Remove duplicate rows (in case of duplicate files like in 005)
        initial_len = len(df)
        df = df.drop_duplicates(subset=["subject_id", "timestamp"], keep="first")
        if len(df) < initial_len:
            print(f"\n⚠️  Removed {initial_len - len(df)} duplicate entries")

        # Optionally merge alignment metadata (window_start/end, window_mode, lag)
        if alignment_summary_path:
            df = self.merge_alignment_metadata(df, alignment_summary_path)

        # Save combined dataset
        output_path = Path(output_file)
        df.to_csv(output_path, index=False)

        # Print summary
        print(f"\n{'='*70}")
        print("📊 DATASET SUMMARY")
        print(f"{'='*70}")
        print(f"Total samples: {len(df)}")
        print(f"Subjects: {df['subject_id'].nunique()}")
        print(f"\nSamples per subject:")
        for subject in sorted(df["subject_id"].unique()):
            count = len(df[df["subject_id"] == subject])
            subj_data = df[df["subject_id"] == subject]
            print(f"   {subject}: {count} samples")
            print(
                f"      Glucose range: {subj_data['glucose_mgdl'].min():.1f} - {subj_data['glucose_mgdl'].max():.1f} mg/dL"
            )

        print(f"\n📈 Overall Statistics:")
        print(
            f"   Glucose range: {df['glucose_mgdl'].min():.1f} - {df['glucose_mgdl'].max():.1f} mg/dL"
        )
        print(
            f"   Mean: {df['glucose_mgdl'].mean():.1f} ± {df['glucose_mgdl'].std():.1f} mg/dL"
        )
        print(f"   Median: {df['glucose_mgdl'].median():.1f} mg/dL")

        # Glucose distribution
        hypo = len(df[df["glucose_mgdl"] < 70])
        normal = len(df[(df["glucose_mgdl"] >= 70) & (df["glucose_mgdl"] <= 180)])
        hyper = len(df[df["glucose_mgdl"] > 180])

        print(f"\nGlucose categories:")
        print(f"   Hypoglycemic (<70 mg/dL): {hypo} ({hypo/len(df)*100:.1f}%)")
        print(f"   Normal (70-180 mg/dL): {normal} ({normal/len(df)*100:.1f}%)")
        print(f"   Hyperglycemic (>180 mg/dL): {hyper} ({hyper/len(df)*100:.1f}%)")

        # Check for missing values in HRV features
        hrv_columns = [
            col
            for col in df.columns
            if col not in ["subject_id", "timestamp", "glucose_mgdl", "date", "time"]
        ]

        missing_counts = df[hrv_columns].isnull().sum()
        total_missing = missing_counts.sum()

        if total_missing > 0:
            print(f"\n⚠️  Missing HRV values detected:")
            print(f"   Total: {total_missing} missing values")
            problematic_features = missing_counts[missing_counts > 0]
            print(f"   Features with missing data ({len(problematic_features)}):")
            for feature, count in problematic_features.head(10).items():
                print(f"      {feature}: {count} missing ({count/len(df)*100:.1f}%)")
            if len(problematic_features) > 10:
                print(f"      ... and {len(problematic_features) - 10} more")
        else:
            print(f"\n✅ No missing values detected!")

        print(f"\n📄 Dataset saved to: {output_path}")
        print(f"{'='*70}")

        return df

    def merge_alignment_metadata(self, df, alignment_summary_path):
        """
        Merge alignment metadata (window_start/end, window_mode, lag) onto combined dataset.
        """
        summary_path = Path(alignment_summary_path)
        if not summary_path.exists():
            print(f"\n⚠️  Alignment summary not found: {summary_path}")
            return df

        summary = pd.read_csv(summary_path)
        if "glucose_timestamp" in summary.columns:
            summary = summary.rename(columns={"glucose_timestamp": "timestamp"})
        if "subject_id" in summary.columns:
            summary["subject_id"] = summary["subject_id"].astype(str).str.zfill(3)

        metadata_cols = [
            col
            for col in [
                "window_mode",
                "lag_minutes",
                "window_minutes",
                "window_start",
                "window_end",
                "horizon_minutes",
                "label_timestamp",
            ]
            if col in summary.columns
        ]

        if not metadata_cols:
            print("\n⚠️  No alignment metadata columns found to merge.")
            return df

        summary = summary[["subject_id", "timestamp"] + metadata_cols].drop_duplicates(
            subset=["subject_id", "timestamp"]
        )

        df = df.copy()
        if "subject_id" in df.columns:
            df["subject_id"] = df["subject_id"].astype(str).str.zfill(3)
        df["_timestamp_dt"] = pd.to_datetime(df["timestamp"], errors="coerce")
        summary["_timestamp_dt"] = pd.to_datetime(summary["timestamp"], errors="coerce")

        merged = df.merge(
            summary[["subject_id", "_timestamp_dt"] + metadata_cols],
            on=["subject_id", "_timestamp_dt"],
            how="left",
        )
        merged = merged.drop(columns=["_timestamp_dt"])

        missing_meta = merged[metadata_cols].isnull().all(axis=1).sum()
        if missing_meta > 0:
            print(
                f"\n⚠️  Alignment metadata missing for {missing_meta} rows after merge."
            )

        return merged

    def create_modeling_dataset(
        self,
        combined_df=None,
        input_file="combined_hrv_glucose_dataset.csv",
        output_file="model_ready_dataset.csv",
        handle_missing="median",  # Changed default to median
        min_valid_ratio=0.5,  # New parameter: minimum ratio of non-missing values required
    ):
        """
        Prepare dataset for machine learning models

        Args:
            combined_df: Optional pre-loaded DataFrame
            input_file: Path to combined dataset if combined_df not provided
            output_file: Where to save cleaned dataset
            handle_missing: 'drop' (remove rows with NaN) or 'median' (fill with median)
            min_valid_ratio: Minimum ratio of non-missing values required for a feature to be kept

        Returns:
            Clean DataFrame ready for modeling
        """
        print("\n" + "=" * 70)
        print("🧹 PREPARING DATASET FOR MODELING")
        print("=" * 70)

        # Load data if not provided
        if combined_df is None:
            if not Path(input_file).exists():
                print(f"❌ File not found: {input_file}")
                return None
            combined_df = pd.read_csv(input_file)

        df = combined_df.copy()
        print(f"Initial samples: {len(df)}")

        # Identify feature columns (exclude metadata)
        metadata_cols = ["subject_id", "timestamp", "date", "time"]
        optional_metadata = [
            "window_mode",
            "lag_minutes",
            "window_minutes",
            "window_start",
            "window_end",
            "horizon_minutes",
            "label_timestamp",
        ]
        metadata_cols += [col for col in optional_metadata if col in df.columns]
        target_col = "glucose_mgdl"
        feature_cols = [
            col for col in df.columns if col not in metadata_cols + [target_col]
        ]

        print(f"Initial features: {len(feature_cols)}")

        # Remove features with too many missing values
        valid_features = []
        for col in feature_cols:
            valid_ratio = 1 - (df[col].isnull().sum() / len(df))
            if valid_ratio >= min_valid_ratio:
                valid_features.append(col)
            else:
                print(
                    f"   Removing {col}: {valid_ratio*100:.1f}% valid values (below {min_valid_ratio*100:.1f}% threshold)"
                )

        df = df[metadata_cols + [target_col] + valid_features]
        feature_cols = valid_features
        print(f"Features after filtering: {len(feature_cols)}")

        # Handle remaining missing values
        if handle_missing == "drop":
            before = len(df)
            df = df.dropna(subset=feature_cols)
            after = len(df)
            if before > after:
                print(f"⚠️  Dropped {before - after} rows with missing values")
        elif handle_missing == "median":
            print("🔧 Filling missing values with median...")
            for col in feature_cols:
                if df[col].isnull().any():
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    print(
                        f"   Filled {df[col].isnull().sum()} missing values in {col} with median ({median_val:.2f})"
                    )

        # Remove infinite values
        df = df.replace([np.inf, -np.inf], np.nan)
        if df.isnull().any().any():
            print("⚠️  Found infinite values, removing affected rows...")
            df = df.dropna(subset=feature_cols)

        # Check for zero/near-zero variance features
        low_variance_features = []
        for col in feature_cols:
            if df[col].std() < 1e-10:
                low_variance_features.append(col)

        if low_variance_features:
            print(f"⚠️  Removing {len(low_variance_features)} zero-variance features")
            df = df.drop(columns=low_variance_features)
            feature_cols = [c for c in feature_cols if c not in low_variance_features]

        print(f"\n✅ Final dataset: {len(df)} samples, {len(feature_cols)} features")

        if len(df) == 0:
            print("❌ No valid samples remaining after cleaning!")
            print("\nSuggestions:")
            print("1. Try using handle_missing='median' instead of 'drop'")
            print("2. Consider lowering the min_valid_ratio threshold")
            print("3. Check your HRV analysis for missing metrics")
            return None

        # Save
        output_path = Path(output_file)
        df.to_csv(output_path, index=False)
        print(f"📄 Saved to: {output_path}")

        # Summary for paper
        print(f"\n{'='*70}")
        print("📋 DATASET READY FOR YOUR PAPER")
        print(f"{'='*70}")
        print(f"Samples: N={len(df)} from {df['subject_id'].nunique()} subjects")
        print(f"Features: {len(feature_cols)} HRV metrics")
        print(
            f"Target: Glucose (range: {df[target_col].min():.1f}-{df[target_col].max():.1f} mg/dL)"
        )

        # Glucose distribution
        hypo = len(df[df[target_col] < 70])
        normal = len(df[(df[target_col] >= 70) & (df[target_col] <= 180)])
        hyper = len(df[df[target_col] > 180])

        print(f"\nGlucose distribution:")
        print(f"   Hypoglycemic (<70 mg/dL): {hypo} ({hypo/len(df)*100:.1f}%)")
        print(f"   Normal (70-180 mg/dL): {normal} ({normal/len(df)*100:.1f}%)")
        print(f"   Hyperglycemic (>180 mg/dL): {hyper} ({hyper/len(df)*100:.1f}%)")

        print(f"\nTop 15 HRV features (alphabetically):")
        for i, feat in enumerate(sorted(feature_cols)[:15], 1):
            print(f"   {i}. {feat}")
        if len(feature_cols) > 15:
            print(f"   ... and {len(feature_cols) - 15} more features")

        print(f"{'='*70}")

        return df


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("HRV-GLUCOSE DATA COMBINER")
    print("=" * 70)

    parser = argparse.ArgumentParser(description="Combine HRV results with glucose.")
    parser.add_argument("--hrv_results_dir", type=str, default="HRV_Metrics_trailing_lag15",
                        help="Folder containing 001/, 002/, etc. with HRV metrics CSVs.")
    parser.add_argument("--combined_output", type=str,
                        default="combined_hrv_glucose_dataset.csv",
                        help="Output CSV for combined HRV+glucose data.")
    parser.add_argument("--model_output", type=str,
                        default="model_ready_dataset.csv",
                        help="Output CSV for cleaned modeling dataset.")
    parser.add_argument("--alignment_summary", type=str,
                        default=str(
                            Path("aligned_ecg_windows_trailing_lag15")
                            / "alignment_summary_all_subjects.csv"
                        ),
                        help="Path to alignment_summary_all_subjects.csv to merge window metadata.")
    parser.add_argument("--handle_missing", type=str, choices=["drop", "median"],
                        default="drop",
                        help="Missing value handling for modeling dataset.")
    parser.add_argument("--min_valid_ratio", type=float, default=0.5,
                        help="Minimum ratio of non-missing values required for a feature.")
    args = parser.parse_args()

    HRV_RESULTS_DIR = args.hrv_results_dir

    print(f"\nLooking for HRV results in: {HRV_RESULTS_DIR}")
    print("\nExpected structure:")
    print(f"  {HRV_RESULTS_DIR}/")
    print("  |- 001/")
    print("  |  |- HRV_001_20141001_191400_glucose_185_..._metrics.csv")
    print("  |  `- ...")
    print("  |- 002/")
    print("  `- ...")
    print("=" * 70)

    # Check if directory exists
    if not Path(HRV_RESULTS_DIR).exists():
        print(f"\nDirectory '{HRV_RESULTS_DIR}' not found!")
        custom_dir = input("Enter the path to your HRV results directory: ").strip()
        if custom_dir:
            HRV_RESULTS_DIR = custom_dir
        else:
            print("No directory specified. Exiting.")
            raise SystemExit(1)

    # Initialize combiner
    combiner = HRVGlucoseCombiner(hrv_results_dir=HRV_RESULTS_DIR)

    # Step 1: Combine HRV with glucose
    print("\n" + "=" * 70)
    print("STEP 1: Combining HRV results with glucose data")
    print("=" * 70)
    combined_df = combiner.combine_all_results(
        output_file=args.combined_output,
        alignment_summary_path=args.alignment_summary,
    )

    if combined_df is None:
        print("\nFailed to combine data. Please check:")
        print("1. HRV files are in subject folders (001/, 002/, etc.)")
        print("2. Files follow naming convention: HRV_XXX_..._metrics.csv")
        print("3. Files contain valid data")
        raise SystemExit(1)

    # Step 2: Prepare for modeling
    print("\n" + "=" * 70)
    print("STEP 2: Preparing dataset for machine learning")
    print("=" * 70)
    final_df = combiner.create_modeling_dataset(
        combined_df=combined_df,
        output_file=args.model_output,
        handle_missing=args.handle_missing,
        min_valid_ratio=args.min_valid_ratio,
    )

    if final_df is not None:
        print("\nSUCCESS!")
        print("\nOutput files:")
        print(f"   1. {args.combined_output} - Raw combined data")
        print(f"   2. {args.model_output} - Cleaned data for modeling")
        print("\nNext step: Run the model training script!")
        print("   Command: python glucose_prediction_experiment.py")
