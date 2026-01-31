import argparse
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")


class ECGGlucoseAligner:
    """
    Aligns ECG recordings with glucose measurements from D1NAMO dataset
    """

    def __init__(
        self,
        ecg_base_path,
        glucose_base_path,
        output_dir="aligned_windows",
        window_mode="trailing_lagged",
        lag_minutes=15,
        window_minutes=5,
        horizon_minutes=0,
    ):
        """
        Initialize aligner with base paths

        Args:
            ecg_base_path: Path to diabetes_subset_ecg_data folder
            glucose_base_path: Path to diabetes_subset_pictures-glucose-food-insulin folder
            output_dir: Directory to save extracted ECG windows
        """
        self.ecg_base_path = Path(ecg_base_path)
        self.glucose_base_path = Path(glucose_base_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.window_mode = window_mode
        self.lag_minutes = lag_minutes
        self.window_minutes = window_minutes
        self.horizon_minutes = horizon_minutes
        self.subject_reports = {}
        self._validate_window_config()

    def _validate_window_config(self):
        valid_modes = {"centered", "trailing_lagged"}
        if self.window_mode not in valid_modes:
            raise ValueError(
                f"Invalid window_mode '{self.window_mode}'. Choose from {sorted(valid_modes)}."
            )
        if self.window_minutes <= 0:
            raise ValueError("window_minutes must be > 0.")
        if self.lag_minutes < 0:
            raise ValueError("lag_minutes must be >= 0.")
        if self.horizon_minutes < 0:
            raise ValueError("horizon_minutes must be >= 0.")

    def get_window_bounds(self, glucose_time):
        """
        Compute ECG window bounds based on mode.

        For centered: window_minutes is full window length.
        For trailing_lagged: window is [t - lag - window, t - lag].
        """
        if self.window_mode == "centered":
            half_window = timedelta(minutes=self.window_minutes / 2.0)
            start_time = glucose_time - half_window
            end_time = glucose_time + half_window
        else:
            lag = timedelta(minutes=self.lag_minutes)
            window = timedelta(minutes=self.window_minutes)
            end_time = glucose_time - lag
            start_time = end_time - window

        return start_time, end_time

    def parse_ecg_timestamp(self, time_value):
        """
        Parse ECG timestamp - handles both full datetime strings and Excel time values

        Args:
            time_value: Could be a string like "04/10/2014 06:39:01" or Excel serial time

        Returns:
            datetime object or None if parsing fails
        """
        if pd.isna(time_value):
            return None

        # If it's already a datetime object
        if isinstance(time_value, (pd.Timestamp, datetime)):
            return time_value

        # Try parsing as string with various formats
        if isinstance(time_value, str):
            time_str = time_value.strip()

            # Try common datetime formats
            for fmt in [
                "%d/%m/%Y %H:%M:%S",
                "%Y-%m-%d %H:%M:%S",
                "%m/%d/%Y %H:%M:%S",
                "%d/%m/%Y %H:%M:%S.%f",
            ]:
                try:
                    return datetime.strptime(time_str, fmt)
                except ValueError:
                    continue

            # If format not matched, try pandas' flexible parser
            try:
                return pd.to_datetime(time_str, dayfirst=True)
            except:
                pass

        # Try as numeric (Excel serial date)
        try:
            time_float = float(time_value)
            # Excel epoch is 1899-12-30
            excel_epoch = datetime(1899, 12, 30)
            return excel_epoch + timedelta(days=time_float)
        except:
            pass

        return None

    def load_glucose_data(self, subject_id):
        """
        Load glucose data for a subject

        Args:
            subject_id: Subject ID (e.g., '001')

        Returns:
            DataFrame with parsed timestamps
        """
        glucose_file = self.glucose_base_path / subject_id / "glucose.csv"

        if not glucose_file.exists():
            print(f"Warning: Glucose file not found for subject {subject_id}")
            return None

        df = pd.read_csv(glucose_file)

        # Debug: Print column names and sample data
        print("\nDebug info:")
        print("Columns:", df.columns.tolist())
        print("Sample date:", df["date"].iloc[0])
        print("Sample time:", df["time"].iloc[0])
        print("Combined:", str(df["date"].iloc[0]) + " " + str(df["time"].iloc[0]))

        # Ensure the columns are strings and strip any whitespace
        df["date"] = df["date"].astype(str).str.strip()
        df["time"] = df["time"].astype(str).str.strip()

        # Parse datetime with ISO format (YYYY-MM-DD)
        df["timestamp"] = pd.to_datetime(
            df["date"] + " " + df["time"], format="%Y-%m-%d %H:%M:%S"
        )

        # Filter only CGM readings (more frequent, more reliable)
        df_cgm = df[df["type"] == "cgm"].copy()

        # Convert glucose from mmol/L to mg/dL (multiply by 18.018, typically rounded to 18)
        df_cgm["glucose_mgdl"] = df_cgm["glucose"] * 18.0

        print(f"\nSubject {subject_id}: Loaded {len(df_cgm)} CGM glucose readings")
        print(
            f"  Date range: {df_cgm['timestamp'].min()} to {df_cgm['timestamp'].max()}"
        )
        print(
            f"  Glucose range: {df_cgm['glucose'].min():.1f} - {df_cgm['glucose'].max():.1f} mmol/L"
        )
        print(
            f"               ({df_cgm['glucose_mgdl'].min():.1f} - {df_cgm['glucose_mgdl'].max():.1f} mg/dL)"
        )

        return df_cgm

    def find_ecg_files(self, subject_id):
        """
        Find all ECG recording files for a subject

        Args:
            subject_id: Subject ID (e.g., '001')

        Returns:
            List of tuples (folder_name, file_path)
        """
        subject_path = self.ecg_base_path / subject_id / "sensor_data"

        if not subject_path.exists():
            print(f"Warning: ECG path not found for subject {subject_id}")
            return []

        ecg_files = []
        for folder in subject_path.iterdir():
            if folder.is_dir():
                ecg_file = folder / f"{folder.name}_ECG.csv"
                if ecg_file.exists():
                    ecg_files.append((folder.name, ecg_file))

        ecg_files.sort()  # Sort by folder name (chronological)

        print(f"Subject {subject_id}: Found {len(ecg_files)} ECG recordings")
        for folder_name, _ in ecg_files:
            print(f"  - {folder_name}")

        return ecg_files

    def load_ecg_file_with_timestamps(self, ecg_file_path, folder_name):
        """
        Load ECG file and parse timestamps properly

        Args:
            ecg_file_path: Path to ECG CSV file
            folder_name: Folder name (for reference)

        Returns:
            DataFrame with timestamps
        """
        # Read the file with comma separator (limit inference to reduce memory)
        try:
            df = pd.read_csv(
                ecg_file_path,
                sep=",",
                usecols=[0, 1],
                header=0,
                dtype={0: "string", 1: "float32"},
                engine="c",
                low_memory=False,
                memory_map=True,
            )
        except Exception as exc:
            print(
                f"  Warning: fast CSV read failed ({exc}). "
                "Falling back to python engine."
            )
            try:
                df = pd.read_csv(
                    ecg_file_path,
                    sep=",",
                    usecols=[0, 1],
                    header=0,
                    dtype={0: "string", 1: "float32"},
                    engine="python",
                    on_bad_lines="skip",
                )
            except Exception as exc2:
                print(
                    f"  Warning: python read failed ({exc2}). "
                    "Falling back to single-column parse."
                )
                df = pd.read_csv(
                    ecg_file_path,
                    sep=",",
                    header=None,
                    names=["combined"],
                    dtype="string",
                    engine="python",
                    on_bad_lines="skip",
                )

        print(f"  Loaded ECG file with columns: {df.columns.tolist()}")
        print(f"  First few rows:")
        print(df.head())

        # Split the combined column into Time and EcgWaveform
        if len(df.columns) == 1:
            # Split the single column into two
            df[["Time", "EcgWaveform"]] = df[df.columns[0]].str.split(",", expand=True)
            df = df.drop(columns=[df.columns[0]])  # Drop the original combined column
        elif "Time" not in df.columns or "EcgWaveform" not in df.columns:
            # Fall back to the first two columns
            df = df.rename(
                columns={df.columns[0]: "Time", df.columns[1]: "EcgWaveform"}
            )

        # Convert EcgWaveform to numeric
        df["EcgWaveform"] = pd.to_numeric(
            df["EcgWaveform"], errors="coerce", downcast="float"
        )

        # Parse timestamps with vectorized datetime handling to reduce memory use
        time_series = df["Time"]
        timestamps = pd.to_datetime(time_series, errors="coerce", dayfirst=True)
        missing_mask = timestamps.isna()
        if missing_mask.any():
            time_numeric = pd.to_numeric(time_series[missing_mask], errors="coerce")
            if time_numeric.notna().any():
                excel_epoch = pd.Timestamp(1899, 12, 30)
                numeric_ts = excel_epoch + pd.to_timedelta(time_numeric, unit="D")
                timestamps.loc[missing_mask] = numeric_ts

        df["timestamp"] = timestamps

        # Remove rows with invalid timestamps or ECG values
        initial_len = len(df)
        df.dropna(subset=["timestamp", "EcgWaveform"], inplace=True)

        if len(df) < initial_len:
            print(
                f"    Removed {initial_len - len(df)} rows with invalid timestamps or ECG values"
            )

        # Forward fill the 'fs' column (sampling frequency)
        if "fs" in df.columns:
            df["fs"] = df["fs"].fillna(method="ffill")
            df["fs"] = df["fs"].fillna(250)  # Default to 250 Hz if still missing
        else:
            df["fs"] = 250  # Default sampling frequency

        print(f"  Loaded ECG: {len(df)} samples")
        if len(df) > 0:
            print(f"    Time range: {df['timestamp'].min()} to {df['timestamp'].max()}")
            duration = (
                df["timestamp"].max() - df["timestamp"].min()
            ).total_seconds() / 60
            print(f"    Duration: {duration:.1f} minutes")

            # Calculate actual sampling rate
            if len(df) > 1:
                sample_size = 200000
                if len(df) > sample_size:
                    sample_ts = df["timestamp"].iloc[:sample_size]
                else:
                    sample_ts = df["timestamp"]
                time_diffs = sample_ts.diff().dt.total_seconds()
                median_interval = time_diffs.median()
                actual_fs = 1 / median_interval if median_interval > 0 else 250
                print(f"    Actual sampling rate: ~{actual_fs:.1f} Hz")

        # Drop raw time strings to reduce memory footprint
        if "Time" in df.columns:
            df = df.drop(columns=["Time"])

        # Rename columns to standard names without copying large arrays
        df.rename(columns={"EcgWaveform": "ecg"}, inplace=True)

        return df

    def extract_ecg_window(self, ecg_df, start_time, end_time, end_inclusive=True):
        """
        Extract ECG window between start and end timestamps

        Args:
            ecg_df: DataFrame with ECG data and timestamps
            start_time: Window start timestamp
            end_time: Window end timestamp
            end_inclusive: Whether to include the end timestamp

        Returns:
            DataFrame with ECG window, or None if insufficient data
        """
        # Extract window
        if end_inclusive:
            mask = (ecg_df["timestamp"] >= start_time) & (
                ecg_df["timestamp"] <= end_time
            )
        else:
            mask = (ecg_df["timestamp"] >= start_time) & (
                ecg_df["timestamp"] < end_time
            )
        window_df = ecg_df[mask].copy()

        if len(window_df) == 0:
            return None

        # Reset time to start from 0 (in seconds)
        window_df["t_seconds"] = (
            window_df["timestamp"] - window_df["timestamp"].min()
        ).dt.total_seconds()

        return window_df[["t_seconds", "ecg", "fs"]].rename(columns={"t_seconds": "t"})

    def align_subject(self, subject_id, save_windows=True, min_samples=750):
        """
        Align ECG and glucose data for a subject

        Args:
            subject_id: Subject ID (e.g., '001')
            save_windows: Whether to save extracted ECG windows
            min_samples: Minimum number of ECG samples required in window (default 750 = 3 sec at 250 Hz)

        Returns:
            DataFrame with alignment results
        """
        print(f"\n{'='*60}")
        print(f"Processing Subject {subject_id}")
        print(f"{'='*60}")

        # Load glucose data
        glucose_df = self.load_glucose_data(subject_id)
        if glucose_df is None or len(glucose_df) == 0:
            return None
        glucose_by_time = glucose_df.set_index("timestamp")

        # Find ECG files
        ecg_files = self.find_ecg_files(subject_id)
        if len(ecg_files) == 0:
            return None

        # Results storage
        alignment_results = []
        candidate_total = 0
        dropped_no_window_total = 0
        dropped_short_total = 0
        dropped_label_missing_total = 0
        min_window_start = None
        max_window_end = None

        # Process each ECG recording
        for folder_name, ecg_file_path in ecg_files:
            print(f"\nProcessing ECG recording: {folder_name}")

            # Load ECG with timestamps
            ecg_df = self.load_ecg_file_with_timestamps(ecg_file_path, folder_name)

            if len(ecg_df) == 0:
                continue

            # Get ECG time range
            ecg_start = ecg_df["timestamp"].min()
            ecg_end = ecg_df["timestamp"].max()

            # Find glucose readings within this ECG recording (with buffer)
            if self.window_mode == "centered":
                buffer_minutes = self.window_minutes / 2.0
                lower_bound = ecg_start - timedelta(minutes=buffer_minutes)
                upper_bound = ecg_end + timedelta(minutes=buffer_minutes)
            else:
                lower_bound = ecg_start - timedelta(
                    minutes=self.lag_minutes + self.window_minutes
                )
                upper_bound = ecg_end + timedelta(minutes=self.lag_minutes)

            glucose_in_range = glucose_df[
                (glucose_df["timestamp"] >= lower_bound)
                & (glucose_df["timestamp"] <= upper_bound)
            ].copy()

            print(f"  Found {len(glucose_in_range)} glucose readings in range")
            candidate_total += len(glucose_in_range)

            # Extract windows for each glucose reading
            extracted_count = 0
            dropped_no_window = 0
            dropped_short = 0
            dropped_label_missing = 0
            for idx, glucose_row in glucose_in_range.iterrows():
                glucose_time = glucose_row["timestamp"]
                label_time = glucose_time + timedelta(minutes=self.horizon_minutes)
                if label_time not in glucose_by_time.index:
                    dropped_label_missing += 1
                    continue

                label_row = glucose_by_time.loc[label_time]
                if isinstance(label_row, pd.DataFrame):
                    label_row = label_row.iloc[0]

                glucose_value_mmol = float(label_row["glucose"])
                glucose_value_mgdl = float(label_row["glucose_mgdl"])

                # Extract ECG window
                window_start, window_end = self.get_window_bounds(glucose_time)
                end_inclusive = self.window_mode == "centered"
                window_df = self.extract_ecg_window(
                    ecg_df,
                    window_start,
                    window_end,
                    end_inclusive=end_inclusive,
                )

                if window_df is None or len(window_df) == 0:
                    dropped_no_window += 1
                    continue

                if len(window_df) < min_samples:
                    dropped_short += 1
                    continue

                if min_window_start is None or window_start < min_window_start:
                    min_window_start = window_start
                if max_window_end is None or window_end > max_window_end:
                    max_window_end = window_end

                if window_df is not None and len(window_df) >= min_samples:
                    # Create window filename
                    time_str = glucose_time.strftime("%Y%m%d_%H%M%S")
                    window_filename = f"{subject_id}_{time_str}_glucose_{glucose_value_mgdl:.1f}mgdL.csv"
                    window_path = self.output_dir / subject_id
                    window_path.mkdir(exist_ok=True)

                    if save_windows:
                        window_df.to_csv(window_path / window_filename, index=False)

                    # Record alignment
                    alignment_results.append(
                        {
                            "subject_id": subject_id,
                            "ecg_recording": folder_name,
                            "glucose_timestamp": glucose_time,
                            "glucose_mmol": glucose_value_mmol,
                            "glucose_mgdl": glucose_value_mgdl,
                            "label_timestamp": label_time,
                            "horizon_minutes": self.horizon_minutes,
                            "window_mode": self.window_mode,
                            "lag_minutes": self.lag_minutes,
                            "window_minutes": self.window_minutes,
                            "window_start": window_start,
                            "window_end": window_end,
                            "window_filename": window_filename,
                            "ecg_samples": len(window_df),
                            "window_duration_sec": window_df["t"].max()
                            - window_df["t"].min(),
                        }
                    )
                    extracted_count += 1

            print(f"  Successfully extracted {extracted_count} windows")
            if dropped_no_window > 0 or dropped_short > 0 or dropped_label_missing > 0:
                print(
                    "  Dropped windows: "
                    f"{dropped_no_window} no ECG, "
                    f"{dropped_short} too short, "
                    f"{dropped_label_missing} label missing"
                )
            dropped_no_window_total += dropped_no_window
            dropped_short_total += dropped_short
            dropped_label_missing_total += dropped_label_missing

        if len(alignment_results) == 0:
            print(f"\nNo valid alignments found for subject {subject_id}")
            return None

        results_df = pd.DataFrame(alignment_results)
        if self.window_mode == "trailing_lagged":
            lag_delta = timedelta(minutes=self.lag_minutes)
            violations = results_df[
                results_df["window_end"]
                > results_df["glucose_timestamp"] - lag_delta
            ]
            if len(violations) > 0:
                raise AssertionError(
                    f"Leakage check failed for subject {subject_id}: "
                    f"{len(violations)} window(s) end after glucose_time - lag."
                )

        self.subject_reports[subject_id] = {
            "glucose_candidates": candidate_total,
            "extracted_windows": len(results_df),
            "dropped_no_window": dropped_no_window_total,
            "dropped_short": dropped_short_total,
            "dropped_label_missing": dropped_label_missing_total,
            "coverage_start": min_window_start,
            "coverage_end": max_window_end,
        }

        print(f"\n{'='*60}")
        print(f"Subject {subject_id} Summary:")
        print(f"  Window mode: {self.window_mode}")
        if self.window_mode == "trailing_lagged":
            print(
                f"  Window: {self.window_minutes} min, Lag: {self.lag_minutes} min"
            )
        else:
            print(f"  Window: {self.window_minutes} min (centered)")
        if self.horizon_minutes > 0:
            print(f"  Label horizon: +{self.horizon_minutes} min")
        print(f"  Candidate glucose readings: {candidate_total}")
        print(f"  Total aligned windows: {len(results_df)}")
        print(
            "  Dropped: "
            f"{dropped_no_window_total} no ECG, "
            f"{dropped_short_total} too short, "
            f"{self.subject_reports[subject_id]['dropped_label_missing']} label missing"
        )
        print(
            f"  Glucose range: {results_df['glucose_mmol'].min():.1f} - {results_df['glucose_mmol'].max():.1f} mmol/L"
        )
        print(
            f"                ({results_df['glucose_mgdl'].min():.1f} - {results_df['glucose_mgdl'].max():.1f} mg/dL)"
        )
        print(f"  Average window size: {results_df['ecg_samples'].mean():.0f} samples")
        print(
            f"  Average window duration: {results_df['window_duration_sec'].mean():.1f} seconds"
        )
        if min_window_start is not None and max_window_end is not None:
            print(f"  Window coverage: {min_window_start} to {max_window_end}")
        print(f"{'='*60}")

        return results_df

    def process_multiple_subjects(self, subject_ids, min_samples=750):
        """
        Process multiple subjects

        Args:
            subject_ids: List of subject IDs (e.g., ['001', '002', '003'])

        Returns:
            Combined DataFrame with all alignments
        """
        all_results = []

        for subject_id in subject_ids:
            if subject_id.isdigit() and len(subject_id) < 3:
                subject_id = subject_id.zfill(3)
            results = self.align_subject(
                subject_id, save_windows=True, min_samples=min_samples
            )
            if results is not None:
                all_results.append(results)

        if len(all_results) == 0:
            print("\nNo alignments found for any subject!")
            return None

        combined_df = pd.concat(all_results, ignore_index=True)

        # Save summary
        summary_file = self.output_dir / "alignment_summary_all_subjects.csv"
        combined_df.to_csv(summary_file, index=False)
        print(f"\nAlignment summary saved to: {summary_file}")
        legacy_summary_file = self.output_dir / "alignment_summary.csv"
        if legacy_summary_file != summary_file:
            combined_df.to_csv(legacy_summary_file, index=False)

        # Print overall summary
        print(f"\n{'='*60}")
        print(f"OVERALL SUMMARY")
        print(f"{'='*60}")
        print(f"Total subjects processed: {len(subject_ids)}")
        print(f"Total aligned windows: {len(combined_df)}")
        print(f"Windows per subject:")
        for subject_id in subject_ids:
            count = len(combined_df[combined_df["subject_id"] == subject_id])
            report = self.subject_reports.get(subject_id, {})
            dropped_total = report.get("dropped_no_window", 0) + report.get(
                "dropped_short", 0
            )
            dropped_total += report.get("dropped_label_missing", 0)
            print(f"  {subject_id}: {count} windows (dropped {dropped_total})")
            coverage_start = report.get("coverage_start")
            coverage_end = report.get("coverage_end")
            if coverage_start is not None and coverage_end is not None:
                print(f"     Coverage: {coverage_start} to {coverage_end}")
        print(f"\nGlucose statistics (mg/dL):")
        print(
            f"  Range: {combined_df['glucose_mgdl'].min():.1f} - {combined_df['glucose_mgdl'].max():.1f}"
        )
        print(
            f"  Mean: {combined_df['glucose_mgdl'].mean():.1f} ± {combined_df['glucose_mgdl'].std():.1f}"
        )
        print(f"  Median: {combined_df['glucose_mgdl'].median():.1f}")

        # Glucose categories (using mmol/L thresholds)
        hypo = len(combined_df[combined_df["glucose_mmol"] < 3.9])
        normal = len(
            combined_df[
                (combined_df["glucose_mmol"] >= 3.9)
                & (combined_df["glucose_mmol"] <= 10.0)
            ]
        )
        hyper = len(combined_df[combined_df["glucose_mmol"] > 10.0])

        print(f"\nGlucose categories:")
        print(f"  Hypoglycemic (<70 mg/dL): {hypo} ({hypo/len(combined_df)*100:.1f}%)")
        print(f"  Normal (70-180 mg/dL): {normal} ({normal/len(combined_df)*100:.1f}%)")
        print(
            f"  Hyperglycemic (>180 mg/dL): {hyper} ({hyper/len(combined_df)*100:.1f}%)"
        )
        print(f"{'='*60}")

        return combined_df


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    # CONFIGURE THESE PATHS
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ECG_BASE_PATH = os.path.join(
        script_dir, "diabetes_subset_ecg_data", "diabetes_subset_ecg_data"
    )
    GLUCOSE_BASE_PATH = os.path.join(
        script_dir,
        "diabetes_subset_pictures-glucose-food-insulin",
        "diabetes_subset_pictures-glucose-food-insulin",
    )

    parser = argparse.ArgumentParser(description="ECG-Glucose Alignment Tool")
    parser.add_argument(
        "--window_mode",
        choices=["centered", "trailing_lagged"],
        default="trailing_lagged",
        help="Windowing strategy for ECG extraction.",
    )
    parser.add_argument(
        "--lag_minutes",
        type=float,
        default=15,
        help="Lag between glucose timestamp and ECG window end (minutes).",
    )
    parser.add_argument(
        "--window_minutes",
        type=float,
        default=5,
        help="Window length in minutes (full window).",
    )
    parser.add_argument(
        "--horizon_minutes",
        type=float,
        default=0,
        help="Label horizon in minutes (label at t + horizon).",
    )
    parser.add_argument(
        "--subjects",
        type=str,
        default="001,002,003,004,005",
        help="Comma-separated subject IDs to process.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for ECG windows and summaries.",
    )
    parser.add_argument(
        "--ecg_base_path",
        type=str,
        default=ECG_BASE_PATH,
        help="Path to diabetes_subset_ecg_data.",
    )
    parser.add_argument(
        "--glucose_base_path",
        type=str,
        default=GLUCOSE_BASE_PATH,
        help="Path to diabetes_subset_pictures-glucose-food-insulin.",
    )
    parser.add_argument(
        "--min_samples",
        type=int,
        default=750,
        help="Minimum number of ECG samples required in a window.",
    )
    args = parser.parse_args()

    subjects = []
    for subj in [s.strip() for s in args.subjects.split(",") if s.strip()]:
        if subj.isdigit() and len(subj) < 3:
            subjects.append(subj.zfill(3))
        else:
            subjects.append(subj)
    if args.output_dir:
        output_dir = args.output_dir
    else:
        if args.window_mode == "trailing_lagged":
            lag_label = f"{args.lag_minutes:g}"
            horizon_label = (
                f"_h{args.horizon_minutes:g}" if args.horizon_minutes > 0 else ""
            )
            output_dir = f"aligned_ecg_windows_trailing_lag{lag_label}{horizon_label}"
        else:
            output_dir = "aligned_ecg_windows"

    print("ECG-Glucose Alignment Tool")
    print("=" * 60)
    print(f"ECG data path: {args.ecg_base_path}")
    print(f"Glucose data path: {args.glucose_base_path}")
    print(f"Output directory: {output_dir}")
    print(f"Window mode: {args.window_mode}")
    if args.window_mode == "trailing_lagged":
        print(f"Lag: {args.lag_minutes} min | Window: {args.window_minutes} min")
    else:
        print(f"Window length (centered): {args.window_minutes} min")
    if args.horizon_minutes > 0:
        print(f"Label horizon: +{args.horizon_minutes} min")
    print(f"Subjects to process: {subjects}")
    print("=" * 60)

    # Initialize aligner
    aligner = ECGGlucoseAligner(
        ecg_base_path=args.ecg_base_path,
        glucose_base_path=args.glucose_base_path,
        output_dir=output_dir,
        window_mode=args.window_mode,
        lag_minutes=args.lag_minutes,
        window_minutes=args.window_minutes,
        horizon_minutes=args.horizon_minutes,
    )

    # Process subjects
    alignment_results = aligner.process_multiple_subjects(
        subjects, min_samples=args.min_samples
    )

    if alignment_results is not None:
        print(
            f"\nAlignment complete! Check '{output_dir}' folder for extracted ECG windows."
        )
        print(f"You can now run your HRV software on these files.")
        print(f"\nNext steps:")
        print(f"1. Verify a few extracted CSV files look correct")
        print(f"2. Run your HRV software on the windows")
        print(f"3. Combine HRV results with glucose values")
        print(f"4. Train prediction models")
    else:
        print("\nAlignment failed. Please check your data paths and file formats.")
