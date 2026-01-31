import pandas as pd
import os


def create_tracking_template():
    """
    Create a simple tracking template for manual ECG-glucose alignment
    """

    # Template structure
    template = {
        "subject_id": [],
        "glucose_date": [],
        "glucose_time": [],
        "glucose_mmol": [],
        "glucose_mgdl": [],
        "ecg_file_used": [],
        "window_filename": [],
        "window_extracted": ["NO"],
        "hrv_processed": ["NO"],
        "notes": [""],
    }

    # Example rows
    examples = [
        [
            "001",
            "01/10/2014",
            "19:14:00",
            10.3,
            185.4,
            "2014_10_01-19_00_00_ECG.csv",
            "001_20141001_191400_glucose_185.4mgdL.csv",
            "NO",
            "NO",
            "",
        ],
        [
            "001",
            "01/10/2014",
            "19:19:00",
            9.9,
            178.2,
            "2014_10_01-19_00_00_ECG.csv",
            "001_20141001_191900_glucose_178.2mgdL.csv",
            "NO",
            "NO",
            "",
        ],
        [
            "001",
            "01/10/2014",
            "19:24:00",
            9.8,
            176.4,
            "2014_10_01-19_00_00_ECG.csv",
            "001_20141001_192400_glucose_176.4mgdL.csv",
            "NO",
            "NO",
            "",
        ],
    ]

    df = pd.DataFrame(examples, columns=template.keys())

    # Save template
    df.to_csv("manual_alignment_tracker.csv", index=False)
    print("Created: manual_alignment_tracker.csv")
    print("\nHow to use:")
    print("1. Fill in rows for each glucose reading you want to process")
    print("2. Extract ECG window manually")
    print("3. Change 'window_extracted' to 'YES'")
    print("4. Run HRV software on the window")
    print("5. Change 'hrv_processed' to 'YES'")
    print("6. Add any notes about quality issues")

    return df


def load_glucose_and_prep(
    glucose_csv_path, output_csv="glucose_readings_to_process.csv"
):
    """
    Load glucose data and prepare it for manual selection

    Args:
        glucose_csv_path: Path to glucose.csv file
        output_csv: Output filename
    """
    df = pd.read_csv(glucose_csv_path)

    # Filter to CGM only
    df = df[df["type"] == "cgm"].copy()

    # Add mg/dL column
    df["glucose_mgdl"] = df["glucose"] * 18.0

    # Add columns for tracking
    df["selected"] = "NO"
    df["window_filename"] = ""
    df["window_extracted"] = "NO"
    df["hrv_processed"] = "NO"
    df["notes"] = ""

    # Save
    df.to_csv(output_csv, index=False)

    print(f"Prepared glucose data saved to: {output_csv}")
    print(f"Total CGM readings: {len(df)}")
    print(f"\nNext steps:")
    print(f"1. Open {output_csv} in Excel")
    print(f"2. Select 20-30 readings by changing 'selected' to 'YES'")
    print(f"3. Fill in 'window_filename' for selected readings")
    print(f"4. Use this as your processing checklist")

    return df


def create_hrv_results_template(tracking_csv="manual_alignment_tracker.csv"):
    """
    Create template for collecting HRV results

    Args:
        tracking_csv: Path to your tracking CSV
    """
    # HRV metrics columns
    hrv_columns = [
        "SDNN",
        "RMSSD",
        "PNN50",
        "PNN20",
        "Nn50",
        "Nn20",
        "Mean_Rr",
        "Median_Rr",
        "Mean_Hr",
        "Std_Hr",
        "Total_Power",
        "Ulf_Power",
        "Ulf_Power_Nu",
        "VLF_Power",
        "VLF_Power_Nu",
        "LF_Power",
        "LF_Power_Nu",
        "HF_Power",
        "HF_Power_Nu",
        "LF_HF_Ratio",
        "Sd1",
        "Sd2",
        "Sd1_Sd2_Ratio",
        "Ellipse_Area",
        "Csi",
        "Cvi",
        "Modified_Csi",
        "DFA_alpha1",
    ]

    if os.path.exists(tracking_csv):
        df = pd.read_csv(tracking_csv)

        # Add HRV columns
        for col in hrv_columns:
            df[col] = None

        df.to_csv("hrv_results_collection.csv", index=False)
        print(f"Created: hrv_results_collection.csv")
        print(f"\nHow to use:")
        print(f"1. After running HRV software on a window")
        print(f"2. Copy the HRV metrics into the corresponding row")
        print(f"3. This becomes your final dataset for model training")
    else:
        print(f"Error: {tracking_csv} not found")
        print("Create it first using create_tracking_template()")


def combine_hrv_results(
    hrv_results_csv="hrv_results_collection.csv",
    output_csv="final_dataset_for_training.csv",
):
    """
    Clean up and finalize the dataset for model training

    Args:
        hrv_results_csv: CSV with HRV results filled in
        output_csv: Final cleaned dataset
    """
    if not os.path.exists(hrv_results_csv):
        print(f"Error: {hrv_results_csv} not found")
        return None

    df = pd.read_csv(hrv_results_csv)

    # Filter to only processed windows
    df_processed = df[df["hrv_processed"] == "YES"].copy()

    print(f"Total processed windows: {len(df_processed)}")

    if len(df_processed) == 0:
        print("No processed windows found!")
        return None

    # Check for missing HRV data
    hrv_columns = [
        col
        for col in df.columns
        if col
        in [
            "SDNN",
            "RMSSD",
            "PNN50",
            "Mean_Hr",
            "LF_Power",
            "HF_Power",
            "LF_HF_Ratio",
            "Sd1",
            "Sd2",
            "DFA_alpha1",
        ]
    ]

    missing_data = df_processed[hrv_columns].isnull().sum()
    if missing_data.sum() > 0:
        print("\nWarning: Missing HRV data detected:")
        print(missing_data[missing_data > 0])

    # Create final dataset
    final_columns = [
        "subject_id",
        "glucose_date",
        "glucose_time",
        "glucose_mgdl",
    ] + hrv_columns

    df_final = df_processed[final_columns].copy()

    # Save
    df_final.to_csv(output_csv, index=False)

    print(f"\nFinal dataset saved to: {output_csv}")
    print(f"Shape: {df_final.shape}")
    print(f"\nThis file is ready for model training!")

    # Summary statistics
    print(f"\nDataset Summary:")
    print(f"  Subjects: {df_final['subject_id'].nunique()}")
    print(f"  Total samples: {len(df_final)}")
    print(
        f"  Glucose range: {df_final['glucose_mgdl'].min():.1f} - {df_final['glucose_mgdl'].max():.1f} mg/dL"
    )

    return df_final


# ============================================================================
# QUICK START FUNCTIONS
# ============================================================================


def quick_start():
    """
    Run this to get started quickly
    """
    print("=" * 60)
    print("MANUAL ECG-GLUCOSE ALIGNMENT - QUICK START")
    print("=" * 60)

    print("\nStep 1: Create tracking template")
    create_tracking_template()

    print("\n" + "=" * 60)
    print("\nStep 2: (Optional) Prepare glucose data")
    print("Run: load_glucose_and_prep('path/to/001/glucose.csv')")

    print("\n" + "=" * 60)
    print("\nStep 3: After extracting windows, create HRV collection template")
    print("Run: create_hrv_results_template()")

    print("\n" + "=" * 60)
    print("\nStep 4: After processing all HRV, combine results")
    print("Run: combine_hrv_results()")

    print("\n" + "=" * 60)
    print("\nRECOMMENDED WORKFLOW:")
    print("1. Pick 3 subjects with both ECG and glucose data")
    print("2. For each subject, select 20-25 diverse glucose readings")
    print("3. Manually extract ECG windows (±2.5 min around each reading)")
    print("4. Run your HRV software on each window")
    print("5. Collect HRV results in the template")
    print("6. Combine into final dataset (60-75 samples total)")
    print("7. Train models!")
    print("=" * 60)


if __name__ == "__main__":
    quick_start()
