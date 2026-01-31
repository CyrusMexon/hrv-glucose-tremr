# Trailing/Lagged ECG Windowing (No Leakage)

This repo now supports trailing, lagged ECG windows so HRV features for time `t` only use ECG strictly before the glucose label at `t`.

## Step 1: Extract trailing/lagged windows

Example (default: 5-minute window ending 15 minutes before CGM timestamp):

```bash
python extract_windows.py --window_mode trailing_lagged --lag_minutes 15 --window_minutes 5
```

Outputs:
- Windows: `aligned_ecg_windows_trailing_lag15/001/001_YYYYMMDD_HHMMSS_glucose_XXXmgdL.csv`
- Summary: `aligned_ecg_windows_trailing_lag15/alignment_summary_all_subjects.csv`

Optional: predict a future glucose label (t + horizon). This creates a folder suffix like `_h30`:

```bash
python extract_windows.py --window_mode trailing_lagged --lag_minutes 15 --window_minutes 5 --horizon_minutes 30
```

If you want centered windows (legacy behavior):

```bash
python extract_windows.py --window_mode centered --window_minutes 5 --output_dir aligned_ecg_windows
```

## Step 2: Run HRV Studio on the windows

Use your existing HRV Studio batch workflow to process the CSV windows folder and export metrics.
Expected output structure:

```
HRV_Metrics_trailing_lag15/
  001/
    HRV_001_YYYYMMDD_HHMMSS_glucose_XXX_..._metrics.csv
  002/
    ...
```

## Step 3: Combine HRV metrics with glucose labels

```bash
python combine_hrv_results.py ^
  --hrv_results_dir HRV_Metrics_trailing_lag15 ^
  --alignment_summary aligned_ecg_windows_trailing_lag15/alignment_summary_all_subjects.csv ^
  --combined_output combined_hrv_glucose_dataset_trailing_lag15.csv ^
  --model_output model_ready_dataset_trailing_lag15.csv
```

Notes:
- The combined dataset keeps the same schema as before.
- If `alignment_summary_all_subjects.csv` is provided, metadata columns (`window_mode`, `lag_minutes`, `window_minutes`, `window_start`, `window_end`) are added.
- If `--horizon_minutes` > 0, `label_timestamp` and `horizon_minutes` are also included.
