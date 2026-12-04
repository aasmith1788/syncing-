# APDM–Empatica Synchronization

## 1. Purpose

This Python script synchronizes Empatica sensor data with APDM Opal data using three-axis acceleration and cross-correlation. APDM is the reference device: its timestamps remain unchanged, while Empatica timestamps are corrected to align the two recordings.

The script processes multiple APDM trial files against one continuous Empatica recording, generates diagnostic plots, and exports synchronized Empatica data for manually approved trials.

## 2. Requirements

- Python 3
- pandas, numpy, scipy, matplotlib, Pillow
- Tkinter (for interactive quality-control windows)

Install the Python packages with:

```bash
pip install pandas numpy scipy matplotlib pillow
```

Run the script in a desktop Python environment that supports Tkinter.

## 3. Input data and configuration (lines 16–32)

| Variable | Description |
|---|---|
| `empatica_path` | Path to the continuous Empatica CSV file. |
| `apdm_folder` | Folder containing individual APDM trial CSV files. |
| `output_folder` | Destination for synchronized CSVs, diagnostic plots and summary. |
| `fs_apdm` | Nominal APDM sampling rate: 128 Hz. |
| `fs_empatica` | Nominal sampling rate of the Empatica input: 100 Hz. |
| `empatica_time_col` | Timestamp column in the Empatica CSV (`Time`). |
| `pad_seconds` | Extra time around the raw extraction window before final cropping. Default: 0. |
| `apdm_ylim`, `empatica_ylim` | Optional y-axis limits for original-signal plots. |
| `plot_xlim` | Optional time-axis limits for signal plots. |
| `qc_max_lag_spread_samples` | Threshold for reporting lag consistency across trials. Default: 5 samples. |

Both input datasets must contain `Time` (Unix timestamps in microseconds) and numeric `Acc_X`, `Acc_Y`, `Acc_Z` columns. Other Empatica columns are retained in the exported data. The script selects APDM CSV files whose filenames contain `opal8` (case-insensitive).

The configured sampling rates describe the inputs; the lag calculation actually uses a sampling rate estimated from each Empatica segment (`fs_common`).

## 4. Synchronization workflow

```text
Load continuous Empatica data and individual APDM trials
                         |
Convert timestamps to a common time format
                         |
Extract corresponding Empatica segment for each APDM trial
                         |
Calculate resultant acceleration for both devices
                         |
Interpolate APDM acceleration to Empatica timestamps
                         |
Estimate lag using cross-correlation
                         |
Shift original Empatica timestamps and crop to APDM trial
                         |
Generate diagnostic plots and review each trial
                         |
Export approved trials and summary table
```

### Step 1: Load data and standardize timestamps (lines 129–159, 279–289)

Empatica data are loaded once. Each APDM trial is loaded separately in the processing loop.

Unix timestamps in microseconds are converted to UTC datetime, then US/Eastern time. The timezone information is removed to create the `dt_align` column used for alignment. Both datasets are sorted by time.

The first and last APDM timestamps define the reference trial boundaries (`apdm_start` and `apdm_end`).

### Step 2: Initial temporal segmentation (lines 164–169, 291–319)

Since Empatica records continuously and APDM data are organized into individual trials, the script first extracts the approximate corresponding Empatica segment.

`nearest_slice()` finds the Empatica rows closest to the APDM start and end times and returns the rows between them.

This initial segment is only used for lag estimation, not as the final synchronized output.

The script estimates the Empatica sampling rate using:

```python
fs_common = len(empatica_seg) / empatica_seg_duration
```

### Step 3: Calculate resultant acceleration (lines 321–334)

The acceleration magnitude is calculated from the three accelerometer axes:

```python
acc_res = np.sqrt(Acc_X**2 + Acc_Y**2 + Acc_Z**2)
```

Using the magnitude reduces the effect of differences in sensor orientation. The two sensors should still capture comparable movement patterns for reliable alignment.

### Step 4: Interpolate APDM acceleration (lines 336–352)

APDM and Empatica have different sampling rates. Before calculating cross-correlation, the script interpolates APDM resultant acceleration to the Empatica timestamps.

```python
apdm_res_resampled = np.interp(
    t_empatica, t_apdm, apdm_res,
    left=apdm_res[0], right=apdm_res[-1]
)
```

- `t_apdm`: APDM timestamps in seconds relative to the APDM trial start.
- `t_empatica`: Empatica segment timestamps relative to the same start.
- `apdm_res`: original APDM acceleration magnitude.
- `apdm_res_resampled`: APDM acceleration evaluated at the Empatica timestamps.

`np.interp()` performs linear interpolation and uses the first or last APDM value outside its time range. Both arrays now have the same length. Interpolation is only used for lag estimation and diagnostic plotting; it does not modify the final exported sensor measurements.

### Step 5: Estimate lag using cross-correlation (lines 354–367)

The mean is subtracted from each signal before cross-correlation to remove its constant offset.

```python
apdm_centered = apdm_cc - np.mean(apdm_cc)
empatica_centered = empatica_cc - np.mean(empatica_cc)

corr = correlate(apdm_centered, empatica_centered, mode="full")
lags = np.arange(-min_len + 1, min_len)
best_lag_idx = np.argmax(corr)
best_lag = int(lags[best_lag_idx])
lag_seconds = best_lag / fs_common
lag_ms = lag_seconds * 1000
```

Cross-correlation measures how well the signals match at different relative shifts. The lag corresponding to the highest correlation is selected.

With the current order of inputs (`APDM`, `Empatica`):

| Estimated lag | Correction to Empatica timestamps |
|---|---|
| Positive | Add time (shift later). |
| Negative | Subtract time (shift earlier). |
| Zero | No shift. |

For example, a lag of +10 samples at 100 Hz corresponds to adding 0.10 seconds to every Empatica timestamp in that trial.

### Step 6: Correct timestamps and perform final segmentation (lines 172–203, 369–382)

`build_shifted_final_empatica()` extracts data again from the full original Empatica recording. The extraction boundaries account for the estimated lag:

```python
raw_start = apdm_start - lag - padding
raw_end = apdm_end - lag + padding
```

Here, lag and padding represent time durations. The actual code uses `pd.to_timedelta()`.

The script then corrects each Empatica timestamp:

```python
empatica_raw["dt_shifted"] = empatica_raw["dt_align"] + pd.to_timedelta(lag_s, unit="s")
```

Finally, it retains only rows whose corrected timestamps fall within the original APDM start and end times, and calculates `Time_s` relative to the APDM trial start.

This second segmentation is necessary because shifting timestamps changes which original samples belong to the reference trial. The original sensor measurement values are preserved.

## 5. Diagnostic plots (lines 384–519)

Each successfully processed trial generates a PNG containing four panels:

| Panel | Description |
|---|---|
| 1 | Original acceleration signals before alignment, using their original timestamps. |
| 2 | Cross-correlation versus lag in seconds; the selected lag is marked with a vertical line. |
| 3 | APDM interpolated to the Empatica grid and Empatica shifted by the estimated number of samples. Zero padding is used for visualization. |
| 4 | Original acceleration values plotted using the corrected Empatica timestamps. This is the main plot for checking the final alignment. |

APDM is blue and Empatica is red. The acceleration signals use separate y-axes, so focus on whether corresponding movement features occur at the same time rather than whether their amplitudes are identical.

## 6. Quality control (lines 521–649)

The script runs in two passes. In Pass 1, it estimates a lag and saves diagnostic plots for each successful trial, without exporting synchronized data.

It calculates the lag spread across successful trials:

```python
lag_spread = max(best_lag_samples) - min(best_lag_samples)
qc_lag_pass = lag_spread <= qc_max_lag_spread_samples
```

A summary popup reports whether the spread is within five samples and whether processing errors occurred. Each successful trial is then shown in a separate manual review window.

- **Yes:** approve the trial for export.
- **No or close:** skip the trial.

**Important:** In the current implementation, the five-sample threshold is informational. A failed lag-spread check or errors in other trials do not block manual review or export of individually approved, successful trials. The actual review condition is `len(ok_df) > 0`.

When reviewing, check that distinctive acceleration peaks align in Panel 4, including at the beginning and end of the trial. Do not approve a trial solely because it has a high cross-correlation value.

## 7. Export and output files (lines 206–266, 651–701)

In Pass 2, the script uses the stored lag for each approved trial and calls `export_empatica_shifted_csv()` to rebuild and export the final segment.

```text
output_folder/
    diagnostic_plots/
        <APDM trial stem>_diagnostic.png
    batch_alignment_summary_QC.csv
    <first four underscore-separated APDM filename components>_empatica.csv
```

The synchronized CSV contains:

| Column | Meaning |
|---|---|
| `Time_s` | Corrected time in seconds relative to the APDM trial start. |
| `Real_Time_Shifted` | Corrected readable Eastern timestamp, displayed to milliseconds. |
| `Unix_Time_Shifted_us` | Corrected Unix timestamp in microseconds. |
| `Unix_Time_Original` | Original Empatica timestamp in microseconds. |
| Remaining columns | Original Empatica measurements for the retained samples. |

The summary CSV records filenames, estimated lag in samples/seconds/milliseconds, estimated sampling rate, maximum cross-correlation, plot location, processing errors, group lag spread, manual QC decision and exported CSV path.

The summary is updated during processing and after export. An approved trial with an empty final crop is skipped. Existing outputs with matching filenames may be overwritten, so use a dedicated output folder and verify unique trial names.

## 8. Main helper functions

| Function | Purpose |
|---|---|
| `nearest_slice()` | Extract rows closest to requested time boundaries. |
| `build_shifted_final_empatica()` | Extract original data, correct timestamps and crop to the APDM trial. |
| `export_empatica_shifted_csv()` | Format and save synchronized Empatica data. |
| `ask_yes_no_with_image()` | Display a diagnostic plot and collect manual approval. |
| `show_info_popup()` | Display the group lag summary. |
| `ask_yes_no()` | General Yes/No helper with console fallback; not used in the current main workflow. |

## 9. Assumptions and limitations

- APDM is treated as the timing reference; the script does not independently establish its absolute timing accuracy.
- Input timestamps must already be approximately comparable and cover the same physical movement. Check overlap before alignment; nearest-row extraction alone does not guarantee overlap.
- The method assumes approximately regular sampling. Missing samples, signal dropouts or irregular timestamps can affect the lag estimate. For uniformly spaced samples, `(N - 1) / duration` is a more precise endpoint-based rate estimate than the current `N / duration` calculation.
- The script searches the full cross-correlation range without normalization or a maximum-lag constraint. Repetitive movements may produce an incorrect peak. Visual QC is important.
- A single constant lag is applied per trial. Clock drift within a trial is not explicitly corrected.
- The code does not resample the final exported data to the APDM sampling grid; it corrects timestamps and crops the original Empatica rows.
- The group QC threshold compares samples even though the estimated sampling rate can differ between trials. Comparing lag in seconds may be useful when rates differ.
- Timezone-naive Eastern timestamps can be ambiguous around daylight-saving transitions. Keeping alignment in UTC is a possible improvement.

## 10. How to run

1. Update the three file/folder paths in the configuration section and confirm the output folder's parent exists.
2. Verify the timestamp and acceleration column names and APDM filename filter.
3. Run the script and check the printed recording times and estimated sampling rates.
4. Review the lag summary and each diagnostic plot.
5. Approve only trials with satisfactory alignment.
6. Check `batch_alignment_summary_QC.csv` and the exported CSVs before further analysis.
