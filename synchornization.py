# QC Batch Sync: APDM ↔ empatica using acc
# - Always saves plots + summary lag table
# - Only saves segmented empatica CSVs if:
#     (max_lag - min_lag) <= 5 samples review all the plots

import pandas as pd
import numpy as np
from scipy.signal import correlate
import matplotlib.pyplot as plt
plt.ioff()                 
plt.switch_backend("Agg") 
plt.close("all")           
from pathlib import Path
import random

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
empatica_path = r"R:\KumarLab4\PROJECTS\UG3\Data\Old\P17\20260623\EMPATICA\P17_20260623_inlab_plus_lum.csv"
apdm_folder = r"R:\KumarLab4\PROJECTS\UG3\Processed Data\P17\Opal_Sync" 
output_folder = r"R:\KumarLab4\PROJECTS\UG3\Processed Data\P17\EMPATICA_lumbar_Sync"

fs_apdm = 128
fs_empatica = 100
empatica_time_col = "Time"
pad_seconds = 0.0

apdm_ylim = None
empatica_ylim = None
plot_xlim = None

qc_max_lag_spread_samples = 5   # <-- QC rule: max(best_lag) - min(best_lag) <= 5


def ask_yes_no_with_image(png_path: str, title="Sync QC") -> bool:
    """
    Show a Tkinter window that displays the saved PNG + Yes/No buttons.
    Returns True if Yes, False if No/close.
    """
    import tkinter as tk
    from PIL import Image, ImageTk  # pip install pillow
    from pathlib import Path

    png_path = Path(png_path)

    root = tk.Tk()
    root.title(title)

    # Load image
    img = Image.open(png_path)

    # Resize to fit screen nicely (optional)
    max_w, max_h = 1000, 750
    w, h = img.size
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))

    tk_img = ImageTk.PhotoImage(img)

    # Image label
    lbl = tk.Label(root, image=tk_img)
    lbl.image = tk_img
    lbl.pack(padx=10, pady=10)

    # Buttons
    result = {"val": False}

    def on_yes():
        result["val"] = True
        root.destroy()

    def on_no():
        result["val"] = False
        root.destroy()

    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=10)

    tk.Button(btn_frame, text="Yes", width=10, command=on_yes).pack(side="left", padx=10)
    tk.Button(btn_frame, text="No", width=10, command=on_no).pack(side="left", padx=10)

    # If user closes window => treat as No
    root.protocol("WM_DELETE_WINDOW", on_no)

    root.mainloop()
    return result["val"]
# ------------------------------------------------------------
# Output folders (plots always saved; CSVs only saved if QC passes)
# ------------------------------------------------------------
apdm_folder = Path(apdm_folder)
empatica_folder = Path(empatica_path).parent
output_folder = Path(output_folder)
output_folder.mkdir(exist_ok=True)

outdir_fig = output_folder / "diagnostic_plots"
outdir_fig.mkdir(exist_ok=True)

# FINAL output folder (only written if QC passes)
outdir_csv_final = output_folder
outdir_csv_final.mkdir(exist_ok=True)

# summary always saved here
summary_csv_path = output_folder / "batch_alignment_summary_QC.csv"

# ------------------------------------------------------------
# GUI Yes/No helper (click dialog if available; fallback to console input)
# ------------------------------------------------------------
def ask_yes_no(prompt: str) -> bool:
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        ans = messagebox.askyesno("Sync QC", prompt)
        root.destroy()
        return bool(ans)
    except Exception:
        ans = input(f"{prompt} (y/n): ").strip().lower()
        return ans.startswith("y")
def show_info_popup(title: str, msg: str):
    import tkinter as tk
    from tkinter import messagebox
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo(title, msg)
    root.destroy()

# ------------------------------------------------------------
# Load empatica once (UNCHANGED logic)
# ------------------------------------------------------------
print("=" * 60)
print("Loading empatica once for batch processing...")

empatica = pd.read_csv(empatica_path, dtype={empatica_time_col: "string"})

empatica[empatica_time_col] = (empatica[empatica_time_col].str.strip().astype("int64"))
# Empatica Time = Unix microseconds
empatica["dt_utc"] = pd.to_datetime(empatica[empatica_time_col],unit="us",utc=True)

# Option 1: same style as Opal / Apple, convert to Eastern
empatica["dt_est"] = empatica["dt_utc"].dt.tz_convert("US/Eastern")
empatica["dt_align"] = empatica["dt_est"].dt.tz_localize(None)

empatica = empatica.sort_values("dt_align").reset_index(drop=True)

print("Empatica loaded:")
print(f"  Start: {empatica['dt_align'].iloc[0]}")
print(f"  End:   {empatica['dt_align'].iloc[-1]}")
print(f"  Samples: {len(empatica)}")
# ------------------------------------------------------------
# Find all APDM files containing 'opal8'
# ------------------------------------------------------------
apdm_files = sorted([f for f in apdm_folder.glob("*.csv") if "opal8" in f.stem.lower()])

if not apdm_files:
    raise ValueError("No APDM csv files containing 'apdm' were found.")
else:
    print(f"Found {len(apdm_files)} APDM file(s) containing 'apdm'.\n")

# We'll store per-file results from PASS-1 (compute lag + save plot)
results = []

def nearest_slice(df, start_dt, end_dt, time_col="dt_align"):
    s = (df[time_col] - start_dt).abs().idxmin()
    e = (df[time_col] - end_dt).abs().idxmin()
    if s > e:
        s, e = e, s
    return df.iloc[s:e+1].copy().reset_index(drop=True)


def build_shifted_final_empatica(empatica_df, lag_s, apdm_start, apdm_end, pad_seconds=0.0):
    """
    Same logic as multisensor synchronization:

    1. Find the raw Empatica window needed before shifting.
    2. Shift Empatica time by lag.
    3. Final crop based on Opal/APDM start and end.
    """

    raw_start = apdm_start - pd.to_timedelta(lag_s, unit="s") - pd.to_timedelta(pad_seconds, unit="s")
    raw_end   = apdm_end   - pd.to_timedelta(lag_s, unit="s") + pd.to_timedelta(pad_seconds, unit="s")

    empatica_raw = nearest_slice(
        empatica_df,
        raw_start,
        raw_end,
        time_col="dt_align"
    )

    empatica_raw["dt_shifted"] = empatica_raw["dt_align"] + pd.to_timedelta(lag_s, unit="s")

    empatica_final = empatica_raw.loc[
        (empatica_raw["dt_shifted"] >= apdm_start) &
        (empatica_raw["dt_shifted"] <= apdm_end)
    ].copy().reset_index(drop=True)

    if not empatica_final.empty:
        empatica_final["Time_s"] = (
            empatica_final["dt_shifted"] - apdm_start
        ).dt.total_seconds()

    return empatica_raw, empatica_final


def export_empatica_shifted_csv(empatica_df, lag_s, apdm_start, apdm_end, out_csv, pad_seconds=0.0):
    empatica_raw, empatica_final = build_shifted_final_empatica(
        empatica_df=empatica_df,
        lag_s=lag_s,
        apdm_start=apdm_start,
        apdm_end=apdm_end,
        pad_seconds=pad_seconds
    )

    if empatica_final.empty:
        return None

    # ------------------------------------------------------------
    # dt_shifted is timezone-naive Eastern time.
    # Localize it back to US/Eastern before converting to Unix time.
    # ------------------------------------------------------------
    dt_shifted_est = empatica_final["dt_shifted"].dt.tz_localize("US/Eastern")

    # Save readable shifted real time
    empatica_final["Real_Time_Shifted"] = (
        dt_shifted_est.dt.strftime("%Y-%m-%d %H:%M:%S.") +
        (dt_shifted_est.dt.microsecond // 1000).astype(str).str.zfill(3) +
        " " +
        dt_shifted_est.dt.strftime("%Z")
    )

    # Save corrected shifted Unix timestamp in microseconds
    empatica_final["Unix_Time_Shifted_us"] = (
        dt_shifted_est.dt.tz_convert("UTC").astype("int64") // 1000
    )

    # Rename original raw Empatica Unix timestamp
    empatica_final = empatica_final.rename(columns={
        empatica_time_col: "Unix_Time_Original"
    })

    drop_cols = [
        c for c in ["dt_utc", "dt_est", "dt_align", "dt_shifted"]
        if c in empatica_final.columns
    ]

    empatica_export = empatica_final.drop(columns=drop_cols)

    first_cols = [
        c for c in [
            "Time_s",
            "Real_Time_Shifted",
            "Unix_Time_Shifted_us",
            "Unix_Time_Original"
        ]
        if c in empatica_export.columns
    ]

    empatica_export = empatica_export[
        first_cols + [c for c in empatica_export.columns if c not in first_cols]
    ]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    empatica_export.to_csv(out_csv, index=False)

    return str(out_csv)
# ------------------------------------------------------------
# PASS 1: compute lag + save plots + store lag info (DO NOT save segmented empatica csv)
# ------------------------------------------------------------
for apdm_path in apdm_files:
    print("\n" + "=" * 60)
    print(f"Processing: {apdm_path.name}")

    apdm_base = apdm_path.stem
    fig_path = outdir_fig / f"{apdm_base}_diagnostic.png"

    try:
        # ----------------------------------------------------
        # 1. Load APDM data
        # ----------------------------------------------------
        apdm = pd.read_csv(apdm_path)
        apdm["Time"] = apdm["Time"].astype(str).str.replace("'", "", regex=False).astype("int64")
        apdm["dt_utc"] = pd.to_datetime(apdm["Time"], unit="us", utc=True)
        apdm["dt_est"] = apdm["dt_utc"].dt.tz_convert("US/Eastern")
        apdm["dt_align"] = apdm["dt_est"].dt.tz_localize(None)
        apdm = apdm.sort_values("dt_align").reset_index(drop=True)

        apdm_start = apdm["dt_align"].iloc[0]
        apdm_end = apdm["dt_align"].iloc[-1]

        # ----------------------------------------------------
        # 2. TEMPORAL SEGMENTATION FIRST to find lag
        #    This is only for cross-correlation / lag estimation.
        # ----------------------------------------------------
        empatica_seg = nearest_slice(
            empatica,
            apdm_start,
            apdm_end,
            time_col="dt_align"
        )

        if empatica_seg.empty or len(empatica_seg) < 2:
            raise ValueError("Empatica temporal segment is empty or <2 rows.")

        empatica_seg_duration = (
            empatica_seg["dt_align"].iloc[-1] -
            empatica_seg["dt_align"].iloc[0]
        ).total_seconds()

        if empatica_seg_duration <= 0:
            raise ValueError(f"Empatica segment duration invalid: {empatica_seg_duration}")

        fs_common = len(empatica_seg) / empatica_seg_duration

        print("\nEmpatica temporal segment for lag:")
        print(f"  Start: {empatica_seg['dt_align'].iloc[0]}")
        print(f"  End:   {empatica_seg['dt_align'].iloc[-1]}")
        print(f"  Samples: {len(empatica_seg)}")
        print(f"  fs_common: {fs_common:.3f} Hz")

        # ----------------------------------------------------
        # 3. Compute resultant acceleration
        # ----------------------------------------------------
        apdm_res = np.sqrt(
            apdm["Acc_X"].values**2 +
            apdm["Acc_Y"].values**2 +
            apdm["Acc_Z"].values**2
        )

        empatica_res = np.sqrt(
            empatica_seg["Acc_X"].values**2 +
            empatica_seg["Acc_Y"].values**2 +
            empatica_seg["Acc_Z"].values**2
        )

        # ----------------------------------------------------
        # 4. Interpolate APDM resultant to empatica timestamps
        # ----------------------------------------------------
        t_apdm = (apdm["dt_align"] - apdm_start).dt.total_seconds().to_numpy()
        t_empatica = (empatica_seg["dt_align"] - apdm_start).dt.total_seconds().to_numpy()

        apdm_res_resampled = np.interp(
            t_empatica,
            t_apdm,
            apdm_res,
            left=apdm_res[0],
            right=apdm_res[-1]
        )

        apdm_cc = apdm_res_resampled
        empatica_cc = empatica_res.copy()
        min_len = len(apdm_cc)

        # ----------------------------------------------------
        # 5. Cross-correlation to find lag
        # ----------------------------------------------------
        apdm_centered = apdm_cc - np.mean(apdm_cc)
        empatica_centered = empatica_cc - np.mean(empatica_cc)

        corr = correlate(apdm_centered, empatica_centered, mode="full")
        lags = np.arange(-min_len + 1, min_len)

        best_lag_idx = np.argmax(corr)
        best_lag = int(lags[best_lag_idx])

        lag_seconds = best_lag / fs_common
        lag_ms = lag_seconds * 1000

        # ----------------------------------------------------
        # 6. Apply lag using Opal/APDM start/end for final segmentation
        #    This is for Plot 3 only in PASS 1.
        # ----------------------------------------------------
        empatica_raw_for_plot, empatica_final = build_shifted_final_empatica(
            empatica_df=empatica,
            lag_s=lag_seconds,
            apdm_start=apdm_start,
            apdm_end=apdm_end,
            pad_seconds=pad_seconds
        )

        if empatica_final.empty:
            print("WARNING: Empatica final segment empty after lag-adjusted crop.")

        # ----------------------------------------------------
        # 7. Prepare aligned signals for CC plot
        # ----------------------------------------------------
        if best_lag > 0:
            empatica_cc_aligned = np.concatenate([np.zeros(best_lag), empatica_cc[:-best_lag]])
        elif best_lag < 0:
            empatica_cc_aligned = np.concatenate([empatica_cc[-best_lag:], np.zeros(-best_lag)])
        else:
            empatica_cc_aligned = empatica_cc

        time_cc = np.arange(min_len) / fs_common

        # ----------------------------------------------------
        # 8. Original time axes for plotting
        # ----------------------------------------------------
        t_apdm_orig = (apdm["dt_align"] - apdm_start).dt.total_seconds()
        t_empatica_seg_unshifted = (empatica_raw_for_plot["dt_align"] - apdm_start).dt.total_seconds()
        empatica_res_unshifted_plot = np.sqrt(
            empatica_raw_for_plot["Acc_X"].to_numpy()**2 +
            empatica_raw_for_plot["Acc_Y"].to_numpy()**2 +
            empatica_raw_for_plot["Acc_Z"].to_numpy()**2
        )

        if not empatica_final.empty:
            t_empatica_plot3 = empatica_final["Time_s"].to_numpy()
            empatica_res_plot3 = np.sqrt(
                empatica_final["Acc_X"].to_numpy()**2 +
                empatica_final["Acc_Y"].to_numpy()**2 +
                empatica_final["Acc_Z"].to_numpy()**2
            )
        else:
            t_empatica_plot3 = (
                empatica_raw_for_plot["dt_shifted"] - apdm_start
            ).dt.total_seconds().to_numpy()

            empatica_res_plot3 = empatica_res_unshifted_plot
        # ----------------------------------------------------
        # 9. Save diagnostic figure (always)
        # ----------------------------------------------------
        fig = plt.figure(figsize=(14, 12))
        gs = fig.add_gridspec(4, 1, hspace=0.35)

        # Plot 0
        ax0 = fig.add_subplot(gs[0])
        ln0_1 = ax0.plot(t_apdm_orig, apdm_res, color='tab:blue', linewidth=1.2, alpha=0.8,
                         label='APDM resultant (128 Hz)')
        ax0.set_xlabel('Time (seconds, APDM reference)')
        ax0.set_ylabel('APDM |Acc|', color='tab:blue')
        ax0.tick_params(axis='y', labelcolor='tab:blue')
        ax0.grid(True, alpha=0.3)

        ax0r = ax0.twinx()
        ln0_2 = ax0r.plot(t_empatica_seg_unshifted, empatica_res_unshifted_plot, color='tab:red', linestyle='--',
                          linewidth=1.2, alpha=0.8,
                          label='empatica resultant (~100 Hz, segment)')
        ax0r.set_ylabel('empatica |Acc|', color='tab:red')
        ax0r.tick_params(axis='y', labelcolor='tab:red')

        if apdm_ylim is not None:
            ax0.set_ylim(apdm_ylim)
        if empatica_ylim is not None:
            ax0r.set_ylim(empatica_ylim)
        if plot_xlim is not None:
            ax0.set_xlim(plot_xlim)

        lines0 = ln0_1 + ln0_2
        labels0 = [l.get_label() for l in lines0]
        ax0.legend(lines0, labels0, loc='upper right')
        ax0.set_title('Original Resultant Acceleration BEFORE Alignment')

        # Plot 1
        ax1 = fig.add_subplot(gs[1])
        ax1.plot(lags / fs_common, corr, color='tab:blue', linewidth=1)
        ax1.axvline(lag_seconds, color='tab:red', linestyle='--', linewidth=2,
                    label=f'Best lag = {lag_seconds:.6f} s')
        ax1.set_xlabel('Lag (seconds)')
        ax1.set_ylabel('Cross-correlation')
        ax1.set_title('Cross-correlation of Resultant Acc (APDM resampled → empatica grid)')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # Plot 2
        ax2 = fig.add_subplot(gs[2])
        ln2_1 = ax2.plot(time_cc, apdm_cc, color='tab:blue', linewidth=1.2, alpha=0.8,
                         label='APDM resultant (resampled to empatica length)')
        ax2.set_xlabel('Time (seconds, resampled grid)')
        ax2.set_ylabel('APDM |Acc| (resampled)', color='tab:blue')
        ax2.tick_params(axis='y', labelcolor='tab:blue')
        ax2.grid(True, alpha=0.3)

        ax2r = ax2.twinx()
        ln2_2 = ax2r.plot(time_cc, empatica_cc_aligned, color='tab:red', linestyle='--',
                          linewidth=1.2, alpha=0.8,
                          label='empatica resultant (aligned, CC grid)')
        ax2r.set_ylabel('empatica |Acc| (CC grid)', color='tab:red')
        ax2r.tick_params(axis='y', labelcolor='tab:red')

        if plot_xlim is not None:
            ax2.set_xlim(plot_xlim)

        lines2 = ln2_1 + ln2_2
        labels2 = [l.get_label() for l in lines2]
        ax2.legend(lines2, labels2, loc='upper right')
        ax2.set_title('Resampled Resultant Acc After Alignment (for CC)')

        # Plot 3
        ax3 = fig.add_subplot(gs[3])
        ln3_1 = ax3.plot(t_apdm_orig, apdm_res, color='tab:blue', linewidth=1.2, alpha=0.8,
                         label='APDM resultant (128 Hz, original)')
        ax3.set_xlabel('Time (seconds, APDM reference)')
        ax3.set_ylabel('APDM |Acc|', color='tab:blue')
        ax3.tick_params(axis='y', labelcolor='tab:blue')
        ax3.grid(True, alpha=0.3)

        ax3r = ax3.twinx()
        ln3_2 = ax3r.plot(t_empatica_plot3, empatica_res_plot3, color='tab:red', linestyle='--',
                          linewidth=1.2, alpha=0.8,
                          label='empatica resultant (~100 Hz, shifted by lag)')
        ax3r.set_ylabel('empatica |Acc|', color='tab:red')
        ax3r.tick_params(axis='y', labelcolor='tab:red')

        if apdm_ylim is not None:
            ax3.set_ylim(apdm_ylim)
        if empatica_ylim is not None:
            ax3r.set_ylim(empatica_ylim)
        if plot_xlim is not None:
            ax3.set_xlim(plot_xlim)

        lines3 = ln3_1 + ln3_2
        labels3 = [l.get_label() for l in lines3]
        ax3.legend(lines3, labels3, loc='upper right')
        ax3.set_title(f'ORIGINAL Signals Aligned Using Estimated Lag ({lag_ms:.1f} ms)')

        plt.tight_layout()
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

        # store result
        results.append({
            "apdm_file": apdm_path.name,
            "apdm_path": str(apdm_path),
            "empatica_file": Path(empatica_path).name,
            "best_lag_samples": best_lag,
            "lag_seconds": float(lag_seconds),
            "lag_ms": float(lag_ms),
            "fs_common": float(fs_common),
            "max_correlation": float(corr[best_lag_idx]),
            "plot_png": str(fig_path),
            "error": ""
        })

        print(f"Saved plot: {fig_path}")
        print(f"Best lag (samples): {best_lag}")

    except Exception as e:
        print(f"ERROR processing {apdm_path.name}: {e}")
        # still record error in summary
        results.append({
            "apdm_file": apdm_path.name,
            "apdm_path": str(apdm_path),
            "empatica_file": Path(empatica_path).name,
            "best_lag_samples": np.nan,
            "lag_seconds": np.nan,
            "lag_ms": np.nan,
            "fs_common": np.nan,
            "max_correlation": np.nan,
            "plot_png": str(fig_path) if fig_path.exists() else "",
            "error": str(e)
        })

# ------------------------------------------------------------
# Save summary CSV (always)
# ------------------------------------------------------------
summary_df = pd.DataFrame(results)

# compute QC lag spread only on successful rows
ok_df = summary_df[summary_df["error"].eq("") & summary_df["best_lag_samples"].notna()].copy()

qc_lag_pass = False
lag_min = lag_max = lag_spread = np.nan

if len(ok_df) > 0 and ok_df["best_lag_samples"].notna().all():
    lag_min = int(ok_df["best_lag_samples"].min())
    lag_max = int(ok_df["best_lag_samples"].max())
    lag_spread = lag_max - lag_min
    qc_lag_pass = (lag_spread <= qc_max_lag_spread_samples)

summary_df["group_lag_min"] = lag_min
summary_df["group_lag_max"] = lag_max
summary_df["group_lag_spread"] = lag_spread
summary_df["qc_lag_pass"] = qc_lag_pass
summary_df["qc_user_review_pass"] = ""   # fill later


summary_df.to_csv(summary_csv_path, index=False)
print("\nSaved summary CSV (lags only):")
print(summary_csv_path)

# ------------------------------------------------------------
# QC step 1: lag spread check
# ------------------------------------------------------------

any_errors = (summary_df["error"].astype(str).str.len() > 0).any()

print("\n" + "="*60)
print(f"QC lag spread: min={lag_min}, max={lag_max}, spread={lag_spread} samples")
print(f"QC lag pass (<= {qc_max_lag_spread_samples} samples)? {qc_lag_pass}")
print(f"Any file errors? {any_errors}")
print("="*60)
lag_msg = (
    f"Smallest lag (samples): {lag_min}\n"
    f"Biggest lag (samples):  {lag_max}\n"
    f"Lag spread (samples):   {lag_spread}\n\n"
    f"Spread <= {qc_max_lag_spread_samples}?  {qc_lag_pass}\n"
    f"Any file errors? {any_errors}\n\n"
    f"Next: you will review trials one by one."
)
show_info_popup("Lag summary", lag_msg)

qc_user_pass = False

# If lag spread passed and no errors, do manual review
# ------------------------------------------------------------
# Manual QC (PER-TRIAL): review every trial; Yes saves, No skips
# ------------------------------------------------------------
qc_can_review = (len(ok_df) > 0)

# default values
summary_df["qc_user_review_pass"] = False
summary_df["empatica_saved_csv"] = ""

approved_files = []  # list of apdm_file names that passed manual QC
# Manual QC (PER-TRIAL): review every trial; Yes saves, No skips
if qc_can_review:
    print(f"\nManual QC: reviewing {len(ok_df)} trial(s) one by one...")

    # Review in a stable order (by filename)
    ok_df_sorted = ok_df.sort_values("apdm_file").reset_index(drop=True)

    for i, row in enumerate(ok_df_sorted.itertuples(index=False), start=1):
        apdm_name = row.apdm_file
        png_path = row.plot_png

        # Show Tk window with image + Yes/No
        passed = ask_yes_no_with_image(
            str(png_path),
            title=f"QC {i}/{len(ok_df_sorted)} - {apdm_name}"
        )

        # record decision
        summary_df.loc[summary_df["apdm_file"] == apdm_name, "qc_user_review_pass"] = bool(passed)

        if passed:
            approved_files.append(apdm_name)

    print(f"\nQC results: {len(approved_files)}/{len(ok_df_sorted)} approved.")
else:
    print("Skipping manual QC (lag spread failed OR errors exist OR no valid files).")

# update summary CSV with QC decisions
summary_df.to_csv(summary_csv_path, index=False)

print("\nQC decision:")
print(f"Approved trials: {len(approved_files)} / {len(ok_df)}")
#print(f"  qc_overall_pass     = {qc_overall_pass}")
print(f"  (summary updated)   = {summary_csv_path}")

# ------------------------------------------------------------
# PASS 2: save ONLY the trials you clicked YES on
# ------------------------------------------------------------
if len(approved_files) > 0:
    print("\nSaving empatica synced CSVs for APPROVED trials only...")

    approved_df = ok_df[ok_df["apdm_file"].isin(approved_files)].copy()

    for row in approved_df.itertuples(index=False):
        apdm_path = Path(row.apdm_path)
        apdm_base = apdm_path.stem
        base_short = "_".join(apdm_path.stem.split("_")[:4])
        lag_seconds = float(row.lag_seconds)

        # re-run minimal steps to export (same math as before)
        apdm = pd.read_csv(apdm_path)
        apdm["Time"] = apdm["Time"].astype(str).str.replace("'", "", regex=False).astype("int64")
        apdm["dt_utc"] = pd.to_datetime(apdm["Time"], unit="us", utc=True)
        apdm["dt_est"] = apdm["dt_utc"].dt.tz_convert("US/Eastern")
        apdm["dt_align"] = apdm["dt_est"].dt.tz_localize(None)
        apdm = apdm.sort_values("dt_align").reset_index(drop=True)

        apdm_start = apdm["dt_align"].iloc[0]
        apdm_end = apdm["dt_align"].iloc[-1]

        out_csv = outdir_csv_final / f"{base_short}_empatica.csv"

        saved = export_empatica_shifted_csv(
            empatica_df=empatica,
            lag_s=lag_seconds,
            apdm_start=apdm_start,
            apdm_end=apdm_end,
            out_csv=out_csv,
            pad_seconds=pad_seconds
        )

        if saved is None:
            print(f"  WARNING: empty crop, skipped: {out_csv.name}")
            continue

        # record saved path in summary
        summary_df.loc[summary_df["apdm_file"] == row.apdm_file, "empatica_saved_csv"] = str(out_csv)

        print(f"  Saved: {out_csv.name}")

    print("\nDone ✅")
else:
    print("\nNo trials approved (or QC skipped). Not saving any empatica synced CSVs.")

summary_df.to_csv(summary_csv_path, index=False)
print(f"\nUpdated summary saved to:\n  {summary_csv_path}")