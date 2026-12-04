import pandas as pd
import numpy as np
from scipy.signal import correlate
import matplotlib.pyplot as plt
plt.ioff()
plt.switch_backend("Agg")
from pathlib import Path
import datetime as dt

UG = Path(r"R:\KumarLab3\PROJECTS\wesens\Data\Analysis\smith_dl\Synchronization\UG068")
opal_path = UG / "APDM" / "W068_20211022_opal8_lab.csv"
delsys_dir = UG / "delsys_IMU"
outdir = UG / "diagnostic_plots_test"
outdir.mkdir(exist_ok=True)

# ------------------------------------------------------------
# Load continuous Opal once
# ------------------------------------------------------------
with open(opal_path, "r") as f:
    row1 = f.readline().rstrip("\n").split(",")

serial_cols = [i for i, v in enumerate(row1) if i > 0 and v.strip() != ""]
blocks = {row1[c + 3].strip(): c for c in serial_cols}

opal_raw = pd.read_csv(opal_path, skiprows=3, header=None, low_memory=False)
opal_time_us = opal_raw[0].astype("int64")
opal_dt_align = pd.to_datetime(opal_time_us, unit="us", utc=True).dt.tz_convert("US/Eastern").dt.tz_localize(None)

def gyro_resultant(block_start):
    gx = opal_raw[block_start + 3].to_numpy(dtype=float)
    gy = opal_raw[block_start + 4].to_numpy(dtype=float)
    gz = opal_raw[block_start + 5].to_numpy(dtype=float)
    return np.sqrt(gx**2 + gy**2 + gz**2)

opal_gyro = {
    "Left Lower Leg": gyro_resultant(blocks["Left Lower Leg"]),
    "Right Lower Leg": gyro_resultant(blocks["Right Lower Leg"]),
}
print(f"Opal continuous range: {opal_dt_align.iloc[0]} -> {opal_dt_align.iloc[-1]}")

leg_map = {
    "Left Lower Leg": "imu_non_tib",
    "Right Lower Leg": "imu_oa_tib",
}

def parse_delsys(path):
    with open(path, "r") as f:
        lines = f.readlines()
    ts_line = next(l for l in lines if l.startswith("TIME_STAMP"))
    header_idx = next(i for i, l in enumerate(lines) if l.startswith("SAMPLE\t"))
    abs_start = dt.datetime.strptime(ts_line.split("\t")[1].strip(), "%Y-%m-%d, %H:%M:%S.%f")
    header_cols = lines[header_idx].rstrip("\n").split("\t")
    n_triples = len(header_cols) // 3
    col_names = [header_cols[t * 3 + 2] for t in range(n_triples)]
    data = pd.read_csv(path, sep="\t", skiprows=header_idx + 1, header=None, dtype=str)

    def get_channel(name):
        idx = col_names.index(name)
        t = data[idx * 3 + 1].astype(float).to_numpy()
        v = data[idx * 3 + 2].astype(float).to_numpy()
        return t, v

    return abs_start, get_channel

results = []

delsys_files = sorted(delsys_dir.glob("*.tsv"))
print(f"Found {len(delsys_files)} Delsys trial files\n")

for dpath in delsys_files:
    trial_name = dpath.stem
    print(f"=== {trial_name} ===")
    abs_start, get_channel = parse_delsys(dpath)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    for row_i, (opal_loc, delsys_sensor) in enumerate(leg_map.items()):
        t_x, gx = get_channel(f"{delsys_sensor}_GYRO_X")
        t_y, gy = get_channel(f"{delsys_sensor}_GYRO_Y")
        t_z, gz = get_channel(f"{delsys_sensor}_GYRO_Z")
        delsys_gyro_res = np.sqrt(gx**2 + gy**2 + gz**2)
        delsys_t_rel = t_x
        delsys_dt_align = abs_start + pd.to_timedelta(delsys_t_rel, unit="s")
        fs_delsys = len(delsys_t_rel) / delsys_t_rel[-1]

        pad = pd.Timedelta(minutes=5)
        win_start = delsys_dt_align[0] - pad
        win_end = delsys_dt_align[-1] + pad
        mask = (opal_dt_align >= win_start) & (opal_dt_align <= win_end)
        n_in_window = int(mask.sum())

        row = {
            "trial": trial_name, "leg": opal_loc, "delsys_sensor": delsys_sensor,
            "lag_seconds": np.nan, "norm_corr": np.nan, "n_overlap": 0, "error": ""
        }

        if n_in_window < 10:
            row["error"] = "empty window"
            results.append(row)
            continue

        opal_win_dt = opal_dt_align[mask].reset_index(drop=True)
        opal_win_gyro = opal_gyro[opal_loc][mask.to_numpy()]

        t0 = opal_win_dt.iloc[0]
        t_opal_s = (opal_win_dt - t0).dt.total_seconds().to_numpy()
        t_delsys_s = (delsys_dt_align - t0).total_seconds()

        opal_resampled = np.interp(t_delsys_s, t_opal_s, opal_win_gyro, left=np.nan, right=np.nan)
        valid = ~np.isnan(opal_resampled)
        opal_resampled = opal_resampled[valid]
        delsys_vals = delsys_gyro_res[valid]
        t_delsys_valid = t_delsys_s[valid]

        if len(opal_resampled) < 10:
            row["error"] = "insufficient overlap"
            results.append(row)
            continue

        a = opal_resampled - np.mean(opal_resampled)
        b = delsys_vals - np.mean(delsys_vals)
        corr = correlate(a, b, mode="full")
        lags = np.arange(-len(b) + 1, len(a))
        best_idx = np.argmax(corr)
        best_lag_samples = lags[best_idx]
        lag_seconds = best_lag_samples / fs_delsys
        norm = np.sqrt(np.sum(a**2) * np.sum(b**2))
        norm_corr = corr[best_idx] / norm if norm > 0 else np.nan

        row.update({"lag_seconds": float(lag_seconds), "norm_corr": float(norm_corr), "n_overlap": len(opal_resampled)})
        results.append(row)
        print(f"  {opal_loc:16s} <-> {delsys_sensor:12s}  lag={lag_seconds:+.4f}s  corr={norm_corr:.3f}")

        # ---- plot: cross-correlation (left col), aligned signals (right col) ----
        ax_cc = axes[row_i, 0]
        ax_cc.plot(lags / fs_delsys, corr, color="tab:blue", linewidth=1)
        ax_cc.axvline(lag_seconds, color="tab:red", linestyle="--", label=f"lag={lag_seconds:.4f}s")
        ax_cc.set_title(f"{opal_loc} vs {delsys_sensor} - cross-correlation")
        ax_cc.set_xlabel("Lag (s)")
        ax_cc.legend()
        ax_cc.grid(alpha=0.3)

        ax_al = axes[row_i, 1]
        t_opal_shifted = t_opal_s - lag_seconds
        ax_al.plot(t_opal_shifted, opal_win_gyro, color="tab:blue", alpha=0.7, label="Opal (shifted)")
        ax_al2 = ax_al.twinx()
        ax_al2.plot(t_delsys_s, delsys_gyro_res, color="tab:red", linestyle="--", alpha=0.7, label="Delsys")
        ax_al.set_xlim(t_delsys_s[0] - 1, t_delsys_s[-1] + 1)
        ax_al.set_title(f"{opal_loc} vs {delsys_sensor} - aligned (corr={norm_corr:.3f})")
        ax_al.set_xlabel("Time (s, Delsys trial-relative)")

    plt.tight_layout()
    fig_path = outdir / f"{trial_name}_diagnostic.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {fig_path.name}\n")

summary = pd.DataFrame(results)
summary_path = outdir / "batch_summary_test.csv"
summary.to_csv(summary_path, index=False)

print("=== SUMMARY TABLE ===")
print(summary.to_string(index=False))

print("\n=== Per-leg lag consistency across trials ===")
for leg in leg_map:
    sub = summary[(summary["leg"] == leg) & summary["lag_seconds"].notna()]
    if len(sub) > 0:
        print(f"{leg}: mean={sub['lag_seconds'].mean():+.4f}s  std={sub['lag_seconds'].std():.4f}s  "
              f"min={sub['lag_seconds'].min():+.4f}s  max={sub['lag_seconds'].max():+.4f}s  n={len(sub)}")
