import pandas as pd
import numpy as np
from scipy.signal import correlate, correlation_lags
import matplotlib.pyplot as plt
plt.ioff()
plt.switch_backend("Agg")
from pathlib import Path
import datetime as dt
import zoneinfo

# ------------------------------------------------------------
# Combines:
#  - Correct sensor extraction (verified against raw Opal header:
#    Right/Left Lower Leg blocks read directly, gravity on Acc_Z,
#    matching the file's own column layout -- NOT the stale
#    Dina_SPM _opal3.csv file, which turned out to be a different
#    sensor entirely).
#  - The notebook's stricter cross-correlation validation: bounded
#    +-MAX_LAG_SECONDS search window and a minimum-overlap-fraction
#    gate, instead of an unbounded global argmax (which is
#    vulnerable to locking onto an adjacent gait-cycle side lobe).
#  - DST-safe Delsys timestamp localization (zoneinfo, not a naive
#    datetime assumed to already be Eastern).
# ------------------------------------------------------------

UG = Path(r"R:\KumarLab3\PROJECTS\wesens\Data\Analysis\smith_dl\Synchronization\UG068")
opal_path = UG / "APDM" / "W068_20211022_opal8_lab.csv"
delsys_dir = UG / "delsys_IMU"
outdir = UG / "diagnostic_plots_v2"
outdir.mkdir(exist_ok=True)

MAX_LAG_SECONDS = 2.0
MIN_OVERLAP_FRAC = 0.5
WINDOW_MARGIN_SECONDS = 5 * 60  # search Opal data within +-5 min of the Delsys trial

EASTERN = zoneinfo.ZoneInfo("America/New_York")
UTC = zoneinfo.ZoneInfo("UTC")

leg_map = {
    "Left Lower Leg": "imu_non_tib",
    "Right Lower Leg": "imu_oa_tib",
}

# ------------------------------------------------------------
# Load continuous Opal once (raw int64 microsecond epoch timestamps)
# ------------------------------------------------------------
with open(opal_path, "r") as f:
    row1 = f.readline().rstrip("\n").split(",")

serial_cols = [i for i, v in enumerate(row1) if i > 0 and v.strip() != ""]
blocks = {row1[c + 3].strip(): c for c in serial_cols}

opal_raw = pd.read_csv(opal_path, skiprows=3, header=None, low_memory=False)
opal_us = opal_raw[0].to_numpy(dtype="int64")

if np.any(np.diff(opal_us) <= 0):
    raise ValueError("Opal timestamps are not strictly increasing")


def gyro_resultant(block_start):
    gx = opal_raw[block_start + 3].to_numpy(dtype=float)
    gy = opal_raw[block_start + 4].to_numpy(dtype=float)
    gz = opal_raw[block_start + 5].to_numpy(dtype=float)
    return np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)


opal_gyro = {
    "Left Lower Leg": gyro_resultant(blocks["Left Lower Leg"]),
    "Right Lower Leg": gyro_resultant(blocks["Right Lower Leg"]),
}


def opal_local_str(us):
    return pd.Timestamp(int(us), unit="us", tz="UTC").tz_convert(EASTERN).strftime(
        "%Y-%m-%d %H:%M:%S.%f %Z"
    )


print(f"Opal continuous range: {opal_local_str(opal_us[0])} -> {opal_local_str(opal_us[-1])}")
print(f"Opal samples: {len(opal_us)}")


# ------------------------------------------------------------
# Delsys parsing (dynamic header detection; DST-safe start time)
# ------------------------------------------------------------
def parse_delsys(path):
    with open(path, "r") as f:
        lines = f.readlines()
    ts_line = next(l for l in lines if l.startswith("TIME_STAMP"))
    header_idx = next(i for i, l in enumerate(lines) if l.startswith("SAMPLE\t"))
    naive_start = dt.datetime.strptime(ts_line.split("\t")[1].strip(), "%Y-%m-%d, %H:%M:%S.%f")
    start_eastern = naive_start.replace(tzinfo=EASTERN)
    start_utc_us = int(round(start_eastern.astimezone(UTC).timestamp() * 1e6))

    header_cols = lines[header_idx].rstrip("\n").split("\t")
    n_triples = len(header_cols) // 3
    col_names = [header_cols[t * 3 + 2] for t in range(n_triples)]
    data = pd.read_csv(path, sep="\t", skiprows=header_idx + 1, header=None, dtype=str)

    def get_channel(name):
        idx = col_names.index(name)
        t = data[idx * 3 + 1].astype(float).to_numpy()
        v = data[idx * 3 + 2].astype(float).to_numpy()
        return t, v

    return start_utc_us, get_channel


def estimate_lag(opal_us_win, opal_g_win, delsys_origin_us, t_delsys_s, g_delsys):
    t_cc_s = (opal_us_win - delsys_origin_us) / 1e6
    intervals = np.diff(t_cc_s)
    if len(intervals) < 2 or np.any(intervals <= 0):
        raise ValueError("non-increasing or insufficient Opal samples in window")
    median_dt = np.median(intervals)
    fs_common = 1.0 / median_dt

    a = np.interp(t_cc_s, t_delsys_s, g_delsys, left=np.nan, right=np.nan)
    valid = ~np.isnan(a)
    if valid.sum() < 10:
        raise ValueError("insufficient overlap after interpolation")
    a = a[valid]
    b = opal_g_win[valid]
    t_valid = t_cc_s[valid]

    ac, bc = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(ac) * np.linalg.norm(bc)
    if denom <= 1e-12:
        raise ValueError("no usable gyro variation")

    corr = correlate(ac, bc, mode="full") / denom
    lags = correlation_lags(len(ac), len(bc), mode="full")
    bound_mask = (np.abs(lags / fs_common) <= MAX_LAG_SECONDS) & (
        len(ac) - np.abs(lags) >= len(ac) * MIN_OVERLAP_FRAC
    )
    if not bound_mask.any():
        raise ValueError("no valid lag candidates within bounds/overlap gate")

    candidates = np.flatnonzero(bound_mask)
    best = candidates[np.argmax(corr[candidates])]
    lag_seconds = lags[best] / fs_common
    at_boundary = abs(lags[best]) >= 0.95 * (MAX_LAG_SECONDS * fs_common)

    return {
        "lag_seconds": float(lag_seconds),
        "norm_corr": float(corr[best]),
        "fs_common": float(fs_common),
        "n_overlap": int(len(a)),
        "at_search_boundary": bool(at_boundary),
        "t_cc_s": t_cc_s,       # full windowed Opal time axis (before overlap filtering)
        "b_full": opal_g_win,   # full windowed Opal gyro values (before overlap filtering)
        "t_valid": t_valid,     # original Opal sample times within the overlap (unshifted)
        "a": a,                 # Delsys interpolated onto those Opal sample times
        "b": b,                 # raw Opal values at those same sample times
        "lags": lags,
        "corr": corr,
        "bound_mask": bound_mask,
    }


def overlay(ax, td, gd, to, go, title):
    """Same convention as the notebook: Delsys (blue, left axis) vs Opal (red dashed, right axis)."""
    ax.plot(td, gd, color="tab:blue", label="Delsys")
    ax.set_ylabel("Delsys |Gyro|", color="tab:blue")
    r = ax.twinx()
    r.plot(to, go, "--", color="tab:red", alpha=0.8, label="Opal")
    r.set_ylabel("Opal |Gyro|", color="tab:red")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Seconds relative to Delsys trial start")
    ax.grid(alpha=0.25)
    lines = ax.lines + r.lines
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7)


results = []
delsys_files = sorted(delsys_dir.glob("*.tsv"))
print(f"\nFound {len(delsys_files)} Delsys trial files\n")

for dpath in delsys_files:
    trial_name = dpath.stem
    print(f"=== {trial_name} ===")
    delsys_origin_us, get_channel = parse_delsys(dpath)

    fig, axes = plt.subplots(4, 2, figsize=(16, 16), constrained_layout=True)

    for col_i, (opal_loc, delsys_sensor) in enumerate(leg_map.items()):
        row = {
            "trial": trial_name,
            "leg": opal_loc,
            "delsys_sensor": delsys_sensor,
            "lag_seconds": np.nan,
            "norm_corr": np.nan,
            "n_overlap": 0,
            "at_search_boundary": None,
            "error": "",
        }

        try:
            t_x, gx = get_channel(f"{delsys_sensor}_GYRO_X")
            t_y, gy = get_channel(f"{delsys_sensor}_GYRO_Y")
            t_z, gz = get_channel(f"{delsys_sensor}_GYRO_Z")
            delsys_gyro_res = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
            t_delsys_s = t_x  # seconds relative to trial start

            delsys_start_us = delsys_origin_us + int(round(t_delsys_s[0] * 1e6))
            delsys_end_us = delsys_origin_us + int(round(t_delsys_s[-1] * 1e6))
            margin_us = int(WINDOW_MARGIN_SECONDS * 1e6)
            mask = (opal_us >= delsys_start_us - margin_us) & (opal_us <= delsys_end_us + margin_us)
            if mask.sum() < 10:
                raise ValueError("empty Opal window around this trial")

            opal_us_win = opal_us[mask]
            opal_g_win = opal_gyro[opal_loc][mask]

            out = estimate_lag(opal_us_win, opal_g_win, delsys_origin_us, t_delsys_s, delsys_gyro_res)
            row.update(
                lag_seconds=out["lag_seconds"],
                norm_corr=out["norm_corr"],
                n_overlap=out["n_overlap"],
                at_search_boundary=out["at_search_boundary"],
            )
            print(
                f"  {opal_loc:16s} <-> {delsys_sensor:12s}  "
                f"lag={out['lag_seconds']:+.4f}s  corr={out['norm_corr']:.3f}  "
                f"boundary={out['at_search_boundary']}"
            )

            lag = out["lag_seconds"]
            fs_common = out["fs_common"]
            t_cc_s = out["t_cc_s"]
            b_full = out["b_full"]
            t_valid = out["t_valid"]
            a = out["a"]
            b = out["b"]
            lags = out["lags"]
            corr = out["corr"]
            bound_mask = out["bound_mask"]

            pad = 1.0
            xlim = (t_delsys_s[0] - pad, t_delsys_s[-1] + pad)

            # Panel 1: raw overlay before alignment (both on native/unshifted time axes)
            overlay(
                axes[0, col_i], t_delsys_s, delsys_gyro_res, t_cc_s, b_full,
                f"1. {opal_loc} vs {delsys_sensor} - before alignment",
            )
            axes[0, col_i].set_xlim(*xlim)

            # Panel 2: cross-correlation, restricted to the bounded/valid search region
            ax_cc = axes[1, col_i]
            ax_cc.plot(lags[bound_mask] / fs_common, corr[bound_mask], color="tab:blue", linewidth=1)
            ax_cc.axvline(lag, color="tab:red", linestyle="--", label=f"lag={lag * 1000:.2f} ms")
            ax_cc.set_title(f"2. Cross-correlation: lag = {lag * 1000:.2f} ms", fontsize=9)
            ax_cc.set_xlabel("Lag (s)")
            ax_cc.set_ylabel("Scaled correlation")
            ax_cc.legend(fontsize=7)
            ax_cc.grid(alpha=0.3)

            # Panel 3: Delsys interpolated onto Opal's original timestamps, after alignment
            # (shift Opal's own sample times by +lag so it lands where the
            # Delsys-interpolated-at-those-instants curve says it should)
            overlay(
                axes[2, col_i], t_valid, a, t_valid + lag, b,
                f"3. Delsys interpolated to Opal timestamps, after alignment (corr={out['norm_corr']:.3f})",
            )
            axes[2, col_i].set_xlim(*xlim)

            # Panel 4: final corrected overlay -- raw Delsys vs the raw Opal
            # samples with their timestamps corrected by the found lag
            # (same "+lag" correction convention as Panel 3, and as the
            # notebook's own build_shifted_final_opal: corrected = original + lag)
            shifted_t = t_cc_s + lag
            keep = (shifted_t >= xlim[0]) & (shifted_t <= xlim[1])
            overlay(
                axes[3, col_i], t_delsys_s, delsys_gyro_res, shifted_t[keep], b_full[keep],
                f"4. Original measurements after timestamp correction",
            )
            axes[3, col_i].set_xlim(*xlim)

        except Exception as e:
            row["error"] = str(e)
            print(f"  ERROR {opal_loc} vs {delsys_sensor}: {e}")

        results.append(row)

    fig_path = outdir / f"{trial_name}_diagnostic.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {fig_path.name}\n")

summary = pd.DataFrame(results)
summary_path = outdir / "batch_summary_v2.csv"
summary.to_csv(summary_path, index=False)

print("=== SUMMARY TABLE ===")
print(summary.to_string(index=False))

print("\n=== Per-leg lag consistency across trials ===")
for leg in leg_map:
    sub = summary[(summary["leg"] == leg) & summary["lag_seconds"].notna()]
    if len(sub) > 0:
        print(
            f"{leg}: mean={sub['lag_seconds'].mean():+.4f}s  std={sub['lag_seconds'].std():.4f}s  "
            f"min={sub['lag_seconds'].min():+.4f}s  max={sub['lag_seconds'].max():+.4f}s  "
            f"n={len(sub)}  at_boundary_count={sub['at_search_boundary'].sum()}"
        )

print(f"\nSummary written to: {summary_path}")
