
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from pynwb import NWBHDF5IO

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = (
    "data/raw/DANDI_000253/"
    "dandi000253_excerpt.nwb"
)

SERIES_NAME = "probe_1_lfp_window"

OUTPUT_DIR = Path("results")
FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

# Sliding window parameters
WINDOW_SECONDS = 0.100
STEP_SECONDS = 0.050

# Robust outlier threshold
ROBUST_Z_THRESHOLD = 6.0

# ============================================================
# LOAD DATA AND RECOVER SAMPLING FREQUENCY
# ============================================================

print("=" * 70)
print("LFP ARTIFACT DETECTION")
print("=" * 70)

with NWBHDF5IO(DATA_PATH, "r") as io:

    nwb = io.read()

    lfp = nwb.acquisition["probe_1_lfp"]

    es = lfp.electrical_series[SERIES_NAME]

    data = np.asarray(es.data[:], dtype=np.float64)

    start = lfp.electrical_series["probe_1_lfp_start"]
    end = lfp.electrical_series["probe_1_lfp_end"]

    start_ticks = np.asarray(start.timestamps[:])
    end_ticks = np.asarray(end.timestamps[:])

    units = nwb.units.to_dataframe()

    spike_trains = [
        np.asarray(train, dtype=float)
        for train in units["spike_times"]
        if len(train) > 0
    ]

    all_spikes = np.concatenate(spike_trains)

    tick_rate = (
        (end_ticks[-1] - start_ticks[0])
        / (all_spikes.max() - all_spikes.min())
    )

    tick_step = np.median(np.diff(start_ticks))

    fs = tick_rate / tick_step

    electrode_indices = np.asarray(es.electrodes.data[:])

    electrode_ids = (
        nwb.electrodes.id.data[:][electrode_indices]
    )

    electrode_table = nwb.electrodes.to_dataframe()

    selected_electrodes = electrode_table.loc[electrode_ids]

# Convert volts to microvolts
data_uv = (
    data * es.conversion + es.offset
) * 1e6

n_samples, n_channels = data_uv.shape

# ============================================================
# WINDOW PARAMETERS
# ============================================================

window_samples = int(round(WINDOW_SECONDS * fs))
step_samples = int(round(STEP_SECONDS * fs))

if window_samples <= 0 or step_samples <= 0:
    raise ValueError("Invalid window parameters.")

if n_samples < window_samples:
    raise ValueError("Signal is shorter than one analysis window.")

window_starts = np.arange(
    0,
    n_samples - window_samples + 1,
    step_samples
)

print(f"Sampling frequency: {fs:.6f} Hz")
print(f"Signal shape: {data_uv.shape}")
print(f"Window length: {window_samples} samples")
print(f"Step length: {step_samples} samples")
print(f"Number of windows: {len(window_starts)}")

# ============================================================
# CALCULATE WINDOW METRICS
# ============================================================

records = []

for channel in range(n_channels):

    signal = data_uv[:, channel]

    for window_index, start_sample in enumerate(window_starts):

        stop_sample = start_sample + window_samples

        segment = signal[start_sample:stop_sample]

        rms = np.sqrt(np.mean(segment ** 2))
        peak_to_peak = np.ptp(segment)
        max_abs = np.max(np.abs(segment))

        records.append({
            "window_index": window_index,
            "channel": channel,
            "electrode_id": int(electrode_ids[channel]),
            "location": selected_electrodes.iloc[channel]["location"],
            "start_time_s": start_sample / fs,
            "end_time_s": stop_sample / fs,
            "rms_uV": rms,
            "peak_to_peak_uV": peak_to_peak,
            "max_abs_uV": max_abs
        })

metrics = pd.DataFrame(records)

# ============================================================
# ROBUST Z-SCORE
# ============================================================

def robust_zscore(values):

    values = np.asarray(values, dtype=float)

    median = np.median(values)

    mad = np.median(
        np.abs(values - median)
    )

    if mad < 1e-12:
        return np.zeros_like(values)

    return 0.67448975 * (values - median) / mad


# Log transformation reduces right-skew in amplitude metrics
metric_columns = [
    "rms_uV",
    "peak_to_peak_uV",
    "max_abs_uV"
]

for column in metric_columns:

    metrics[f"log_{column}"] = np.log(
        metrics[column].clip(lower=1e-12)
    )

    metrics[f"rz_{column}"] = (
        metrics.groupby("channel")[f"log_{column}"]
        .transform(robust_zscore)
    )

# ============================================================
# FLAG POTENTIAL OUTLIERS
# ============================================================

z_columns = [
    f"rz_{column}" for column in metric_columns
]

metrics["max_robust_z"] = metrics[z_columns].max(axis=1)

metrics["potential_artifact"] = (
    metrics["max_robust_z"] > ROBUST_Z_THRESHOLD
)

# A channel-window is flagged if any metric exceeds threshold
# Negative extreme values are not automatically discarded.
# Flat or low-amplitude segments require separate assessment.

# ============================================================
# CROSS-CHANNEL COINCIDENCE
# ============================================================

coincidence = (
    metrics.groupby("window_index")["potential_artifact"]
    .sum()
    .rename("flagged_channels")
)

metrics = metrics.merge(
    coincidence,
    on="window_index",
    how="left"
)

metrics["multichannel_candidate"] = (
    metrics["flagged_channels"] >= 3
)

# ============================================================
# SAVE RESULTS
# ============================================================

metrics_path = OUTPUT_DIR / "artifact_detection_metrics.csv"

metrics.to_csv(
    metrics_path,
    index=False
)

candidate_path = OUTPUT_DIR / "potential_artifact_candidates.csv"

candidates = metrics[
    metrics["potential_artifact"]
].copy()

candidates.to_csv(
    candidate_path,
    index=False
)

# Per-channel summary
summary = (
    metrics.groupby(["channel", "electrode_id", "location"])
    .agg(
        windows=("window_index", "count"),
        flagged_windows=("potential_artifact", "sum"),
        median_rms_uV=("rms_uV", "median"),
        median_peak_to_peak_uV=("peak_to_peak_uV", "median"),
        max_robust_z=("max_robust_z", "max")
    )
    .reset_index()
)

summary["flagged_percentage"] = (
    100 * summary["flagged_windows"] / summary["windows"]
)

summary_path = OUTPUT_DIR / "artifact_detection_summary.csv"

summary.to_csv(
    summary_path,
    index=False
)

# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("ARTIFACT DETECTION SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\nTotal channel-window observations:", len(metrics))

print(
    "Potential artifact observations:",
    int(metrics["potential_artifact"].sum())
)

print(
    "Unique flagged windows:",
    int(metrics.loc[
        metrics["potential_artifact"],
        "window_index"
    ].nunique())
)

print(
    "Multichannel candidate windows:",
    int(
        metrics.loc[
            metrics["multichannel_candidate"],
            "window_index"
        ].nunique()
    )
)

# ============================================================
# VISUALIZATION 1: RMS OVER TIME
# ============================================================

fig, axes = plt.subplots(
    n_channels,
    1,
    figsize=(15, 17),
    sharex=True
)

for channel in range(n_channels):

    subset = metrics[
        metrics["channel"] == channel
    ]

    axes[channel].plot(
        subset["start_time_s"],
        subset["rms_uV"],
        linewidth=0.8
    )

    flagged = subset[
        subset["potential_artifact"]
    ]

    axes[channel].scatter(
        flagged["start_time_s"],
        flagged["rms_uV"],
        marker="x",
        s=25,
        label="Potential artifact"
    )

    axes[channel].set_ylabel(
        f"Ch {channel}\nRMS µV",
        fontsize=8
    )

    axes[channel].grid(alpha=0.25)

    if not flagged.empty:
        axes[channel].legend(fontsize=7)

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "Sliding RMS and Potential Artifact Candidates",
    fontsize=14
)

plt.tight_layout()

rms_figure = FIGURE_DIR / "artifact_detection_rms.png"

plt.savefig(
    rms_figure,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# VISUALIZATION 2: ROBUST Z-SCORE HEATMAP
# ============================================================

heatmap_data = metrics.pivot(
    index="channel",
    columns="window_index",
    values="max_robust_z"
)

fig, ax = plt.subplots(figsize=(15, 6))

image = ax.imshow(
    heatmap_data.values,
    aspect="auto",
    origin="lower",
    interpolation="nearest",
    extent=[
        metrics["start_time_s"].min(),
        metrics["start_time_s"].max(),
        -0.5,
        n_channels - 0.5
    ]
)

ax.set_yticks(range(n_channels))
ax.set_yticklabels([
    f"Ch {channel} | {selected_electrodes.iloc[channel]['location']}"
    for channel in range(n_channels)
])

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Channel")

ax.set_title(
    "Maximum Robust Z-score Across LFP Channels"
)

colorbar = plt.colorbar(image, ax=ax)
colorbar.set_label("Robust Z-score")

plt.tight_layout()

heatmap_figure = FIGURE_DIR / "artifact_detection_heatmap.png"

plt.savefig(
    heatmap_figure,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("ARTIFACT DETECTION COMPLETED")
print("=" * 70)

print("Saved:")
print(metrics_path)
print(candidate_path)
print(summary_path)
print(rms_figure)
print(heatmap_figure)

print("\nNo signal samples were removed or modified.")
