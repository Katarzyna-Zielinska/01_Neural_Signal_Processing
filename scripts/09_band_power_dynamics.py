
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pynwb import NWBHDF5IO
from scipy.signal import welch


# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================

PROJECT_DIR = Path(
    "/mnt/e/Neuroinformatics/P1_Neural_Signal_Processing"
)

NWB_PATH = (
    PROJECT_DIR
    / "data/raw/DANDI_000253/dandi000253_excerpt.nwb"
)

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


ACQUISITION_NAME = "probe_1_lfp"
SERIES_NAME = "probe_1_lfp_window"

FS = 1249.9986642329602

WINDOW_SECONDS = 4.0
STEP_SECONDS = 2.0

N_PER_SEG = 4096
N_OVERLAP = 2048

CHANNEL_IDS = [
    1234, 1242, 1250, 1258, 1266,
    1274, 1282, 1290, 1298, 1306
]

CHANNEL_LOCATIONS = [
    "VISpm6b",
    "VISpm6a",
    "VISpm5",
    "VISpm5",
    "VISpm5",
    "VISpm4",
    "VISpm2/3",
    "VISpm2/3",
    "VISpm2/3",
    "VISpm1"
]

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 80),
    "high_gamma": (80, 180)
}

TOTAL_RANGE = (1, 180)


# ============================================================
# 2. PSD INTEGRATION FUNCTION
# ============================================================

def integrate_psd_band(frequencies, psd, low_freq, high_freq):

    if low_freq < frequencies[0]:
        raise ValueError(
            f"Lower boundary {low_freq} Hz is outside PSD range."
        )

    if high_freq > frequencies[-1]:
        raise ValueError(
            f"Upper boundary {high_freq} Hz is outside PSD range."
        )

    internal_mask = (
        (frequencies > low_freq) &
        (frequencies < high_freq)
    )

    internal_freqs = frequencies[internal_mask]
    internal_psd = psd[internal_mask]

    low_psd = np.interp(
        low_freq,
        frequencies,
        psd
    )

    high_psd = np.interp(
        high_freq,
        frequencies,
        psd
    )

    integration_freqs = np.concatenate([
        [low_freq],
        internal_freqs,
        [high_freq]
    ])

    integration_psd = np.concatenate([
        [low_psd],
        internal_psd,
        [high_psd]
    ])

    return np.trapezoid(
        integration_psd,
        integration_freqs
    )


# ============================================================
# 3. LOAD NWB DATA
# ============================================================

print("Loading NWB recording...")

with NWBHDF5IO(str(NWB_PATH), "r") as io:

    nwb = io.read()

    lfp_container = nwb.acquisition[ACQUISITION_NAME]

    lfp_series = (
        lfp_container.electrical_series[SERIES_NAME]
    )

    data = np.asarray(
        lfp_series.data[:],
        dtype=np.float64
    )

print("Data loaded successfully.")

if data.ndim != 2:
    raise ValueError(
        f"Expected 2D data, received shape: {data.shape}"
    )

if data.shape[1] != len(CHANNEL_IDS):
    raise ValueError(
        f"Unexpected number of channels: {data.shape[1]}"
    )

# Convert volts to microvolts
data_uv = data * 1e6

n_samples, n_channels = data_uv.shape

duration = n_samples / FS

print(f"Shape: {data_uv.shape}")
print(f"Sampling frequency: {FS:.6f} Hz")
print(f"Duration: {duration:.2f} seconds")
print(f"Channels: {n_channels}")


# ============================================================
# 4. DEFINE TIME WINDOWS
# ============================================================

window_samples = int(round(WINDOW_SECONDS * FS))
step_samples = int(round(STEP_SECONDS * FS))

starts = np.arange(
    0,
    n_samples - window_samples + 1,
    step_samples
)

print(f"Window length: {WINDOW_SECONDS} seconds")
print(f"Step: {STEP_SECONDS} seconds")
print(f"Number of windows: {len(starts)}")


# ============================================================
# 5. FREQUENCY DOMAIN ANALYSIS
# ============================================================

records = []

print("\nStarting corrected band power analysis...")

for channel_idx in range(n_channels):

    print(f"Processing channel {channel_idx}...")

    channel_signal = data_uv[:, channel_idx]

    for window_idx, start in enumerate(starts):

        end = start + window_samples

        segment = channel_signal[start:end]

        frequencies, psd = welch(
            segment,
            fs=FS,
            window="hann",
            nperseg=N_PER_SEG,
            noverlap=N_OVERLAP,
            detrend="constant",
            scaling="density",
            average="mean"
        )

        total_power = integrate_psd_band(
            frequencies,
            psd,
            TOTAL_RANGE[0],
            TOTAL_RANGE[1]
        )

        window_start_s = start / FS
        window_end_s = end / FS

        window_center_s = (
            window_start_s + window_end_s
        ) / 2

        band_powers = {}

        for band_name, (low_freq, high_freq) in BANDS.items():

            band_power = integrate_psd_band(
                frequencies,
                psd,
                low_freq,
                high_freq
            )

            band_powers[band_name] = band_power

        for band_name, (low_freq, high_freq) in BANDS.items():

            band_power = band_powers[band_name]

            if total_power > 0:
                relative_power = (
                    band_power / total_power
                ) * 100
            else:
                relative_power = np.nan

            records.append({
                "window_index": window_idx,
                "window_start_s": window_start_s,
                "window_end_s": window_end_s,
                "window_center_s": window_center_s,
                "channel_index": channel_idx,
                "channel_id": CHANNEL_IDS[channel_idx],
                "location": CHANNEL_LOCATIONS[channel_idx],
                "band": band_name,
                "low_hz": low_freq,
                "high_hz": high_freq,
                "absolute_power_uV2": band_power,
                "total_power_uV2": total_power,
                "relative_power_pct": relative_power
            })


# ============================================================
# 6. SAVE RESULTS
# ============================================================

df = pd.DataFrame(records)

csv_path = (
    RESULTS_DIR / "band_power_dynamics.csv"
)

df.to_csv(csv_path, index=False)

print(f"\nResults saved: {csv_path}")


# ============================================================
# 7. SUMMARY STATISTICS
# ============================================================

summary = (
    df.groupby(
        [
            "channel_index",
            "channel_id",
            "location",
            "band"
        ],
        as_index=False
    )
    .agg(
        mean_absolute_power_uV2=(
            "absolute_power_uV2", "mean"
        ),
        std_absolute_power_uV2=(
            "absolute_power_uV2", "std"
        ),
        mean_relative_power_pct=(
            "relative_power_pct", "mean"
        ),
        std_relative_power_pct=(
            "relative_power_pct", "std"
        )
    )
)

summary_path = (
    RESULTS_DIR / "band_power_summary.csv"
)

summary.to_csv(summary_path, index=False)

print(f"Summary saved: {summary_path}")


# ============================================================
# 8. VALIDATE RELATIVE POWER
# ============================================================

relative_sums = (
    df.groupby(
        ["channel_index", "window_index"]
    )["relative_power_pct"]
    .sum()
)

max_deviation = np.max(
    np.abs(relative_sums.to_numpy() - 100)
)

print("\nRelative power validation:")
print(f"Minimum sum: {relative_sums.min():.10f}%")
print(f"Maximum sum: {relative_sums.max():.10f}%")
print(f"Maximum deviation from 100%: {max_deviation:.12f}%")

if max_deviation > 1e-8:
    print("WARNING: Relative power does not sum to 100%.")
else:
    print("PASS: Relative power sums to 100%.")


# ============================================================
# 9. PREPARE MATRICES FOR HEATMAPS
# ============================================================

band_names = list(BANDS.keys())

time_centers = (
    df[df["channel_index"] == 0]
    .sort_values("window_index")[
        "window_center_s"
    ]
    .unique()
)

absolute_matrices = {}
relative_matrices = {}

for band_name in band_names:

    band_df = df[df["band"] == band_name]

    absolute_matrix = (
        band_df.pivot(
            index="channel_index",
            columns="window_index",
            values="absolute_power_uV2"
        )
        .sort_index()
        .to_numpy()
    )

    relative_matrix = (
        band_df.pivot(
            index="channel_index",
            columns="window_index",
            values="relative_power_pct"
        )
        .sort_index()
        .to_numpy()
    )

    absolute_matrices[band_name] = absolute_matrix
    relative_matrices[band_name] = relative_matrix


# ============================================================
# 10. ABSOLUTE BAND POWER HEATMAP
# ============================================================

fig, axes = plt.subplots(
    nrows=6,
    ncols=1,
    figsize=(15, 17),
    sharex=True
)

channel_positions = np.arange(n_channels)

for ax, band_name in zip(axes, band_names):

    matrix = absolute_matrices[band_name]

    matrix_db = 10 * np.log10(
        np.maximum(matrix, 1e-12)
    )

    mesh = ax.pcolormesh(
        time_centers,
        channel_positions,
        matrix_db,
        shading="nearest",
        cmap="viridis"
    )

    ax.set_ylabel("Channel")
    ax.set_yticks(channel_positions)
    ax.set_yticklabels(channel_positions)

    ax.set_title(
        f"{band_name.replace('_', ' ').title()} power"
    )

    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Power (dB re 1 µV²)")

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "Time-Resolved Absolute Band Power",
    fontsize=15,
    y=1.002
)

plt.tight_layout()

absolute_fig_path = (
    FIGURES_DIR / "band_power_absolute_heatmap.png"
)

plt.savefig(
    absolute_fig_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Absolute power heatmap saved: {absolute_fig_path}"
)


# ============================================================
# 11. RELATIVE BAND POWER HEATMAP
# ============================================================

fig, axes = plt.subplots(
    nrows=6,
    ncols=1,
    figsize=(15, 17),
    sharex=True
)

for ax, band_name in zip(axes, band_names):

    matrix = relative_matrices[band_name]

    mesh = ax.pcolormesh(
        time_centers,
        channel_positions,
        matrix,
        shading="nearest",
        cmap="viridis",
        vmin=0,
        vmax=100
    )

    ax.set_ylabel("Channel")
    ax.set_yticks(channel_positions)
    ax.set_yticklabels(channel_positions)

    ax.set_title(
        f"{band_name.replace('_', ' ').title()} relative power"
    )

    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Relative power (%)")

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "Time-Resolved Relative Band Power",
    fontsize=15,
    y=1.002
)

plt.tight_layout()

relative_fig_path = (
    FIGURES_DIR / "band_power_relative_heatmap.png"
)

plt.savefig(
    relative_fig_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Relative power heatmap saved: {relative_fig_path}"
)


# ============================================================
# 12. CHANNEL PROFILES
# ============================================================

fig, axes = plt.subplots(
    nrows=3,
    ncols=2,
    figsize=(15, 12)
)

axes = axes.flatten()

for ax, band_name in zip(axes, band_names):

    band_df = df[df["band"] == band_name]

    for channel_idx in range(n_channels):

        channel_df = (
            band_df[
                band_df["channel_index"] == channel_idx
            ]
            .sort_values("window_index")
        )

        ax.plot(
            channel_df["window_center_s"],
            channel_df["relative_power_pct"],
            label=f"Ch {channel_idx}",
            linewidth=1
        )

    ax.set_title(
        f"{band_name.replace('_', ' ').title()}"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Relative power (%)")
    ax.grid(alpha=0.25)

axes[0].legend(
    loc="upper right",
    fontsize=7,
    ncol=2
)

fig.suptitle(
    "Relative Band Power Dynamics Across Channels",
    fontsize=15
)

plt.tight_layout()

profiles_path = (
    FIGURES_DIR / "band_power_channel_profiles.png"
)

plt.savefig(
    profiles_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Channel profiles saved: {profiles_path}")


# ============================================================
# 13. FINAL REPORT
# ============================================================

print("\n============================================")
print("CORRECTED BAND POWER ANALYSIS COMPLETED")
print("============================================")

print(f"Processed channels: {n_channels}")
print(f"Time windows: {len(starts)}")
print(f"Window duration: {WINDOW_SECONDS} s")
print(f"Window step: {STEP_SECONDS} s")

print("\nGenerated files:")
print("- band_power_dynamics.csv")
print("- band_power_summary.csv")
print("- band_power_absolute_heatmap.png")
print("- band_power_relative_heatmap.png")
print("- band_power_channel_profiles.png")
