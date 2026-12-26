
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import hilbert


# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================

PROJECT_DIR = Path(
    "/mnt/e/Neuroinformatics/P1_Neural_Signal_Processing"
)

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

INPUT_PATH = RESULTS_DIR / "filtered_lfp_bands.npz"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

BANDS = [
    "delta",
    "theta",
    "alpha",
    "beta",
    "gamma",
    "high_gamma"
]

BAND_LIMITS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 80),
    "high_gamma": (80, 180)
}

SELECTED_CHANNELS = [0, 5, 8, 9]

PLOT_START_SECONDS = 10.0
PLOT_DURATION_SECONDS = 5.0

# Exclude signal edges from descriptive instantaneous
# frequency statistics.
EDGE_EXCLUSION_SECONDS = 2.0

# Heuristic amplitude threshold used only for the
# descriptive instantaneous-frequency statistics.
# It is not applied to the saved signals.
AMPLITUDE_PERCENTILE_THRESHOLD = 20


# ============================================================
# 2. LOAD FILTERED DATA
# ============================================================

print("Loading filtered LFP data...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_PATH}"
    )

with np.load(INPUT_PATH, allow_pickle=False) as npz:

    time = npz["time"].astype(np.float64)
    fs = float(npz["fs"])

    channel_ids = npz["channel_ids"].astype(int)
    channel_locations = npz["channel_locations"].astype(str)

    filtered_data = {
        band: npz[f"{band}_data"].astype(np.float64)
        for band in BANDS
    }

n_samples = len(time)
n_channels = len(channel_ids)

duration = n_samples / fs

print("Data loaded successfully.")
print(f"Sampling frequency: {fs:.6f} Hz")
print(f"Duration: {duration:.2f} seconds")
print(f"Channels: {n_channels}")
print(f"Bands: {len(BANDS)}")


# ============================================================
# 3. VALIDATE INPUT DATA
# ============================================================

for band in BANDS:

    expected_shape = (n_samples, n_channels)

    if filtered_data[band].shape != expected_shape:
        raise ValueError(
            f"Unexpected shape in {band}: "
            f"{filtered_data[band].shape}"
        )

    if not np.all(np.isfinite(filtered_data[band])):
        raise ValueError(
            f"Non-finite values detected in {band}."
        )

if len(SELECTED_CHANNELS) == 0:
    raise ValueError("No channels selected for plotting.")

if max(SELECTED_CHANNELS) >= n_channels:
    raise ValueError("Selected channel index is invalid.")


# ============================================================
# 4. HILBERT TRANSFORM
# ============================================================

print("\nStarting Hilbert transform analysis...")

amplitude_results = {}
phase_results = {}
frequency_results = {}

metrics_records = []

for band in BANDS:

    print(f"Processing band: {band}")

    band_data = filtered_data[band]

    # Analytic signal along the time axis
    analytic_signal = hilbert(
        band_data,
        axis=0
    )

    # Instantaneous amplitude / envelope
    amplitude = np.abs(analytic_signal)

    # Instantaneous phase
    phase = np.angle(analytic_signal)

    # Unwrapped phase
    unwrapped_phase = np.unwrap(
        phase,
        axis=0
    )

    # Instantaneous frequency
    instantaneous_frequency = (
        np.gradient(
            unwrapped_phase,
            axis=0
        )
        * fs
        / (2 * np.pi)
    )

    amplitude_results[band] = amplitude
    phase_results[band] = phase
    frequency_results[band] = instantaneous_frequency

    print(
        f"  Amplitude shape: {amplitude.shape}"
    )

    print(
        f"  Phase shape: {phase.shape}"
    )

    print(
        f"  Frequency shape: {instantaneous_frequency.shape}"
    )

    # ========================================================
    # 5. CHANNEL METRICS
    # ========================================================

    for channel_idx in range(n_channels):

        channel_amplitude = amplitude[:, channel_idx]

        channel_frequency = (
            instantaneous_frequency[:, channel_idx]
        )

        # Exclude edges for descriptive statistics
        edge_samples = int(
            EDGE_EXCLUSION_SECONDS * fs
        )

        if 2 * edge_samples >= n_samples:
            raise ValueError(
                "Edge exclusion is too large."
            )

        central_amplitude = channel_amplitude[
            edge_samples:-edge_samples
        ]

        central_frequency = channel_frequency[
            edge_samples:-edge_samples
        ]

        # Relative amplitude threshold:
        # used only to describe instantaneous frequency.
        amplitude_threshold = np.percentile(
            central_amplitude,
            AMPLITUDE_PERCENTILE_THRESHOLD
        )

        valid_frequency = central_frequency[
            central_amplitude > amplitude_threshold
        ]

        valid_frequency = valid_frequency[
            np.isfinite(valid_frequency)
        ]

        metrics_records.append({

            "band": band,

            "low_hz": BAND_LIMITS[band][0],

            "high_hz": BAND_LIMITS[band][1],

            "channel_index": channel_idx,

            "channel_id": channel_ids[channel_idx],

            "location": channel_locations[channel_idx],

            "mean_amplitude_uV": np.mean(
                central_amplitude
            ),

            "median_amplitude_uV": np.median(
                central_amplitude
            ),

            "std_amplitude_uV": np.std(
                central_amplitude
            ),

            "rms_amplitude_uV": np.sqrt(
                np.mean(central_amplitude ** 2)
            ),

            "max_amplitude_uV": np.max(
                central_amplitude
            ),

            "amplitude_threshold_uV": amplitude_threshold,

            "instantaneous_frequency_median_hz": (
                np.median(valid_frequency)
                if len(valid_frequency) > 0
                else np.nan
            ),

            "instantaneous_frequency_q05_hz": (
                np.percentile(valid_frequency, 5)
                if len(valid_frequency) > 0
                else np.nan
            ),

            "instantaneous_frequency_q95_hz": (
                np.percentile(valid_frequency, 95)
                if len(valid_frequency) > 0
                else np.nan
            ),

            "frequency_samples_used": len(
                valid_frequency
            )

        })


print("\nHilbert analysis completed.")


# ============================================================
# 6. SAVE NUMERICAL RESULTS
# ============================================================

print("\nSaving numerical results...")

npz_path = RESULTS_DIR / "hilbert_results.npz"

save_dict = {
    "time": time,
    "fs": fs,
    "channel_ids": channel_ids,
    "channel_locations": channel_locations
}

for band in BANDS:

    save_dict[f"{band}_amplitude"] = (
        amplitude_results[band].astype(np.float32)
    )

    save_dict[f"{band}_phase"] = (
        phase_results[band].astype(np.float32)
    )

    save_dict[f"{band}_frequency"] = (
        frequency_results[band].astype(np.float32)
    )

np.savez_compressed(
    npz_path,
    **save_dict
)

print(f"Hilbert results saved: {npz_path}")


# ============================================================
# 7. SAVE METRICS CSV
# ============================================================

metrics_df = pd.DataFrame(metrics_records)

metrics_path = (
    RESULTS_DIR / "hilbert_channel_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)

print(f"Metrics saved: {metrics_path}")


# ============================================================
# 8. PLOT INSTANTANEOUS AMPLITUDE
# ============================================================

print("\nGenerating amplitude envelope plots...")

start_idx = int(
    PLOT_START_SECONDS * fs
)

end_idx = int(
    (PLOT_START_SECONDS + PLOT_DURATION_SECONDS) * fs
)

if end_idx > n_samples:
    raise ValueError(
        "Plot interval exceeds recording duration."
    )

time_segment = time[start_idx:end_idx]

fig, axes = plt.subplots(
    nrows=len(BANDS),
    ncols=len(SELECTED_CHANNELS),
    figsize=(18, 17),
    sharex=True
)

for row_idx, band in enumerate(BANDS):

    for col_idx, channel_idx in enumerate(
        SELECTED_CHANNELS
    ):

        ax = axes[row_idx, col_idx]

        envelope = amplitude_results[band][
            start_idx:end_idx,
            channel_idx
        ]

        ax.plot(
            time_segment,
            envelope,
            linewidth=0.8
        )

        ax.set_title(
            f"Ch {channel_idx} | "
            f"{channel_locations[channel_idx]}"
        )

        ax.set_ylabel(
            f"{band.replace('_', ' ').title()}\n(µV)"
        )

        ax.grid(alpha=0.25)

        if row_idx == len(BANDS) - 1:
            ax.set_xlabel("Time (seconds)")

fig.suptitle(
    "Hilbert Instantaneous Amplitude (Envelope)",
    fontsize=16
)

plt.tight_layout()

amplitude_path = (
    FIGURES_DIR / "hilbert_amplitude_envelopes.png"
)

plt.savefig(
    amplitude_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Amplitude figure saved: {amplitude_path}")


# ============================================================
# 9. PLOT INSTANTANEOUS PHASE
# ============================================================

print("\nGenerating instantaneous phase plots...")

fig, axes = plt.subplots(
    nrows=len(BANDS),
    ncols=len(SELECTED_CHANNELS),
    figsize=(18, 17),
    sharex=True
)

for row_idx, band in enumerate(BANDS):

    for col_idx, channel_idx in enumerate(
        SELECTED_CHANNELS
    ):

        ax = axes[row_idx, col_idx]

        phase_segment = phase_results[band][
            start_idx:end_idx,
            channel_idx
        ]

        ax.plot(
            time_segment,
            phase_segment,
            linewidth=0.65
        )

        ax.set_ylim(-np.pi, np.pi)

        ax.set_yticks([
            -np.pi,
            0,
            np.pi
        ])

        ax.set_yticklabels([
            "-π",
            "0",
            "π"
        ])

        ax.set_title(
            f"Ch {channel_idx} | "
            f"{channel_locations[channel_idx]}"
        )

        ax.set_ylabel(
            f"{band.replace('_', ' ').title()}\nPhase"
        )

        ax.grid(alpha=0.25)

        if row_idx == len(BANDS) - 1:
            ax.set_xlabel("Time (seconds)")

fig.suptitle(
    "Hilbert Instantaneous Phase",
    fontsize=16
)

plt.tight_layout()

phase_path = (
    FIGURES_DIR / "hilbert_instantaneous_phase.png"
)

plt.savefig(
    phase_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Phase figure saved: {phase_path}")


# ============================================================
# 10. PLOT INSTANTANEOUS FREQUENCY
# ============================================================

print("\nGenerating instantaneous frequency plots...")

fig, axes = plt.subplots(
    nrows=len(BANDS),
    ncols=len(SELECTED_CHANNELS),
    figsize=(18, 17),
    sharex=True
)

for row_idx, band in enumerate(BANDS):

    low_freq, high_freq = BAND_LIMITS[band]

    for col_idx, channel_idx in enumerate(
        SELECTED_CHANNELS
    ):

        ax = axes[row_idx, col_idx]

        frequency_segment = frequency_results[band][
            start_idx:end_idx,
            channel_idx
        ]

        ax.plot(
            time_segment,
            frequency_segment,
            linewidth=0.55
        )

        finite_values = frequency_segment[
            np.isfinite(frequency_segment)
        ]

        if len(finite_values) > 0:

            lower = np.percentile(
                finite_values,
                1
            )

            upper = np.percentile(
                finite_values,
                99
            )

            if upper > lower:
                ax.set_ylim(lower, upper)

        ax.axhline(
            low_freq,
            linestyle="--",
            alpha=0.5
        )

        ax.axhline(
            high_freq,
            linestyle="--",
            alpha=0.5
        )

        ax.set_title(
            f"Ch {channel_idx} | "
            f"{channel_locations[channel_idx]}"
        )

        ax.set_ylabel(
            f"{band.replace('_', ' ').title()}\nHz"
        )

        ax.grid(alpha=0.25)

        if row_idx == len(BANDS) - 1:
            ax.set_xlabel("Time (seconds)")

fig.suptitle(
    "Hilbert Instantaneous Frequency",
    fontsize=16
)

plt.tight_layout()

frequency_path = (
    FIGURES_DIR / "hilbert_instantaneous_frequency.png"
)

plt.savefig(
    frequency_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Frequency figure saved: {frequency_path}")


# ============================================================
# 11. PLOT MEAN AMPLITUDE BY CHANNEL
# ============================================================

print("\nGenerating amplitude comparison...")

amplitude_matrix = metrics_df.pivot(
    index="channel_index",
    columns="band",
    values="mean_amplitude_uV"
)

amplitude_matrix = amplitude_matrix.reindex(
    columns=BANDS
)

fig, ax = plt.subplots(
    figsize=(12, 7)
)

amplitude_matrix.plot(
    kind="bar",
    ax=ax,
    width=0.8
)

ax.set_title(
    "Mean Hilbert Amplitude Across Channels"
)

ax.set_xlabel("Channel")
ax.set_ylabel("Mean amplitude (µV)")

ax.set_xticks(
    np.arange(n_channels)
)

ax.set_xticklabels(
    [f"Ch {i}" for i in range(n_channels)],
    rotation=0
)

ax.grid(
    axis="y",
    alpha=0.3
)

ax.legend(
    title="Frequency band"
)

plt.tight_layout()

comparison_path = (
    FIGURES_DIR / "hilbert_amplitude_comparison.png"
)

plt.savefig(
    comparison_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Amplitude comparison saved: {comparison_path}")


# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n============================================")
print("HILBERT TRANSFORM ANALYSIS COMPLETED")
print("============================================")

print(f"Channels processed: {n_channels}")
print(f"Bands processed: {len(BANDS)}")
print(f"Sampling frequency: {fs:.6f} Hz")
print(f"Recording duration: {duration:.2f} seconds")

print("\nGenerated files:")

print("- results/hilbert_results.npz")
print("- results/hilbert_channel_metrics.csv")

print("- results/figures/hilbert_amplitude_envelopes.png")
print("- results/figures/hilbert_instantaneous_phase.png")
print("- results/figures/hilbert_instantaneous_frequency.png")
print("- results/figures/hilbert_amplitude_comparison.png")

print("\n============================================")
