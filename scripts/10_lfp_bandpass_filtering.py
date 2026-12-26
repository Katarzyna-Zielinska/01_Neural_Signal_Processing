
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pynwb import NWBHDF5IO
from scipy.signal import butter, sosfiltfilt, sosfreqz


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

FILTER_ORDER = 4

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 80),
    "high_gamma": (80, 180)
}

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

# Channels selected for visualization
SELECTED_CHANNELS = [0, 5, 8, 9]

# Time interval displayed in plots
PLOT_START_SECONDS = 10.0
PLOT_DURATION_SECONDS = 5.0


# ============================================================
# 2. LOAD NWB DATA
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
        f"Expected 2D data, received {data.shape}"
    )

if data.shape[1] != len(CHANNEL_IDS):
    raise ValueError(
        "Unexpected number of channels."
    )

if FS / 2 <= max(
    high for low, high in BANDS.values()
):
    raise ValueError(
        "Highest band frequency exceeds Nyquist frequency."
    )

# Convert volts to microvolts
data_uv = data * 1e6

n_samples, n_channels = data_uv.shape

duration = n_samples / FS

time = np.arange(n_samples) / FS

print(f"Data shape: {data_uv.shape}")
print(f"Sampling frequency: {FS:.6f} Hz")
print(f"Duration: {duration:.2f} seconds")
print(f"Number of channels: {n_channels}")


# ============================================================
# 3. FILTER DESIGN
# ============================================================

print("\nDesigning Butterworth filters...")

filters = {}

for band_name, (low_freq, high_freq) in BANDS.items():

    sos = butter(
        FILTER_ORDER,
        [low_freq, high_freq],
        btype="bandpass",
        fs=FS,
        output="sos"
    )

    filters[band_name] = sos

    print(
        f"{band_name}: {low_freq}-{high_freq} Hz"
    )


# ============================================================
# 4. FILTER SIGNALS
# ============================================================

print("\nStarting band-pass filtering...")

filtered_data = {}

for band_name, sos in filters.items():

    print(f"Filtering: {band_name}")

    filtered_band = np.zeros_like(
        data_uv,
        dtype=np.float64
    )

    for channel_idx in range(n_channels):

        filtered_band[:, channel_idx] = sosfiltfilt(
            sos,
            data_uv[:, channel_idx]
        )

    filtered_data[band_name] = filtered_band

print("\nFiltering completed.")


# ============================================================
# 5. SAVE FILTERED DATA
# ============================================================

npz_path = RESULTS_DIR / "filtered_lfp_bands.npz"

np.savez_compressed(
    npz_path,
    time=time,
    fs=FS,
    channel_ids=np.array(CHANNEL_IDS),
    channel_locations=np.array(CHANNEL_LOCATIONS),
    band_names=np.array(list(BANDS.keys())),
    **{
        f"{band_name}_data": values.astype(np.float32)
        for band_name, values in filtered_data.items()
    }
)

print(f"\nFiltered data saved: {npz_path}")


# ============================================================
# 6. CALCULATE FILTERED SIGNAL METRICS
# ============================================================

print("\nCalculating signal metrics...")

records = []

for band_name, band_data in filtered_data.items():

    for channel_idx in range(n_channels):

        signal = band_data[:, channel_idx]

        records.append({
            "band": band_name,
            "low_hz": BANDS[band_name][0],
            "high_hz": BANDS[band_name][1],
            "channel_index": channel_idx,
            "channel_id": CHANNEL_IDS[channel_idx],
            "location": CHANNEL_LOCATIONS[channel_idx],
            "mean_uV": np.mean(signal),
            "std_uV": np.std(signal),
            "rms_uV": np.sqrt(np.mean(signal ** 2)),
            "peak_to_peak_uV": (
                np.max(signal) - np.min(signal)
            ),
            "min_uV": np.min(signal),
            "max_uV": np.max(signal)
        })

metrics_df = pd.DataFrame(records)

metrics_path = (
    RESULTS_DIR / "filtered_lfp_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)

print(f"Signal metrics saved: {metrics_path}")


# ============================================================
# 7. FILTER FREQUENCY RESPONSE
# ============================================================

print("\nGenerating filter frequency response...")

fig, axes = plt.subplots(
    nrows=6,
    ncols=1,
    figsize=(12, 16),
    sharex=True
)

for ax, (band_name, sos) in zip(
    axes,
    filters.items()
):

    frequencies, response = sosfreqz(
        sos,
        worN=8192,
        fs=FS
    )

    magnitude_db = 20 * np.log10(
        np.maximum(np.abs(response), 1e-12)
    )

    ax.plot(
        frequencies,
        magnitude_db,
        linewidth=1.2
    )

    ax.axvspan(
        BANDS[band_name][0],
        BANDS[band_name][1],
        alpha=0.15
    )

    ax.set_xlim(0, 200)
    ax.set_ylim(-100, 5)

    ax.set_ylabel("Gain (dB)")
    ax.set_title(
        f"{band_name.replace('_', ' ').title()} "
        f"({BANDS[band_name][0]}-{BANDS[band_name][1]} Hz)"
    )

    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Frequency (Hz)")

fig.suptitle(
    "Butterworth Band-Pass Filter Frequency Responses",
    fontsize=15
)

plt.tight_layout()

response_path = (
    FIGURES_DIR / "filter_frequency_responses.png"
)

plt.savefig(
    response_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Filter response figure saved: {response_path}")


# ============================================================
# 8. PLOT FILTERED SIGNALS
# ============================================================

print("\nGenerating filtered signal plots...")

start_idx = int(
    PLOT_START_SECONDS * FS
)

end_idx = int(
    (PLOT_START_SECONDS + PLOT_DURATION_SECONDS) * FS
)

if end_idx > n_samples:
    raise ValueError(
        "Selected plot interval exceeds recording duration."
    )

time_segment = time[start_idx:end_idx]

fig, axes = plt.subplots(
    nrows=len(BANDS),
    ncols=len(SELECTED_CHANNELS),
    figsize=(18, 17),
    sharex=True
)

for row_idx, (band_name, band_data) in enumerate(
    filtered_data.items()
):

    for col_idx, channel_idx in enumerate(
        SELECTED_CHANNELS
    ):

        ax = axes[row_idx, col_idx]

        signal_segment = band_data[
            start_idx:end_idx,
            channel_idx
        ]

        ax.plot(
            time_segment,
            signal_segment,
            linewidth=0.65
        )

        ax.set_title(
            f"Ch {channel_idx} | "
            f"{CHANNEL_LOCATIONS[channel_idx]}"
        )

        ax.set_ylabel(
            f"{band_name.replace('_', ' ').title()}\n(µV)"
        )

        ax.grid(alpha=0.25)

        if row_idx == len(BANDS) - 1:
            ax.set_xlabel("Time (seconds)")

fig.suptitle(
    "Band-Pass Filtered LFP Signals",
    fontsize=16
)

plt.tight_layout()

traces_path = (
    FIGURES_DIR / "filtered_lfp_selected_channels.png"
)

plt.savefig(
    traces_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Filtered signal figure saved: {traces_path}")


# ============================================================
# 9. RMS COMPARISON ACROSS BANDS
# ============================================================

print("\nGenerating RMS comparison...")

rms_matrix = (
    metrics_df.pivot(
        index="channel_index",
        columns="band",
        values="rms_uV"
    )
    .reindex(columns=list(BANDS.keys()))
)

fig, ax = plt.subplots(
    figsize=(12, 7)
)

rms_matrix.plot(
    kind="bar",
    ax=ax,
    width=0.8
)

ax.set_title(
    "RMS of Band-Pass Filtered LFP Signals"
)

ax.set_xlabel("Channel")
ax.set_ylabel("RMS amplitude (µV)")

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

rms_path = (
    FIGURES_DIR / "filtered_lfp_rms_comparison.png"
)

plt.savefig(
    rms_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"RMS comparison saved: {rms_path}")


# ============================================================
# 10. FINAL REPORT
# ============================================================

print("\n============================================")
print("LFP BAND-PASS FILTERING COMPLETED")
print("============================================")

print(f"Channels processed: {n_channels}")
print(f"Duration: {duration:.2f} seconds")
print(f"Filter order: {FILTER_ORDER}")
print("Filtering method: zero-phase SOS filtering")

print("\nProcessed frequency bands:")

for band_name, (low_freq, high_freq) in BANDS.items():

    print(
        f"- {band_name}: {low_freq}-{high_freq} Hz"
    )

print("\nGenerated files:")

print("- results/filtered_lfp_bands.npz")
print("- results/filtered_lfp_metrics.csv")

print("- results/figures/filter_frequency_responses.png")
print("- results/figures/filtered_lfp_selected_channels.png")
print("- results/figures/filtered_lfp_rms_comparison.png")

print("\n============================================")
