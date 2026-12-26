
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pynwb import NWBHDF5IO
from scipy.signal import welch
from scipy.integrate import trapezoid


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

NWB_FILE = (
    PROJECT_DIR
    / "data/raw/DANDI_000253/dandi000253_excerpt.nwb"
)

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# Derived previously from the NWB recording clock
FS = 1249.9986642329602

ACQUISITION_NAME = "probe_1_lfp"
SERIES_NAME = "probe_1_lfp_window"

# Welch parameters
SEGMENT_SECONDS = 2.0
N_PER_SEGMENT = int(round(FS * SEGMENT_SECONDS))
OVERLAP_RATIO = 0.5
N_OVERLAP = int(N_PER_SEGMENT * OVERLAP_RATIO)

# Frequency bands in Hz
FREQUENCY_BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 80),
    "high_frequency_activity": (80, 180),
    "exploratory_130_180Hz": (130, 180),
}


# Electrode information from NWB metadata
CHANNEL_LABELS = [
    "Ch 0 | VISpm6b",
    "Ch 1 | VISpm6a",
    "Ch 2 | VISpm5",
    "Ch 3 | VISpm5",
    "Ch 4 | VISpm5",
    "Ch 5 | VISpm4",
    "Ch 6 | VISpm2/3",
    "Ch 7 | VISpm2/3",
    "Ch 8 | VISpm2/3",
    "Ch 9 | VISpm1",
]


# ============================================================
# 2. LOAD LFP DATA
# ============================================================

print("\nLoading NWB file...")

with NWBHDF5IO(str(NWB_FILE), "r") as io:
    nwb = io.read()

    acquisition = nwb.acquisition[ACQUISITION_NAME]
    electrical_series = acquisition[ SERIES_NAME ]

    lfp_data = electrical_series.data[:]

    electrode_table = nwb.electrodes.to_dataframe()

    print("NWB file loaded successfully.")

    print("Recording identifier:", nwb.identifier)
    print("Series:", SERIES_NAME)
    print("Original data shape:", lfp_data.shape)


# Convert from volts to microvolts
lfp_uv = np.asarray(lfp_data, dtype=np.float64) * 1e6

n_samples, n_channels = lfp_uv.shape

duration_seconds = n_samples / FS
nyquist_frequency = FS / 2

print("\nRecording information:")
print(f"Sampling frequency: {FS:.6f} Hz")
print(f"Nyquist frequency: {nyquist_frequency:.3f} Hz")
print(f"Number of samples: {n_samples}")
print(f"Number of channels: {n_channels}")
print(f"Duration: {duration_seconds:.2f} seconds")

print("\nWelch parameters:")
print(f"Segment length: {SEGMENT_SECONDS} seconds")
print(f"Samples per segment: {N_PER_SEGMENT}")
print(f"Overlap: {OVERLAP_RATIO * 100:.0f}%")
print(f"Frequency resolution: {FS / N_PER_SEGMENT:.3f} Hz")


# ============================================================
# 3. POWER SPECTRAL DENSITY - WELCH
# ============================================================

print("\nCalculating Power Spectral Density...")

all_psd = []
frequencies = None

for channel in range(n_channels):

    signal = lfp_uv[:, channel]

    freqs, psd = welch(
        signal,
        fs=FS,
        window="hann",
        nperseg=N_PER_SEGMENT,
        noverlap=N_OVERLAP,
        detrend="constant",
        scaling="density",
        average="mean"
    )

    if frequencies is None:
        frequencies = freqs

    all_psd.append(psd)

    print(
        f"Channel {channel}: "
        f"{len(psd)} frequency bins calculated."
    )

all_psd = np.asarray(all_psd)

print("PSD matrix shape:", all_psd.shape)


# ============================================================
# 4. SAVE PSD DATA
# ============================================================

psd_data = {
    "frequency_Hz": frequencies
}

for channel in range(n_channels):
    psd_data[f"channel_{channel}"] = all_psd[channel]

psd_df = pd.DataFrame(psd_data)

psd_output = RESULTS_DIR / "psd_all_channels.csv"
psd_df.to_csv(psd_output, index=False)

print("\nPSD data saved:", psd_output)


# ============================================================
# 5. PLOT PSD - 0 TO 250 Hz
# ============================================================

fig, axes = plt.subplots(
    n_channels,
    1,
    figsize=(14, 20),
    sharex=True
)

for channel, ax in enumerate(axes):

    ax.plot(
        frequencies,
        all_psd[channel],
        linewidth=0.8
    )

    ax.set_ylabel("µV²/Hz")
    ax.set_title(CHANNEL_LABELS[channel], fontsize=9)
    ax.grid(alpha=0.25)

    ax.set_yscale("log")
    ax.set_xlim(0, 250)

axes[-1].set_xlabel("Frequency (Hz)")

fig.suptitle(
    "Power Spectral Density - LFP Channels (0-250 Hz)",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "psd_all_channels_0_250Hz.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 6. PLOT FULL PSD - 0 TO NYQUIST
# ============================================================

fig, axes = plt.subplots(
    n_channels,
    1,
    figsize=(14, 20),
    sharex=True
)

for channel, ax in enumerate(axes):

    ax.plot(
        frequencies,
        all_psd[channel],
        linewidth=0.8
    )

    ax.set_ylabel("µV²/Hz")
    ax.set_title(CHANNEL_LABELS[channel], fontsize=9)
    ax.grid(alpha=0.25)

    ax.set_yscale("log")
    ax.set_xlim(0, nyquist_frequency)

axes[-1].set_xlabel("Frequency (Hz)")

fig.suptitle(
    "Power Spectral Density - Full Frequency Range",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "psd_all_channels_full_range.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 7. FREQUENCY BAND POWER
# ============================================================

print("\nCalculating frequency band power...")

band_results = []

for channel in range(n_channels):

    channel_psd = all_psd[channel]

    row = {
        "channel": channel,
        "channel_label": CHANNEL_LABELS[channel]
    }

    for band_name, (low_freq, high_freq) in FREQUENCY_BANDS.items():

        mask = (
            (frequencies >= low_freq)
            & (frequencies <= high_freq)
        )

        band_freqs = frequencies[mask]
        band_psd = channel_psd[mask]

        if len(band_freqs) < 2:
            band_power = np.nan
        else:
            band_power = trapezoid(
                band_psd,
                x=band_freqs
            )

        row[f"{band_name}_power_uV2"] = band_power

    band_results.append(row)


band_df = pd.DataFrame(band_results)

band_output = RESULTS_DIR / "frequency_band_power.csv"
band_df.to_csv(band_output, index=False)

print("\nFrequency band power:")
print(band_df.to_string(index=False))

print("\nBand power table saved:", band_output)


# ============================================================
# 8. BAND POWER HEATMAP
# ============================================================

band_columns = [
    f"{band}_power_uV2"
    for band in FREQUENCY_BANDS
]

heatmap_data = band_df[band_columns].to_numpy()

fig, ax = plt.subplots(figsize=(12, 7))

im = ax.imshow(
    np.log10(np.maximum(heatmap_data, 1e-12)),
    aspect="auto",
    cmap="viridis"
)

ax.set_xticks(range(len(FREQUENCY_BANDS)))
ax.set_xticklabels(
    list(FREQUENCY_BANDS.keys()),
    rotation=35,
    ha="right"
)

ax.set_yticks(range(n_channels))
ax.set_yticklabels(CHANNEL_LABELS)

ax.set_title(
    "LFP Frequency Band Power Across Channels"
)

ax.set_xlabel("Frequency band")
ax.set_ylabel("Channel")

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("log10 Band Power (µV²)")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "frequency_band_power_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 9. SUMMARY
# ============================================================

print("\n========================================")
print("PSD ANALYSIS COMPLETED")
print("========================================")

print("PSD matrix:", all_psd.shape)
print("Frequency resolution:", FS / N_PER_SEGMENT, "Hz")
print("Maximum frequency:", frequencies[-1], "Hz")

print("\nGenerated files:")

print(psd_output)
print(band_output)

print(
    FIGURES_DIR / "psd_all_channels_0_250Hz.png"
)

print(
    FIGURES_DIR / "psd_all_channels_full_range.png"
)

print(
    FIGURES_DIR / "frequency_band_power_heatmap.png"
)

print("\nAll results saved successfully.")
