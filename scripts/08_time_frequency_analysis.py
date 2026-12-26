
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from pynwb import NWBHDF5IO
from scipy.signal import spectrogram

from mne.time_frequency import tfr_array_morlet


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

FS = 1249.9986642329602

ACQUISITION_NAME = "probe_1_lfp"
SERIES_NAME = "probe_1_lfp_window"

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
# 2. LOAD RAW LFP DATA
# ============================================================

print("\nLoading NWB recording...")

with NWBHDF5IO(str(NWB_FILE), "r") as io:

    nwb = io.read()

    electrical_series = (
        nwb.acquisition[ACQUISITION_NAME][SERIES_NAME]
    )

    lfp_data = electrical_series.data[:]

    lfp_uv = np.asarray(
        lfp_data,
        dtype=np.float64
    ) * 1e6

print("Data loaded successfully.")
print("Shape:", lfp_uv.shape)

n_samples, n_channels = lfp_uv.shape
duration = n_samples / FS

print(f"Sampling frequency: {FS:.6f} Hz")
print(f"Duration: {duration:.2f} seconds")
print(f"Channels: {n_channels}")


# ============================================================
# 3. STFT PARAMETERS
# ============================================================

print("\nStarting STFT analysis...")

N_PER_SEGMENT = 1024
N_OVERLAP = 768

stft_results = []

for channel in range(n_channels):

    signal = lfp_uv[:, channel]

    freqs, times, power = spectrogram(
        signal,
        fs=FS,
        window="hann",
        nperseg=N_PER_SEGMENT,
        noverlap=N_OVERLAP,
        detrend="constant",
        scaling="density",
        mode="psd"
    )

    stft_results.append(power)

    print(
        f"Channel {channel}: "
        f"{power.shape[0]} frequency bins, "
        f"{power.shape[1]} time bins"
    )

stft_results = np.asarray(stft_results)

# Retain 1-200 Hz
freq_mask = (
    (freqs >= 1)
    & (freqs <= 200)
)

stft_freqs = freqs[freq_mask]
stft_power = stft_results[:, freq_mask, :]

print("STFT matrix:", stft_power.shape)


# ============================================================
# 4. SAVE STFT RESULTS
# ============================================================

np.savez_compressed(
    RESULTS_DIR / "stft_results.npz",
    frequencies=stft_freqs,
    times=times,
    power=stft_power
)

print("STFT results saved.")


# ============================================================
# 5. STFT SPECTROGRAM - ALL CHANNELS
# ============================================================

fig, axes = plt.subplots(
    n_channels,
    1,
    figsize=(15, 22),
    sharex=True,
    sharey=True
)

for channel, ax in enumerate(axes):

    power_db = 10 * np.log10(
        np.maximum(
            stft_power[channel],
            1e-20
        )
    )

    mesh = ax.pcolormesh(
        times,
        stft_freqs,
        power_db,
        shading="auto",
        cmap="viridis"
    )

    ax.set_ylim(1, 200)
    ax.set_ylabel("Hz")
    ax.set_title(CHANNEL_LABELS[channel], fontsize=9)

    fig.colorbar(
        mesh,
        ax=ax,
        label="Power (dB re 1 µV²/Hz)"
    )

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "LFP Time-Frequency Analysis - STFT",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "stft_all_channels.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 6. MORLET WAVELET PARAMETERS
# ============================================================

print("\nStarting Morlet wavelet analysis...")

MORLET_FREQUENCIES = np.geomspace(
    2,
    200,
    40
)

N_CYCLES = 6

DECIM = 5

print("Number of frequencies:", len(MORLET_FREQUENCIES))
print("Frequency range:", MORLET_FREQUENCIES[0],
      "-", MORLET_FREQUENCIES[-1], "Hz")
print("Number of cycles:", N_CYCLES)
print("Temporal decimation:", DECIM)


# ============================================================
# 7. COMPUTE MORLET POWER
# ============================================================

# MNE expects:
# (epochs, channels, samples)

morlet_input = lfp_uv.T[np.newaxis, :, :]

morlet_power = tfr_array_morlet(
    morlet_input,
    sfreq=FS,
    freqs=MORLET_FREQUENCIES,
    n_cycles=N_CYCLES,
    zero_mean=True,
    use_fft=True,
    decim=DECIM,
    output="power",
    n_jobs=1
)

# Shape:
# (epochs, channels, frequencies, times)

morlet_power = morlet_power[0]

morlet_times = (
    np.arange(morlet_power.shape[-1])
    * DECIM / FS
)

print("Morlet power shape:", morlet_power.shape)


# ============================================================
# 8. SAVE MORLET RESULTS
# ============================================================

np.savez_compressed(
    RESULTS_DIR / "morlet_results.npz",
    frequencies=MORLET_FREQUENCIES,
    times=morlet_times,
    power=morlet_power
)

print("Morlet results saved.")


# ============================================================
# 9. MORLET SPECTROGRAM - REPRESENTATIVE CHANNELS
# ============================================================

# Channels selected to represent:
# 0 - high-amplitude recording location
# 5 - high spectral power
# 8 - low-amplitude channel
# 9 - lowest-amplitude channel

SELECTED_CHANNELS = [0, 5, 8, 9]

fig, axes = plt.subplots(
    len(SELECTED_CHANNELS),
    1,
    figsize=(15, 14),
    sharex=True,
    sharey=True
)

for ax, channel in zip(axes, SELECTED_CHANNELS):

    power = morlet_power[channel]

    power_db = 10 * np.log10(
        np.maximum(power, 1e-20)
    )

    mesh = ax.pcolormesh(
        morlet_times,
        MORLET_FREQUENCIES,
        power_db,
        shading="auto",
        cmap="viridis"
    )

    ax.set_yscale("log")
    ax.set_ylim(2, 200)

    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(CHANNEL_LABELS[channel])

    fig.colorbar(
        mesh,
        ax=ax,
        label="Power (dB re 1 µV²)"
    )

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "LFP Morlet Wavelet Time-Frequency Analysis",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "morlet_selected_channels.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 10. MEAN MORLET POWER BY CHANNEL AND FREQUENCY
# ============================================================

mean_morlet_power = np.mean(
    morlet_power,
    axis=2
)

# This gives mean power over time for each channel/frequency.
# Shape before averaging:
# (channels, frequencies, times)

mean_power = np.mean(
    morlet_power,
    axis=2
)

mean_power_df = pd.DataFrame(
    mean_power,
    columns=[
        f"{freq:.4f}_Hz"
        for freq in MORLET_FREQUENCIES
    ]
)

mean_power_df.insert(
    0,
    "channel_label",
    CHANNEL_LABELS
)

mean_power_df.insert(
    0,
    "channel",
    np.arange(n_channels)
)

mean_power_df.to_csv(
    RESULTS_DIR / "morlet_mean_power.csv",
    index=False
)


# ============================================================
# 11. SUMMARY
# ============================================================

print("\n========================================")
print("TIME-FREQUENCY ANALYSIS COMPLETED")
print("========================================")

print("STFT shape:", stft_power.shape)
print("Morlet shape:", morlet_power.shape)

print("\nGenerated files:")

print(RESULTS_DIR / "stft_results.npz")
print(RESULTS_DIR / "morlet_results.npz")
print(RESULTS_DIR / "morlet_mean_power.csv")

print(FIGURES_DIR / "stft_all_channels.png")
print(FIGURES_DIR / "morlet_selected_channels.png")

print("\nAnalysis completed successfully.")
