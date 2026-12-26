
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

PSD_FILE = RESULTS_DIR / "psd_all_channels.csv"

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

# Load PSD
df = pd.read_csv(PSD_FILE)

frequencies = df["frequency_Hz"].to_numpy()

channel_columns = [
    col for col in df.columns if col.startswith("channel_")
]

# Frequency ranges
ANALYSIS_BANDS = {
    "line_noise_45_55Hz": (45, 55),
    "gamma_30_80Hz": (30, 80),
    "high_frequency_80_130Hz": (80, 130),
    "exploratory_130_180Hz": (130, 180),
}

results = []

for channel, column in enumerate(channel_columns):

    psd = df[column].to_numpy()

    for band_name, (low, high) in ANALYSIS_BANDS.items():

        mask = (
            (frequencies >= low)
            & (frequencies <= high)
        )

        band_freqs = frequencies[mask]
        band_psd = psd[mask]

        if len(band_psd) < 3:
            continue

        # Local maxima in the selected frequency range
        peaks, properties = find_peaks(
            np.log10(np.maximum(band_psd, 1e-20)),
            prominence=0.10
        )

        if len(peaks) > 0:
            peak_order = np.argsort(
                band_psd[peaks]
            )[::-1]

            strongest_peaks = peaks[peak_order[:5]]

        else:
            strongest_peaks = []

        for rank, peak_idx in enumerate(strongest_peaks, start=1):

            results.append({
                "channel": channel,
                "channel_label": CHANNEL_LABELS[channel],
                "frequency_band": band_name,
                "peak_rank": rank,
                "peak_frequency_Hz": band_freqs[peak_idx],
                "peak_PSD_uV2_per_Hz": band_psd[peak_idx],
            })

        # Record maximum even if no local peak was detected
        max_idx = np.argmax(band_psd)

        results.append({
            "channel": channel,
            "channel_label": CHANNEL_LABELS[channel],
            "frequency_band": band_name,
            "peak_rank": "band_maximum",
            "peak_frequency_Hz": band_freqs[max_idx],
            "peak_PSD_uV2_per_Hz": band_psd[max_idx],
        })


results_df = pd.DataFrame(results)

output_file = RESULTS_DIR / "psd_peak_analysis.csv"
results_df.to_csv(output_file, index=False)

print("\nPSD peak analysis:")
print(results_df.to_string(index=False))

print("\nSaved:", output_file)


# Detailed PSD plots
plot_ranges = [
    (30, 100, "psd_detail_30_100Hz.png"),
    (100, 200, "psd_detail_100_200Hz.png"),
    (45, 55, "psd_detail_45_55Hz.png"),
]

for low, high, filename in plot_ranges:

    fig, axes = plt.subplots(
        10, 1,
        figsize=(14, 18),
        sharex=True
    )

    for channel, ax in enumerate(axes):

        psd = df[f"channel_{channel}"].to_numpy()

        mask = (
            (frequencies >= low)
            & (frequencies <= high)
        )

        ax.plot(
            frequencies[mask],
            psd[mask],
            linewidth=1
        )

        ax.set_yscale("log")
        ax.set_ylabel("µV²/Hz")
        ax.set_title(CHANNEL_LABELS[channel], fontsize=8)
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Frequency (Hz)")

    fig.suptitle(
        f"Detailed LFP PSD: {low}-{high} Hz",
        fontsize=14
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


print("\nDetailed PSD plots saved.")

for _, _, filename in plot_ranges:
    print(FIGURES_DIR / filename)
