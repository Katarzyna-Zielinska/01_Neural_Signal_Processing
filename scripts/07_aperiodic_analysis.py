
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import least_squares
from scipy.signal import find_peaks


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

PSD_FILE = RESULTS_DIR / "psd_all_channels.csv"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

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

# Fit range: avoid very low frequencies and high-frequency cutoff
FIT_LOW = 2.0
FIT_HIGH = 200.0

# Frequency bands for residual inspection
ANALYSIS_BANDS = {
    "gamma_30_80Hz": (30, 80),
    "high_frequency_80_130Hz": (80, 130),
    "exploratory_130_180Hz": (130, 180),
}


# ============================================================
# 2. LOAD PSD
# ============================================================

print("\nLoading PSD data...")

df = pd.read_csv(PSD_FILE)

frequencies = df["frequency_Hz"].to_numpy()

channel_columns = [
    col for col in df.columns
    if col.startswith("channel_")
]

print("PSD shape:", df[channel_columns].shape)
print("Frequency range:", frequencies.min(), "-", frequencies.max())


# ============================================================
# 3. APERIODIC MODEL
# ============================================================

def aperiodic_model(log_frequency, offset, exponent):
    """
    log10(PSD) = offset - exponent * log10(frequency)
    """
    return offset - exponent * log_frequency


def fit_aperiodic(frequencies, psd):

    mask = (
        (frequencies >= FIT_LOW)
        & (frequencies <= FIT_HIGH)
        & np.isfinite(psd)
        & (psd > 0)
    )

    f = frequencies[mask]
    p = psd[mask]

    log_f = np.log10(f)
    log_p = np.log10(p)

    initial_offset = np.median(log_p)
    initial_exponent = 1.0

    result = least_squares(
        lambda params: (
            aperiodic_model(log_f, *params) - log_p
        ),
        x0=[initial_offset, initial_exponent],
        bounds=([-20, 0], [20, 5]),
        loss="soft_l1",
        f_scale=0.1
    )

    offset, exponent = result.x

    fitted_log_psd = aperiodic_model(
        log_f,
        offset,
        exponent
    )

    residuals = log_p - fitted_log_psd

    return {
        "offset": offset,
        "exponent": exponent,
        "frequencies": f,
        "observed_log_psd": log_p,
        "fitted_log_psd": fitted_log_psd,
        "residuals": residuals,
    }


# ============================================================
# 4. FIT EACH CHANNEL
# ============================================================

print("\nFitting aperiodic component...")

fit_results = []
residual_data = {}

for channel, column in enumerate(channel_columns):

    psd = df[column].to_numpy()

    fit = fit_aperiodic(frequencies, psd)

    residual_data[channel] = fit

    fit_results.append({
        "channel": channel,
        "channel_label": CHANNEL_LABELS[channel],
        "aperiodic_offset": fit["offset"],
        "aperiodic_exponent": fit["exponent"],
        "fit_frequency_min_Hz": FIT_LOW,
        "fit_frequency_max_Hz": FIT_HIGH,
    })

    print(
        f"Channel {channel}: "
        f"offset={fit['offset']:.4f}, "
        f"exponent={fit['exponent']:.4f}"
    )

fit_df = pd.DataFrame(fit_results)

fit_output = RESULTS_DIR / "aperiodic_parameters.csv"
fit_df.to_csv(fit_output, index=False)


# ============================================================
# 5. SAVE RESIDUALS
# ============================================================

residual_rows = []

for channel, fit in residual_data.items():

    for freq, residual in zip(
        fit["frequencies"],
        fit["residuals"]
    ):

        residual_rows.append({
            "channel": channel,
            "channel_label": CHANNEL_LABELS[channel],
            "frequency_Hz": freq,
            "log10_PSD_residual": residual,
        })

residual_df = pd.DataFrame(residual_rows)

residual_output = RESULTS_DIR / "aperiodic_residuals.csv"
residual_df.to_csv(residual_output, index=False)


# ============================================================
# 6. PLOT PSD AND APERIODIC FIT
# ============================================================

fig, axes = plt.subplots(
    10, 1,
    figsize=(14, 20),
    sharex=True
)

for channel, ax in enumerate(axes):

    psd = df[f"channel_{channel}"].to_numpy()
    fit = residual_data[channel]

    ax.plot(
        frequencies,
        psd,
        linewidth=0.8,
        label="Observed PSD"
    )

    fitted_psd = 10 ** fit["fitted_log_psd"]

    ax.plot(
        fit["frequencies"],
        fitted_psd,
        linewidth=1.2,
        linestyle="--",
        label="Aperiodic fit"
    )

    ax.set_yscale("log")
    ax.set_xlim(FIT_LOW, FIT_HIGH)
    ax.set_ylabel("µV²/Hz")
    ax.set_title(CHANNEL_LABELS[channel], fontsize=9)
    ax.grid(alpha=0.25)

axes[0].legend(loc="upper right")

axes[-1].set_xlabel("Frequency (Hz)")

fig.suptitle(
    "LFP PSD and Aperiodic Component",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "psd_aperiodic_fit.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 7. PLOT RESIDUAL SPECTRA
# ============================================================

fig, axes = plt.subplots(
    10, 1,
    figsize=(14, 20),
    sharex=True
)

for channel, ax in enumerate(axes):

    fit = residual_data[channel]

    ax.plot(
        fit["frequencies"],
        fit["residuals"],
        linewidth=0.8
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=0.8
    )

    ax.set_ylabel("Residual")
    ax.set_title(CHANNEL_LABELS[channel], fontsize=9)
    ax.grid(alpha=0.25)

axes[-1].set_xlabel("Frequency (Hz)")

fig.suptitle(
    "Aperiodic-Adjusted LFP Spectral Residuals",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "psd_aperiodic_residuals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 8. EXPLORE LOCAL PEAKS ABOVE BACKGROUND
# ============================================================

print("\nDetecting exploratory residual peaks...")

peak_rows = []

for channel, fit in residual_data.items():

    f = fit["frequencies"]
    residuals = fit["residuals"]

    for band_name, (low, high) in ANALYSIS_BANDS.items():

        mask = (
            (f >= low)
            & (f <= high)
        )

        band_f = f[mask]
        band_residuals = residuals[mask]

        peaks, properties = find_peaks(
            band_residuals,
            prominence=0.10
        )

        for rank, peak_idx in enumerate(peaks, start=1):

            peak_rows.append({
                "channel": channel,
                "channel_label": CHANNEL_LABELS[channel],
                "frequency_band": band_name,
                "peak_rank": rank,
                "peak_frequency_Hz": band_f[peak_idx],
                "residual_log10_PSD": band_residuals[peak_idx],
                "prominence": properties["prominences"][
                    rank - 1
                ],
            })

peak_df = pd.DataFrame(peak_rows)

peak_output = RESULTS_DIR / "aperiodic_adjusted_peaks.csv"
peak_df.to_csv(peak_output, index=False)

print("\nExploratory residual peaks:")

if len(peak_df) > 0:
    print(peak_df.to_string(index=False))
else:
    print("No peaks detected using the selected criterion.")


# ============================================================
# 9. SUMMARY
# ============================================================

print("\n========================================")
print("APERIODIC ANALYSIS COMPLETED")
print("========================================")

print("\nAperiodic parameters:")
print(fit_df.to_string(index=False))

print("\nGenerated files:")
print(fit_output)
print(residual_output)
print(peak_output)

print(FIGURES_DIR / "psd_aperiodic_fit.png")
print(FIGURES_DIR / "psd_aperiodic_residuals.png")

print("\nAnalysis completed successfully.")
