
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================

PROJECT_DIR = Path(
    "/mnt/e/Neuroinformatics/P1_Neural_Signal_Processing"
)

INPUT_PATH = PROJECT_DIR / "results" / "hilbert_results.npz"

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

BANDS = [
    "delta",
    "theta",
    "alpha",
    "beta",
    "gamma",
    "high_gamma",
]

EDGE_TRIMMING_SECONDS = [2, 4, 6, 8]

AMPLITUDE_PERCENTILE = 20

RANDOM_SEED = 42

METRICS = ["PLV", "PLI", "wPLI"]


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading Hilbert results...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(INPUT_PATH)

data = np.load(INPUT_PATH)

time = data["time"]
fs = float(data["fs"])

channel_ids = data["channel_ids"]
channel_locations = data["channel_locations"]

n_samples = len(time)
n_channels = len(channel_ids)

duration = n_samples / fs

print("Data loaded successfully.")
print(f"Sampling frequency: {fs:.6f} Hz")
print(f"Recording duration: {duration:.2f} seconds")
print(f"Channels: {n_channels}")


# ============================================================
# 3. METRIC FUNCTION
# ============================================================

def calculate_metrics(
    phase_a,
    phase_b,
    amplitude_a,
    amplitude_b,
    percentile=20,
):
    """
    Calculate PLV, PLI and classical amplitude-weighted wPLI.

    The same pairwise amplitude mask is applied to all metrics.
    """

    finite = (
        np.isfinite(phase_a)
        & np.isfinite(phase_b)
        & np.isfinite(amplitude_a)
        & np.isfinite(amplitude_b)
    )

    if np.sum(finite) < 2:
        return np.nan, np.nan, np.nan, 0

    threshold_a = np.percentile(
        amplitude_a[finite],
        percentile
    )

    threshold_b = np.percentile(
        amplitude_b[finite],
        percentile
    )

    mask = (
        finite
        & (amplitude_a > threshold_a)
        & (amplitude_b > threshold_b)
    )

    n_valid = int(np.sum(mask))

    if n_valid < 2:
        return np.nan, np.nan, np.nan, n_valid

    phase_difference = (
        phase_a[mask] - phase_b[mask]
    )

    # PLV
    plv = np.abs(
        np.mean(
            np.exp(1j * phase_difference)
        )
    )

    # PLI
    imaginary_phase = np.sin(
        phase_difference
    )

    pli = np.abs(
        np.mean(
            np.sign(imaginary_phase)
        )
    )

    # Classical wPLI
    amplitude_product = (
        amplitude_a[mask] * amplitude_b[mask]
    )

    imaginary_cross = (
        amplitude_product * imaginary_phase
    )

    denominator = np.sum(
        np.abs(imaginary_cross)
    )

    if denominator <= np.finfo(float).eps:
        wpli = np.nan
    else:
        wpli = (
            np.abs(np.sum(imaginary_cross))
            / denominator
        )

    return (
        float(plv),
        float(pli),
        float(wpli),
        n_valid
    )


# ============================================================
# 4. ANALYSIS
# ============================================================

rows = []

print("\nStarting edge sensitivity analysis...")

for band in BANDS:

    print(f"\nProcessing band: {band}")

    phase_all = data[
        f"{band}_phase"
    ].astype(np.float64)

    amplitude_all = data[
        f"{band}_amplitude"
    ].astype(np.float64)

    if phase_all.shape != (n_samples, n_channels):
        raise ValueError(
            f"Unexpected phase shape for {band}"
        )

    if amplitude_all.shape != (n_samples, n_channels):
        raise ValueError(
            f"Unexpected amplitude shape for {band}"
        )

    for edge_seconds in EDGE_TRIMMING_SECONDS:

        edge_samples = int(
            edge_seconds * fs
        )

        if 2 * edge_samples >= n_samples:
            raise ValueError(
                "Edge trimming is too large."
            )

        valid_slice = slice(
            edge_samples,
            n_samples - edge_samples
        )

        phase = phase_all[valid_slice, :]
        amplitude = amplitude_all[valid_slice, :]

        pair_results = []

        valid_counts = []

        for i in range(n_channels):

            for j in range(i + 1, n_channels):

                plv, pli, wpli, n_valid = calculate_metrics(
                    phase[:, i],
                    phase[:, j],
                    amplitude[:, i],
                    amplitude[:, j],
                    AMPLITUDE_PERCENTILE
                )

                if np.isfinite(plv):
                    pair_results.append({
                        "PLV": plv,
                        "PLI": pli,
                        "wPLI": wpli,
                    })

                    valid_counts.append(n_valid)

        if not pair_results:
            continue

        pair_df = pd.DataFrame(pair_results)

        rows.append({

            "band": band,

            "edge_trim_seconds": edge_seconds,

            "remaining_duration_seconds": (
                len(phase) / fs
            ),

            "number_of_pairs": len(pair_df),

            "mean_valid_samples": np.mean(
                valid_counts
            ),

            "mean_PLV": pair_df["PLV"].mean(),

            "median_PLV": pair_df["PLV"].median(),

            "mean_PLI": pair_df["PLI"].mean(),

            "median_PLI": pair_df["PLI"].median(),

            "mean_wPLI": pair_df["wPLI"].mean(),

            "median_wPLI": pair_df["wPLI"].median(),

        })

        print(
            f"  Edge trim: {edge_seconds}s | "
            f"Pairs: {len(pair_df)} | "
            f"PLV: {pair_df['PLV'].mean():.4f} | "
            f"PLI: {pair_df['PLI'].mean():.4f} | "
            f"wPLI: {pair_df['wPLI'].mean():.4f}"
        )


# ============================================================
# 5. SAVE RESULTS
# ============================================================

results = pd.DataFrame(rows)

if results.empty:
    raise RuntimeError(
        "No valid sensitivity results were generated."
    )

csv_path = (
    RESULTS_DIR / "edge_effects_sensitivity.csv"
)

results.to_csv(
    csv_path,
    index=False
)

print(f"\nResults saved: {csv_path}")


# ============================================================
# 6. PLOT METRIC SENSITIVITY
# ============================================================

print("\nGenerating sensitivity plots...")

metric_columns = {
    "PLV": "mean_PLV",
    "PLI": "mean_PLI",
    "wPLI": "mean_wPLI",
}

for metric_name, column in metric_columns.items():

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 10),
        constrained_layout=True
    )

    axes = axes.flatten()

    for index, band in enumerate(BANDS):

        ax = axes[index]

        subset = results[
            results["band"] == band
        ].sort_values("edge_trim_seconds")

        ax.plot(
            subset["edge_trim_seconds"],
            subset[column],
            marker="o",
            linewidth=1.8
        )

        ax.set_title(
            band.capitalize()
        )

        ax.set_xlabel(
            "Edge trimming (seconds)"
        )

        ax.set_ylabel(
            f"Mean {metric_name}"
        )

        ax.set_ylim(0, 1)

        ax.set_xticks(
            EDGE_TRIMMING_SECONDS
        )

        ax.grid(alpha=0.3)

    fig.suptitle(
        f"{metric_name} Sensitivity to Edge Trimming",
        fontsize=16
    )

    figure_path = (
        FIGURES_DIR
        / f"edge_sensitivity_{metric_name.lower()}.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Figure saved: {figure_path}")


# ============================================================
# 7. SUMMARY TABLE
# ============================================================

print("\nSENSITIVITY SUMMARY")

for band in BANDS:

    subset = results[
        results["band"] == band
    ]

    print(f"\n{band.upper()}")

    print(
        subset[
            [
                "edge_trim_seconds",
                "mean_PLV",
                "mean_PLI",
                "mean_wPLI",
                "number_of_pairs"
            ]
        ].to_string(index=False)
    )


# ============================================================
# 8. FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("EDGE EFFECTS SENSITIVITY ANALYSIS COMPLETED")
print("=" * 60)

print(f"Frequency bands: {len(BANDS)}")
print(f"Edge trimming values: {EDGE_TRIMMING_SECONDS}")
print(f"Amplitude threshold: {AMPLITUDE_PERCENTILE}th percentile")

print("\nGenerated files:")
print("- results/edge_effects_sensitivity.csv")
print("- results/figures/edge_sensitivity_plv.png")
print("- results/figures/edge_sensitivity_pli.png")
print("- results/figures/edge_sensitivity_wpli.png")

print("=" * 60)
