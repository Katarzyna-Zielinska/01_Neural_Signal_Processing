
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    "/mnt/e/Neuroinformatics/P1_Neural_Signal_Processing"
)

INPUT_PATH = (
    PROJECT_DIR
    / "results"
    / "hilbert_results.npz"
)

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

EDGE_TRIM_SECONDS = 4
AMPLITUDE_PERCENTILE = 20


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

edge_samples = int(EDGE_TRIM_SECONDS * fs)

if 2 * edge_samples >= n_samples:
    raise ValueError("Edge trimming is too large.")

analysis_slice = slice(
    edge_samples,
    n_samples - edge_samples
)

analysis_duration = (
    n_samples - 2 * edge_samples
) / fs

print("Data loaded successfully.")
print(f"Sampling frequency: {fs:.6f} Hz")
print(f"Original duration: {n_samples / fs:.2f} s")
print(f"Edge trimming: {EDGE_TRIM_SECONDS} s per side")
print(f"Analysis duration: {analysis_duration:.2f} s")
print(f"Channels: {n_channels}")


# ============================================================
# 3. METRIC CALCULATION
# ============================================================

def calculate_metrics(
    phase_a,
    phase_b,
    amplitude_a,
    amplitude_b,
    percentile=20,
):
    """
    Calculate:
    - PLV
    - PLI
    - Classical amplitude-weighted wPLI
    - Debiased squared wPLI

    The same finite-data and amplitude mask is used
    for all four metrics.
    """

    finite_mask = (
        np.isfinite(phase_a)
        & np.isfinite(phase_b)
        & np.isfinite(amplitude_a)
        & np.isfinite(amplitude_b)
    )

    n_finite = int(np.sum(finite_mask))

    if n_finite < 2:
        return np.nan, np.nan, np.nan, np.nan, 0, 0.0

    threshold_a = np.percentile(
        amplitude_a[finite_mask],
        percentile
    )

    threshold_b = np.percentile(
        amplitude_b[finite_mask],
        percentile
    )

    amplitude_mask = (
        finite_mask
        & (amplitude_a > threshold_a)
        & (amplitude_b > threshold_b)
    )

    n_valid = int(np.sum(amplitude_mask))

    valid_fraction = n_valid / len(phase_a)

    if n_valid < 2:
        return (
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            n_valid,
            valid_fraction
        )

    phase_difference = (
        phase_a[amplitude_mask]
        - phase_b[amplitude_mask]
    )

    amplitude_product = (
        amplitude_a[amplitude_mask]
        * amplitude_b[amplitude_mask]
    )

    # --------------------------------------------------------
    # PLV
    # --------------------------------------------------------

    plv = np.abs(
        np.mean(
            np.exp(1j * phase_difference)
        )
    )

    # --------------------------------------------------------
    # PLI
    # --------------------------------------------------------

    imaginary_phase = np.sin(
        phase_difference
    )

    pli = np.abs(
        np.mean(
            np.sign(imaginary_phase)
        )
    )

    # --------------------------------------------------------
    # Imaginary component of the analytic cross-spectrum
    # --------------------------------------------------------

    imaginary_cross = (
        amplitude_product * imaginary_phase
    )

    sum_imaginary = np.sum(imaginary_cross)

    sum_absolute_imaginary = np.sum(
        np.abs(imaginary_cross)
    )

    sum_squared_imaginary = np.sum(
        imaginary_cross ** 2
    )

    # --------------------------------------------------------
    # Classical wPLI
    # --------------------------------------------------------

    if sum_absolute_imaginary > np.finfo(float).eps:

        wpli = (
            np.abs(sum_imaginary)
            / sum_absolute_imaginary
        )

    else:
        wpli = np.nan

    # --------------------------------------------------------
    # Debiased squared wPLI
    # --------------------------------------------------------

    dwpli_numerator = (
        sum_imaginary ** 2
        - sum_squared_imaginary
    )

    dwpli_denominator = (
        sum_absolute_imaginary ** 2
        - sum_squared_imaginary
    )

    if (
        dwpli_denominator
        > np.finfo(float).eps
    ):

        dwpli = (
            dwpli_numerator
            / dwpli_denominator
        )

    else:
        dwpli = np.nan

    return (
        float(plv),
        float(pli),
        float(wpli),
        float(dwpli),
        n_valid,
        float(valid_fraction)
    )


# ============================================================
# 4. ANALYSIS INITIALIZATION
# ============================================================

metric_names = [
    "PLV",
    "PLI",
    "wPLI",
    "dwPLI",
]

pairwise_rows = []

summary_rows = []

matrices = {
    metric: {}
    for metric in metric_names
}

valid_fraction_matrices = {}


# ============================================================
# 5. PROCESS ALL FREQUENCY BANDS
# ============================================================

for band in BANDS:

    print(f"\nProcessing band: {band}")

    phase_all = data[
        f"{band}_phase"
    ].astype(np.float64)

    amplitude_all = data[
        f"{band}_amplitude"
    ].astype(np.float64)

    expected_shape = (
        n_samples,
        n_channels
    )

    if phase_all.shape != expected_shape:
        raise ValueError(
            f"Unexpected phase shape for {band}: "
            f"{phase_all.shape}"
        )

    if amplitude_all.shape != expected_shape:
        raise ValueError(
            f"Unexpected amplitude shape for {band}: "
            f"{amplitude_all.shape}"
        )

    phase = phase_all[analysis_slice, :]
    amplitude = amplitude_all[analysis_slice, :]

    band_matrices = {
        metric: np.full(
            (n_channels, n_channels),
            np.nan,
            dtype=np.float64
        )
        for metric in metric_names
    }

    valid_matrix = np.full(
        (n_channels, n_channels),
        np.nan,
        dtype=np.float64
    )

    band_pair_results = []

    # --------------------------------------------------------
    # All unique channel pairs
    # --------------------------------------------------------

    for i in range(n_channels):

        for j in range(i + 1, n_channels):

            (
                plv,
                pli,
                wpli,
                dwpli,
                n_valid,
                valid_fraction
            ) = calculate_metrics(
                phase[:, i],
                phase[:, j],
                amplitude[:, i],
                amplitude[:, j],
                AMPLITUDE_PERCENTILE
            )

            metric_values = {
                "PLV": plv,
                "PLI": pli,
                "wPLI": wpli,
                "dwPLI": dwpli,
            }

            # Store symmetric matrices
            for metric, value in metric_values.items():

                band_matrices[metric][i, j] = value
                band_matrices[metric][j, i] = value

            valid_matrix[i, j] = valid_fraction
            valid_matrix[j, i] = valid_fraction

            result = {
                "band": band,
                "channel_i_index": i,
                "channel_j_index": j,
                "channel_i_id": channel_ids[i],
                "channel_j_id": channel_ids[j],
                "channel_i_location": channel_locations[i],
                "channel_j_location": channel_locations[j],
                "PLV": plv,
                "PLI": pli,
                "wPLI": wpli,
                "dwPLI": dwpli,
                "n_valid_samples": n_valid,
                "valid_fraction": valid_fraction,
            }

            pairwise_rows.append(result)
            band_pair_results.append(result)

    matrices["PLV"][band] = band_matrices["PLV"]
    matrices["PLI"][band] = band_matrices["PLI"]
    matrices["wPLI"][band] = band_matrices["wPLI"]
    matrices["dwPLI"][band] = band_matrices["dwPLI"]

    valid_fraction_matrices[band] = valid_matrix

    pair_df = pd.DataFrame(band_pair_results)

    # --------------------------------------------------------
    # Summary statistics
    # --------------------------------------------------------

    summary = {
        "band": band,
        "edge_trim_seconds": EDGE_TRIM_SECONDS,
        "analysis_duration_seconds": analysis_duration,
        "number_of_pairs": len(pair_df),
        "mean_valid_fraction": pair_df["valid_fraction"].mean(),
    }

    for metric in metric_names:

        values = pair_df[metric].dropna()

        summary[f"mean_{metric}"] = (
            values.mean()
            if len(values) > 0
            else np.nan
        )

        summary[f"median_{metric}"] = (
            values.median()
            if len(values) > 0
            else np.nan
        )

        summary[f"std_{metric}"] = (
            values.std()
            if len(values) > 1
            else np.nan
        )

    summary_rows.append(summary)

    print(
        f"  Pairs: {len(pair_df)}"
        f" | PLV: {summary['mean_PLV']:.4f}"
        f" | PLI: {summary['mean_PLI']:.4f}"
        f" | wPLI: {summary['mean_wPLI']:.4f}"
        f" | dwPLI: {summary['mean_dwPLI']:.4f}"
    )


# ============================================================
# 6. SAVE PAIRWISE RESULTS
# ============================================================

pairwise_df = pd.DataFrame(pairwise_rows)

pairwise_path = (
    RESULTS_DIR
    / "dwpli_pairwise_results.csv"
)

pairwise_df.to_csv(
    pairwise_path,
    index=False
)

print(f"\nPairwise results saved: {pairwise_path}")


# ============================================================
# 7. SAVE SUMMARY
# ============================================================

summary_df = pd.DataFrame(summary_rows)

summary_path = (
    RESULTS_DIR
    / "dwpli_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print(f"Summary saved: {summary_path}")


# ============================================================
# 8. SAVE MATRICES
# ============================================================

matrix_path = (
    RESULTS_DIR
    / "dwpli_connectivity_matrices.npz"
)

save_dict = {
    "channel_ids": channel_ids,
    "channel_locations": channel_locations,
    "bands": np.array(BANDS),
    "edge_trim_seconds": EDGE_TRIM_SECONDS,
    "amplitude_percentile": AMPLITUDE_PERCENTILE,
    "valid_fraction_matrices": np.array(
        [valid_fraction_matrices[band] for band in BANDS]
    ),
}

for metric in metric_names:

    save_dict[metric] = np.array([
        matrices[metric][band]
        for band in BANDS
    ])

np.savez_compressed(
    matrix_path,
    **save_dict
)

print(f"Matrices saved: {matrix_path}")


# ============================================================
# 9. CONNECTIVITY HEATMAPS
# ============================================================

print("\nGenerating connectivity heatmaps...")

for metric in metric_names:

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 10),
        constrained_layout=True
    )

    axes = axes.flatten()

    for index, band in enumerate(BANDS):

        ax = axes[index]

        matrix = matrices[metric][band]

        image = ax.imshow(
            np.ma.masked_invalid(matrix),
            cmap="viridis",
            interpolation="nearest",
            aspect="equal"
        )

        ax.set_title(
            band.capitalize()
        )

        ax.set_xlabel("Channel")
        ax.set_ylabel("Channel")

        ax.set_xticks(
            range(n_channels)
        )

        ax.set_yticks(
            range(n_channels)
        )

        ax.set_xticklabels(
            channel_ids,
            rotation=45,
            ha="right"
        )

        ax.set_yticklabels(
            channel_ids
        )

        fig.colorbar(
            image,
            ax=ax,
            shrink=0.8
        )

    fig.suptitle(
        f"{metric} Connectivity Matrices",
        fontsize=16
    )

    figure_path = (
        FIGURES_DIR
        / f"connectivity_{metric.lower()}_matrices.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {figure_path}")


# ============================================================
# 10. METRIC COMPARISON
# ============================================================

print("\nGenerating metric comparison plot...")

comparison_metrics = [
    "PLV",
    "PLI",
    "wPLI",
    "dwPLI",
]

fig, axes = plt.subplots(
    2,
    3,
    figsize=(17, 10),
    constrained_layout=True
)

axes = axes.flatten()

for index, band in enumerate(BANDS):

    ax = axes[index]

    band_summary = summary_df[
        summary_df["band"] == band
    ]

    values = [
        band_summary[f"mean_{metric}"].iloc[0]
        for metric in comparison_metrics
    ]

    ax.bar(
        comparison_metrics,
        values
    )

    ax.axhline(
        0,
        linewidth=0.8
    )

    ax.set_title(
        band.capitalize()
    )

    ax.set_ylabel("Mean connectivity metric")

    ax.grid(
        axis="y",
        alpha=0.3
    )

fig.suptitle(
    "Comparison of Phase Synchronization Metrics",
    fontsize=16
)

comparison_path = (
    FIGURES_DIR
    / "phase_metrics_comparison.png"
)

fig.savefig(
    comparison_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Saved: {comparison_path}")


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("DEBIASED WPLI ANALYSIS COMPLETED")
print("=" * 65)

print(f"Frequency bands: {len(BANDS)}")
print(f"Channels: {n_channels}")
print(f"Unique channel pairs per band: {n_channels * (n_channels - 1) // 2}")
print(f"Edge trimming: {EDGE_TRIM_SECONDS} s per side")
print(f"Amplitude threshold: {AMPLITUDE_PERCENTILE}th percentile")

print("\nSUMMARY OF MEAN METRICS")

display_columns = [
    "band",
    "mean_PLV",
    "mean_PLI",
    "mean_wPLI",
    "mean_dwPLI",
    "mean_valid_fraction",
]

print(
    summary_df[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\nGenerated files:")

print("- results/dwpli_pairwise_results.csv")
print("- results/dwpli_summary.csv")
print("- results/dwpli_connectivity_matrices.npz")

print("- results/figures/connectivity_plv_matrices.png")
print("- results/figures/connectivity_pli_matrices.png")
print("- results/figures/connectivity_wpli_matrices.png")
print("- results/figures/connectivity_dwpli_matrices.png")
print("- results/figures/phase_metrics_comparison.png")

print("=" * 65)
