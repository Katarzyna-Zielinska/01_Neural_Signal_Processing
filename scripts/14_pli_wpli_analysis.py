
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

AMPLITUDE_PERCENTILE = 20
EDGE_TRIM_SECONDS = 2.0

PLV_COLORMAP = "magma"
PLI_COLORMAP = "viridis"
WPLI_COLORMAP = "plasma"


# ============================================================
# 2. LOAD HILBERT RESULTS
# ============================================================

print("Loading Hilbert results...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_PATH}"
    )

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
print(f"Duration: {duration:.2f} seconds")
print(f"Channels: {n_channels}")
print(f"Bands: {len(BANDS)}")


# ============================================================
# 3. EDGE TRIMMING
# ============================================================

edge_samples = int(EDGE_TRIM_SECONDS * fs)

if 2 * edge_samples >= n_samples:
    raise ValueError("Edge trimming is too large.")

valid_slice = slice(
    edge_samples,
    n_samples - edge_samples
)

time_valid = time[valid_slice]

print("\nEdge trimming:")
print(f"Removed from each edge: {EDGE_TRIM_SECONDS} seconds")
print(f"Remaining samples: {len(time_valid)}")


# ============================================================
# 4. PAIRWISE PHASE METRICS
# ============================================================

def calculate_phase_metrics(
    phase_a,
    phase_b,
    amplitude_a,
    amplitude_b,
    percentile=20
):
    """
    Calculate PLV, PLI and amplitude-weighted wPLI.

    PLV:
        Magnitude of the mean phase difference vector.

    PLI:
        Absolute mean sign of the imaginary component
        of the phase difference vector.

    wPLI:
        Absolute amplitude-weighted imaginary component
        divided by its absolute sum.

    The analytic signal cross-product is represented by:

        amplitude_a * amplitude_b
        * sin(phase_a - phase_b)

    Returns:
        PLV
        PLI
        wPLI
        valid_fraction
        valid_samples
    """

    finite = (
        np.isfinite(phase_a)
        & np.isfinite(phase_b)
        & np.isfinite(amplitude_a)
        & np.isfinite(amplitude_b)
    )

    if np.sum(finite) < 2:
        return np.nan, np.nan, np.nan, 0.0, 0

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

    valid_fraction = n_valid / len(phase_a)

    if n_valid < 2:
        return (
            np.nan,
            np.nan,
            np.nan,
            valid_fraction,
            n_valid
        )

    phase_difference = (
        phase_a[mask] - phase_b[mask]
    )

    # --------------------------------------------------------
    # PLV
    # --------------------------------------------------------

    phase_vectors = np.exp(
        1j * phase_difference
    )

    plv = np.abs(
        np.mean(phase_vectors)
    )

    # --------------------------------------------------------
    # PLI
    # --------------------------------------------------------

    imaginary_phase_component = np.sin(
        phase_difference
    )

    pli = np.abs(
        np.mean(
            np.sign(imaginary_phase_component)
        )
    )

    # --------------------------------------------------------
    # Weighted PLI
    # --------------------------------------------------------

    amplitude_product = (
        amplitude_a[mask] * amplitude_b[mask]
    )

    imaginary_cross_component = (
        amplitude_product
        * imaginary_phase_component
    )

    denominator = np.sum(
        np.abs(imaginary_cross_component)
    )

    if denominator <= np.finfo(float).eps:
        wpli = np.nan
    else:
        wpli = np.abs(
            np.sum(imaginary_cross_component)
        ) / denominator

    return (
        float(plv),
        float(pli),
        float(wpli),
        float(valid_fraction),
        n_valid
    )


# ============================================================
# 5. CHANNEL INFORMATION
# ============================================================

channel_labels = [
    f"Ch {i} | {channel_locations[i]}"
    for i in range(n_channels)
]


# ============================================================
# 6. ANALYSIS
# ============================================================

print("\nStarting PLI and wPLI analysis...")

all_rows = []

plv_matrices = {}
pli_matrices = {}
wpli_matrices = {}
valid_fraction_matrices = {}

for band in BANDS:

    print(f"\nProcessing band: {band}")

    phase = data[
        f"{band}_phase"
    ][valid_slice, :].astype(np.float64)

    amplitude = data[
        f"{band}_amplitude"
    ][valid_slice, :].astype(np.float64)

    if phase.shape != amplitude.shape:
        raise ValueError(
            f"Shape mismatch in band {band}"
        )

    plv_matrix = np.full(
        (n_channels, n_channels),
        np.nan
    )

    pli_matrix = np.full(
        (n_channels, n_channels),
        np.nan
    )

    wpli_matrix = np.full(
        (n_channels, n_channels),
        np.nan
    )

    valid_matrix = np.zeros(
        (n_channels, n_channels),
        dtype=float
    )

    # Diagonal values are defined as 1 for visualization.
    np.fill_diagonal(plv_matrix, 1.0)
    np.fill_diagonal(pli_matrix, 1.0)
    np.fill_diagonal(wpli_matrix, 1.0)
    np.fill_diagonal(valid_matrix, 1.0)

    for i in range(n_channels):

        for j in range(i + 1, n_channels):

            (
                plv,
                pli,
                wpli,
                valid_fraction,
                n_valid
            ) = calculate_phase_metrics(
                phase[:, i],
                phase[:, j],
                amplitude[:, i],
                amplitude[:, j],
                AMPLITUDE_PERCENTILE
            )

            plv_matrix[i, j] = plv
            plv_matrix[j, i] = plv

            pli_matrix[i, j] = pli
            pli_matrix[j, i] = pli

            wpli_matrix[i, j] = wpli
            wpli_matrix[j, i] = wpli

            valid_matrix[i, j] = valid_fraction
            valid_matrix[j, i] = valid_fraction

            all_rows.append({
                "band": band,

                "channel_i_index": i,
                "channel_j_index": j,

                "channel_i_id": int(channel_ids[i]),
                "channel_j_id": int(channel_ids[j]),

                "channel_i_location": str(
                    channel_locations[i]
                ),

                "channel_j_location": str(
                    channel_locations[j]
                ),

                "PLV": plv,
                "PLI": pli,
                "wPLI": wpli,

                "valid_fraction": valid_fraction,
                "valid_samples": n_valid,
            })

    plv_matrices[band] = plv_matrix
    pli_matrices[band] = pli_matrix
    wpli_matrices[band] = wpli_matrix
    valid_fraction_matrices[band] = valid_matrix

    upper = np.triu_indices(
        n_channels,
        k=1
    )

    print(
        f"Mean PLV: {np.nanmean(plv_matrix[upper]):.4f}"
    )

    print(
        f"Mean PLI: {np.nanmean(pli_matrix[upper]):.4f}"
    )

    print(
        f"Mean wPLI: {np.nanmean(wpli_matrix[upper]):.4f}"
    )


# ============================================================
# 7. SAVE NUMERICAL MATRICES
# ============================================================

print("\nSaving numerical matrices...")

matrix_path = (
    RESULTS_DIR / "pli_wpli_matrices.npz"
)

save_dict = {
    "bands": np.array(BANDS),
    "channel_ids": channel_ids,
    "channel_locations": channel_locations,
    "fs": np.array(fs),
    "time": time_valid,
}

for band in BANDS:

    save_dict[f"{band}_plv"] = (
        plv_matrices[band]
    )

    save_dict[f"{band}_pli"] = (
        pli_matrices[band]
    )

    save_dict[f"{band}_wpli"] = (
        wpli_matrices[band]
    )

    save_dict[f"{band}_valid_fraction"] = (
        valid_fraction_matrices[band]
    )

np.savez_compressed(
    matrix_path,
    **save_dict
)

print(f"Matrices saved: {matrix_path}")


# ============================================================
# 8. SAVE PAIRWISE RESULTS
# ============================================================

results_df = pd.DataFrame(all_rows)

pairwise_path = (
    RESULTS_DIR / "pli_wpli_pairwise_results.csv"
)

results_df.to_csv(
    pairwise_path,
    index=False
)

print(f"Pairwise results saved: {pairwise_path}")


# ============================================================
# 9. SUMMARY STATISTICS
# ============================================================

summary_rows = []

upper = np.triu_indices(
    n_channels,
    k=1
)

for band in BANDS:

    summary_rows.append({

        "band": band,

        "mean_PLV": np.nanmean(
            plv_matrices[band][upper]
        ),

        "mean_PLI": np.nanmean(
            pli_matrices[band][upper]
        ),

        "mean_wPLI": np.nanmean(
            wpli_matrices[band][upper]
        ),

        "median_PLV": np.nanmedian(
            plv_matrices[band][upper]
        ),

        "median_PLI": np.nanmedian(
            pli_matrices[band][upper]
        ),

        "median_wPLI": np.nanmedian(
            wpli_matrices[band][upper]
        ),

        "mean_valid_fraction": np.nanmean(
            valid_fraction_matrices[band][upper]
        ),

        "number_of_pairs": len(upper[0]),
    })

summary_df = pd.DataFrame(
    summary_rows
)

summary_path = (
    RESULTS_DIR / "pli_wpli_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\nSUMMARY:")
print(
    summary_df.to_string(index=False)
)

print(f"\nSummary saved: {summary_path}")


# ============================================================
# 10. PLOT PLI AND wPLI MATRICES
# ============================================================

print("\nGenerating connectivity heatmaps...")

metric_configs = [
    ("pli", pli_matrices, PLI_COLORMAP, "PLI"),
    ("wpli", wpli_matrices, WPLI_COLORMAP, "wPLI"),
]

for metric_name, matrices, cmap, title in metric_configs:

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 12),
        constrained_layout=True
    )

    axes = axes.flatten()

    for index, band in enumerate(BANDS):

        ax = axes[index]

        image = ax.imshow(
            matrices[band],
            cmap=cmap,
            vmin=0,
            vmax=1,
            interpolation="nearest",
            aspect="equal"
        )

        ax.set_title(
            f"{band.capitalize()} {title}"
        )

        ax.set_xticks(range(n_channels))
        ax.set_yticks(range(n_channels))

        ax.set_xticklabels(
            range(n_channels)
        )

        ax.set_yticklabels(
            range(n_channels)
        )

        ax.set_xlabel("Channel")
        ax.set_ylabel("Channel")

        fig.colorbar(
            image,
            ax=ax,
            label=title,
            fraction=0.046,
            pad=0.04
        )

    fig.suptitle(
        f"Pairwise {title} Across Frequency Bands",
        fontsize=16
    )

    output_path = (
        FIGURES_DIR
        / f"{metric_name}_matrices_all_bands.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"{title} heatmaps saved: {output_path}")


# ============================================================
# 11. COMPARE MEAN PLV, PLI AND wPLI
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 7)
)

x = np.arange(len(BANDS))
width = 0.25

ax.bar(
    x - width,
    summary_df["mean_PLV"],
    width,
    label="PLV"
)

ax.bar(
    x,
    summary_df["mean_PLI"],
    width,
    label="PLI"
)

ax.bar(
    x + width,
    summary_df["mean_wPLI"],
    width,
    label="wPLI"
)

ax.set_title(
    "Comparison of Phase Synchronization Metrics"
)

ax.set_xlabel("Frequency band")
ax.set_ylabel("Mean connectivity metric")

ax.set_xticks(x)
ax.set_xticklabels(BANDS)

ax.set_ylim(0, 1)

ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

comparison_path = (
    FIGURES_DIR / "plv_pli_wpli_comparison.png"
)

fig.savefig(
    comparison_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    f"Comparison figure saved: {comparison_path}"
)


# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("PLI AND wPLI ANALYSIS COMPLETED")
print("=" * 60)

print(f"Channels processed: {n_channels}")
print(f"Frequency bands: {len(BANDS)}")
print(
    f"Channel pairs per band: "
    f"{n_channels * (n_channels - 1) // 2}"
)

print(
    f"Amplitude threshold: "
    f"{AMPLITUDE_PERCENTILE}th percentile"
)

print(
    f"Edge trimming: "
    f"{EDGE_TRIM_SECONDS} seconds per edge"
)

print("\nGenerated files:")

print("- results/pli_wpli_matrices.npz")
print("- results/pli_wpli_pairwise_results.csv")
print("- results/pli_wpli_summary.csv")

print("- results/figures/pli_matrices_all_bands.png")
print("- results/figures/wpli_matrices_all_bands.png")
print("- results/figures/plv_pli_wpli_comparison.png")

print("=" * 60)
