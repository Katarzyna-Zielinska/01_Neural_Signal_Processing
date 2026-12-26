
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

CHANNEL_COLORMAP = "viridis"
PLV_COLORMAP = "magma"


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
print(
    f"Analyzed time range: "
    f"{time_valid[0]:.2f} - {time_valid[-1]:.2f} seconds"
)


# ============================================================
# 4. PLV FUNCTION
# ============================================================

def calculate_plv_matrix(
    phase,
    amplitude,
    amplitude_percentile=20
):
    """
    Calculate pairwise Phase Locking Value (PLV).

    Phase:
        Array with shape (samples, channels).

    Amplitude:
        Hilbert amplitude envelope with shape
        (samples, channels).

    A pairwise amplitude threshold is applied to reduce
    the influence of unreliable phase estimates at low
    signal amplitudes.

    Returns:
        plv_matrix
        valid_fraction_matrix
        threshold_values
    """

    n_samples, n_channels = phase.shape

    plv_matrix = np.zeros(
        (n_channels, n_channels),
        dtype=float
    )

    valid_fraction_matrix = np.zeros(
        (n_channels, n_channels),
        dtype=float
    )

    threshold_values = np.percentile(
        amplitude,
        amplitude_percentile,
        axis=0
    )

    valid_amplitude = (
        amplitude > threshold_values[np.newaxis, :]
    )

    for i in range(n_channels):

        for j in range(n_channels):

            if i == j:
                plv_matrix[i, j] = 1.0
                valid_fraction_matrix[i, j] = 1.0
                continue

            pair_mask = (
                valid_amplitude[:, i]
                & valid_amplitude[:, j]
                & np.isfinite(phase[:, i])
                & np.isfinite(phase[:, j])
            )

            n_valid = np.sum(pair_mask)

            valid_fraction_matrix[i, j] = (
                n_valid / n_samples
            )

            if n_valid < 2:
                plv_matrix[i, j] = np.nan
                continue

            phase_difference = (
                phase[pair_mask, i]
                - phase[pair_mask, j]
            )

            phase_vectors = np.exp(
                1j * phase_difference
            )

            plv_matrix[i, j] = np.abs(
                np.mean(phase_vectors)
            )

    return (
        plv_matrix,
        valid_fraction_matrix,
        threshold_values
    )


# ============================================================
# 5. CHANNEL INFORMATION
# ============================================================

channel_labels = [
    f"Ch {i}\n{channel_locations[i]}"
    for i in range(n_channels)
]

channel_labels_csv = [
    f"Ch {i} | {channel_locations[i]}"
    for i in range(n_channels)
]


# ============================================================
# 6. ANALYSIS FOR EACH FREQUENCY BAND
# ============================================================

all_results = []
all_valid_fractions = []

plv_matrices = {}
valid_fraction_matrices = {}
amplitude_thresholds = {}

print("\nStarting phase synchronization analysis...")

for band in BANDS:

    print(f"\nProcessing band: {band}")

    phase_key = f"{band}_phase"
    amplitude_key = f"{band}_amplitude"

    phase = data[phase_key][valid_slice, :].astype(
        np.float64
    )

    amplitude = data[amplitude_key][valid_slice, :].astype(
        np.float64
    )

    if phase.shape != amplitude.shape:
        raise ValueError(
            f"Shape mismatch in band {band}"
        )

    plv, valid_fraction, thresholds = (
        calculate_plv_matrix(
            phase=phase,
            amplitude=amplitude,
            amplitude_percentile=AMPLITUDE_PERCENTILE
        )
    )

    plv_matrices[band] = plv
    valid_fraction_matrices[band] = valid_fraction
    amplitude_thresholds[band] = thresholds

    print("PLV matrix shape:", plv.shape)
    print(
        "PLV range:",
        f"{np.nanmin(plv):.4f} - {np.nanmax(plv):.4f}"
    )

    print(
        "Mean off-diagonal PLV:",
        f"{np.nanmean(plv[np.triu_indices(n_channels, k=1)]):.4f}"
    )

    # --------------------------------------------------------
    # Convert matrix to long-format table
    # --------------------------------------------------------

    for i in range(n_channels):

        for j in range(i + 1, n_channels):

            all_results.append({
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
                "PLV": float(plv[i, j]),
                "valid_fraction": float(
                    valid_fraction[i, j]
                ),
                "valid_samples": int(
                    round(
                        valid_fraction[i, j]
                        * len(time_valid)
                    )
                ),
            })

    # --------------------------------------------------------
    # Valid fraction table
    # --------------------------------------------------------

    for i in range(n_channels):

        for j in range(i + 1, n_channels):

            all_valid_fractions.append({
                "band": band,
                "channel_i": channel_labels_csv[i],
                "channel_j": channel_labels_csv[j],
                "valid_fraction": float(
                    valid_fraction[i, j]
                ),
            })


# ============================================================
# 7. SAVE NUMERICAL RESULTS
# ============================================================

print("\nSaving numerical results...")

plv_path = RESULTS_DIR / "plv_matrices.npz"

np.savez_compressed(
    plv_path,
    bands=np.array(BANDS),
    channel_ids=channel_ids,
    channel_locations=channel_locations,
    **{
        f"{band}_plv": plv_matrices[band]
        for band in BANDS
    },
    **{
        f"{band}_valid_fraction":
        valid_fraction_matrices[band]
        for band in BANDS
    },
    **{
        f"{band}_amplitude_threshold":
        amplitude_thresholds[band]
        for band in BANDS
    }
)

print(f"PLV matrices saved: {plv_path}")


# ============================================================
# 8. EXPORT PAIRWISE PLV TABLE
# ============================================================

plv_df = pd.DataFrame(all_results)

csv_path = RESULTS_DIR / "plv_pairwise_results.csv"

plv_df.to_csv(
    csv_path,
    index=False
)

print(f"Pairwise PLV results saved: {csv_path}")


# ============================================================
# 9. EXPORT VALID FRACTIONS
# ============================================================

valid_df = pd.DataFrame(all_valid_fractions)

valid_path = RESULTS_DIR / "plv_valid_fractions.csv"

valid_df.to_csv(
    valid_path,
    index=False
)

print(f"Valid fractions saved: {valid_path}")


# ============================================================
# 10. SUMMARY STATISTICS
# ============================================================

summary_rows = []

for band in BANDS:

    matrix = plv_matrices[band]

    upper_triangle = matrix[
        np.triu_indices(n_channels, k=1)
    ]

    summary_rows.append({
        "band": band,
        "mean_PLV": np.nanmean(upper_triangle),
        "median_PLV": np.nanmedian(upper_triangle),
        "std_PLV": np.nanstd(upper_triangle),
        "min_PLV": np.nanmin(upper_triangle),
        "max_PLV": np.nanmax(upper_triangle),
        "number_of_pairs": len(upper_triangle),
        "mean_valid_fraction": np.nanmean(
            valid_fraction_matrices[band][
                np.triu_indices(n_channels, k=1)
            ]
        )
    })

summary_df = pd.DataFrame(summary_rows)

summary_path = RESULTS_DIR / "plv_band_summary.csv"

summary_df.to_csv(
    summary_path,
    index=False
)

print(f"Summary saved: {summary_path}")


# ============================================================
# 11. PLOT PLV MATRICES
# ============================================================

print("\nGenerating PLV heatmaps...")

fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 12),
    constrained_layout=True
)

axes = axes.flatten()

for index, band in enumerate(BANDS):

    ax = axes[index]

    matrix = plv_matrices[band]

    image = ax.imshow(
        matrix,
        cmap=PLV_COLORMAP,
        vmin=0,
        vmax=1,
        interpolation="nearest",
        aspect="equal"
    )

    ax.set_title(
        f"{band.capitalize()} PLV"
    )

    ax.set_xticks(range(n_channels))
    ax.set_yticks(range(n_channels))

    ax.set_xticklabels(
        channel_labels,
        rotation=45,
        ha="right",
        fontsize=7
    )

    ax.set_yticklabels(
        channel_labels,
        fontsize=7
    )

    ax.set_xlabel("Channel")
    ax.set_ylabel("Channel")

    fig.colorbar(
        image,
        ax=ax,
        label="Phase Locking Value",
        fraction=0.046,
        pad=0.04
    )

fig.suptitle(
    "Pairwise Phase Synchronization Across Frequency Bands",
    fontsize=16
)

heatmap_path = (
    FIGURES_DIR / "plv_matrices_all_bands.png"
)

fig.savefig(
    heatmap_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"PLV heatmaps saved: {heatmap_path}")


# ============================================================
# 12. PLOT MEAN PLV BY FREQUENCY BAND
# ============================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.bar(
    summary_df["band"],
    summary_df["mean_PLV"]
)

ax.set_title(
    "Mean Pairwise PLV Across Frequency Bands"
)

ax.set_xlabel("Frequency band")
ax.set_ylabel("Mean PLV")

ax.set_ylim(0, 1)

ax.grid(
    axis="y",
    alpha=0.3
)

fig.tight_layout()

mean_plv_path = (
    FIGURES_DIR / "plv_mean_by_band.png"
)

fig.savefig(
    mean_plv_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Mean PLV figure saved: {mean_plv_path}")


# ============================================================
# 13. PLOT VALID DATA FRACTION
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 12),
    constrained_layout=True
)

axes = axes.flatten()

for index, band in enumerate(BANDS):

    ax = axes[index]

    matrix = valid_fraction_matrices[band]

    image = ax.imshow(
        matrix,
        cmap=CHANNEL_COLORMAP,
        vmin=0,
        vmax=1,
        interpolation="nearest",
        aspect="equal"
    )

    ax.set_title(
        f"{band.capitalize()} Valid Sample Fraction"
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
        label="Valid fraction",
        fraction=0.046,
        pad=0.04
    )

fig.suptitle(
    "Valid Sample Fraction Used for PLV Estimation",
    fontsize=16
)

valid_heatmap_path = (
    FIGURES_DIR / "plv_valid_fraction_heatmaps.png"
)

fig.savefig(
    valid_heatmap_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    f"Valid fraction heatmaps saved: {valid_heatmap_path}"
)


# ============================================================
# 14. FINAL REPORT
# ============================================================

print("\n" + "=" * 55)
print("PHASE SYNCHRONIZATION ANALYSIS COMPLETED")
print("=" * 55)

print(f"Channels processed: {n_channels}")
print(f"Frequency bands: {len(BANDS)}")
print(f"Channel pairs per band: {n_channels * (n_channels - 1) // 2}")
print(f"Amplitude threshold: {AMPLITUDE_PERCENTILE}th percentile")
print(f"Edge trimming: {EDGE_TRIM_SECONDS} seconds per edge")

print("\nMean PLV by band:")

print(
    summary_df[
        ["band", "mean_PLV", "median_PLV", "mean_valid_fraction"]
    ].to_string(index=False)
)

print("\nGenerated files:")
print("- results/plv_matrices.npz")
print("- results/plv_pairwise_results.csv")
print("- results/plv_valid_fractions.csv")
print("- results/plv_band_summary.csv")
print("- results/figures/plv_matrices_all_bands.png")
print("- results/figures/plv_mean_by_band.png")
print("- results/figures/plv_valid_fraction_heatmaps.png")

print("=" * 55)
