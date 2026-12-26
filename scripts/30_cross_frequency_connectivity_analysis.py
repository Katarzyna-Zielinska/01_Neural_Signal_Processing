
#!/usr/bin/env python3
"""
30_cross_frequency_connectivity_analysis.py

Cross-frequency functional connectivity analysis.

Compares connectivity matrices across six frequency bands using:
- PLV
- PLI
- wPLI
- debiased squared wPLI (dwPLI)

Analyses:
1. Cross-frequency matrix correlations.
2. Pairwise connectivity differences between frequency bands.
3. Channel-level connectivity profile correlations.
4. Edge-wise variability across frequency bands.
5. Channel-level variability across frequency bands.
6. Cross-frequency heatmaps.

Input:
    results/dwpli_connectivity_matrices.npz

Outputs:
    results/cross_frequency_matrix_correlations.csv
    results/cross_frequency_pairwise_comparison.csv
    results/cross_frequency_channel_profiles.csv
    results/cross_frequency_edge_variability.csv
    results/cross_frequency_channel_variability.csv
    results/figures/cross_frequency_connectivity_*.png
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, pearsonr


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

INPUT_FILE = RESULTS / "dwpli_connectivity_matrices.npz"

METRICS = ["PLV", "PLI", "wPLI", "dwPLI"]

EXPECTED_BANDS = [
    "delta",
    "theta",
    "alpha",
    "beta",
    "gamma",
    "high_gamma",
]

EXPECTED_CHANNELS = 10

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
})


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def safe_correlation(x, y, method="spearman"):
    """
    Calculate correlation between two vectors.

    Returns NaN if there are insufficient observations
    or if either vector is constant.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    if method == "spearman":
        result = spearmanr(x, y)
    elif method == "pearson":
        result = pearsonr(x, y)
    else:
        raise ValueError(f"Unknown correlation method: {method}")

    return float(result.statistic)


def upper_triangle_values(matrix):
    """
    Extract unique off-diagonal channel pairs.
    """

    indices = np.triu_indices_from(matrix, k=1)

    return matrix[indices]


def save_figure(fig, filename):
    path = FIGURES / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", path)


def plot_heatmap(
    matrix,
    labels,
    title,
    filename,
    colorbar_label,
    vmin=None,
    vmax=None,
    cmap="viridis",
):
    """
    Plot a square cross-frequency comparison matrix.
    """

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        matrix,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))

    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Frequency band")
    ax.set_ylabel("Frequency band")

    for i in range(len(labels)):
        for j in range(len(labels)):

            value = matrix[i, j]

            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(value) > 0.55 else "black",
                )

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label(colorbar_label)

    save_figure(fig, filename)


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    print("\nLoading connectivity matrices...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = np.load(INPUT_FILE, allow_pickle=True)

    required_keys = [
        "channel_ids",
        "channel_locations",
        "bands",
        "valid_fraction_matrices",
        "PLV",
        "PLI",
        "wPLI",
        "dwPLI",
    ]

    missing = [
        key for key in required_keys
        if key not in data.files
    ]

    if missing:
        raise ValueError(f"Missing NPZ keys: {missing}")

    channel_ids = data["channel_ids"].astype(int)
    channel_locations = data["channel_locations"].astype(str)
    bands = data["bands"].astype(str)

    matrices = {
        metric: data[metric].astype(float)
        for metric in METRICS
    }

    valid_fraction = data["valid_fraction_matrices"].astype(float)

    print("Channels:", channel_ids)
    print("Locations:", channel_locations)
    print("Bands:", bands)

    return (
        channel_ids,
        channel_locations,
        bands,
        matrices,
        valid_fraction,
    )


def validate_data(
    channel_ids,
    channel_locations,
    bands,
    matrices,
    valid_fraction,
):

    print("\nValidating input matrices...")

    if len(channel_ids) != EXPECTED_CHANNELS:
        raise ValueError("Unexpected number of channels.")

    if len(channel_locations) != EXPECTED_CHANNELS:
        raise ValueError("Unexpected number of channel locations.")

    if list(bands) != EXPECTED_BANDS:
        raise ValueError(
            f"Unexpected band order: {list(bands)}"
        )

    expected_shape = (
        len(EXPECTED_BANDS),
        EXPECTED_CHANNELS,
        EXPECTED_CHANNELS,
    )

    for metric, matrix in matrices.items():

        if matrix.shape != expected_shape:
            raise ValueError(
                f"{metric}: unexpected shape {matrix.shape}"
            )

        if not np.allclose(
            matrix,
            np.swapaxes(matrix, 1, 2),
            equal_nan=True,
            atol=1e-8,
        ):
            raise ValueError(
                f"{metric}: matrices are not symmetric."
            )

        for band_index in range(len(bands)):

            current = matrix[band_index]

            if not np.isnan(np.diag(current)).all():
                raise ValueError(
                    f"{metric}, {bands[band_index]}: "
                    "diagonal should contain NaN."
                )

            if not np.isfinite(
                upper_triangle_values(current)
            ).all():
                raise ValueError(
                    f"{metric}, {bands[band_index]}: "
                    "non-finite off-diagonal values."
                )

    if valid_fraction.shape != expected_shape:
        raise ValueError(
            "Unexpected valid_fraction_matrices shape."
        )

    print("Matrix shape validation passed.")
    print("Symmetry validation passed.")
    print("Diagonal NaN validation passed.")
    print("Off-diagonal finite-value validation passed.")

    print("\nOff-diagonal value ranges:")

    for metric, matrix in matrices.items():

        values = np.concatenate([
            upper_triangle_values(matrix[i])
            for i in range(len(bands))
        ])

        print(
            f"{metric:6s}: "
            f"min={values.min():.6f}, "
            f"max={values.max():.6f}"
        )


# ============================================================
# 1. CROSS-FREQUENCY MATRIX CORRELATIONS
# ============================================================

def calculate_matrix_correlations(matrices, bands):

    print("\nCalculating cross-frequency matrix correlations...")

    records = []

    for metric in METRICS:

        for band_a, band_b in combinations(bands, 2):

            index_a = list(bands).index(band_a)
            index_b = list(bands).index(band_b)

            matrix_a = matrices[metric][index_a]
            matrix_b = matrices[metric][index_b]

            values_a = upper_triangle_values(matrix_a)
            values_b = upper_triangle_values(matrix_b)

            records.append({
                "connectivity_metric": metric,
                "band_a": band_a,
                "band_b": band_b,
                "n_channel_pairs": len(values_a),
                "spearman_correlation": safe_correlation(
                    values_a, values_b, "spearman"
                ),
                "pearson_correlation": safe_correlation(
                    values_a, values_b, "pearson"
                ),
                "mean_absolute_difference": float(
                    np.mean(np.abs(values_a - values_b))
                ),
                "root_mean_squared_difference": float(
                    np.sqrt(np.mean((values_a - values_b) ** 2))
                ),
            })

    result = pd.DataFrame(records)

    output = RESULTS / "cross_frequency_matrix_correlations.csv"
    result.to_csv(output, index=False)

    print("Saved:", output)

    return result


# ============================================================
# 2. PAIRWISE CONNECTIVITY DIFFERENCES
# ============================================================

def calculate_pairwise_comparisons(
    matrices,
    bands,
    channel_ids,
):

    print("\nCalculating channel-pair connectivity differences...")

    records = []

    for metric in METRICS:

        for band_a, band_b in combinations(bands, 2):

            index_a = list(bands).index(band_a)
            index_b = list(bands).index(band_b)

            matrix_a = matrices[metric][index_a]
            matrix_b = matrices[metric][index_b]

            for i, j in combinations(
                range(len(channel_ids)), 2
            ):

                value_a = float(matrix_a[i, j])
                value_b = float(matrix_b[i, j])

                records.append({
                    "connectivity_metric": metric,
                    "band_a": band_a,
                    "band_b": band_b,
                    "channel_i": int(channel_ids[i]),
                    "channel_j": int(channel_ids[j]),
                    "value_band_a": value_a,
                    "value_band_b": value_b,
                    "difference_a_minus_b": value_a - value_b,
                    "absolute_difference": abs(value_a - value_b),
                })

    result = pd.DataFrame(records)

    output = RESULTS / "cross_frequency_pairwise_comparison.csv"
    result.to_csv(output, index=False)

    print("Saved:", output)

    return result


# ============================================================
# 3. CHANNEL-LEVEL CONNECTIVITY PROFILE CORRELATIONS
# ============================================================

def calculate_channel_profiles(
    matrices,
    bands,
    channel_ids,
):

    print("\nCalculating channel-level connectivity profiles...")

    records = []

    for metric in METRICS:

        for band_a, band_b in combinations(bands, 2):

            index_a = list(bands).index(band_a)
            index_b = list(bands).index(band_b)

            matrix_a = matrices[metric][index_a]
            matrix_b = matrices[metric][index_b]

            for channel_index, channel_id in enumerate(channel_ids):

                mask = np.ones(
                    len(channel_ids),
                    dtype=bool,
                )

                mask[channel_index] = False

                profile_a = matrix_a[channel_index, mask]
                profile_b = matrix_b[channel_index, mask]

                records.append({
                    "connectivity_metric": metric,
                    "band_a": band_a,
                    "band_b": band_b,
                    "channel_id": int(channel_id),
                    "spearman_correlation": safe_correlation(
                        profile_a,
                        profile_b,
                        "spearman",
                    ),
                    "pearson_correlation": safe_correlation(
                        profile_a,
                        profile_b,
                        "pearson",
                    ),
                    "mean_absolute_difference": float(
                        np.mean(
                            np.abs(profile_a - profile_b)
                        )
                    ),
                })

    result = pd.DataFrame(records)

    output = RESULTS / "cross_frequency_channel_profiles.csv"
    result.to_csv(output, index=False)

    print("Saved:", output)

    return result


# ============================================================
# 4. EDGE-WISE VARIABILITY ACROSS FREQUENCY BANDS
# ============================================================

def calculate_edge_variability(
    matrices,
    bands,
    channel_ids,
):

    print("\nCalculating edge-wise variability...")

    records = []

    for metric in METRICS:

        for i, j in combinations(
            range(len(channel_ids)), 2
        ):

            values = np.array([
                matrices[metric][band_index, i, j]
                for band_index in range(len(bands))
            ])

            max_index = int(np.argmax(values))
            min_index = int(np.argmin(values))

            records.append({
                "connectivity_metric": metric,
                "channel_i": int(channel_ids[i]),
                "channel_j": int(channel_ids[j]),
                "mean_connectivity": float(np.mean(values)),
                "median_connectivity": float(np.median(values)),
                "standard_deviation": float(np.std(values)),
                "minimum_connectivity": float(np.min(values)),
                "maximum_connectivity": float(np.max(values)),
                "range": float(np.ptp(values)),
                "band_with_maximum": bands[max_index],
                "band_with_minimum": bands[min_index],
            })

    result = pd.DataFrame(records)

    output = RESULTS / "cross_frequency_edge_variability.csv"
    result.to_csv(output, index=False)

    print("Saved:", output)

    return result


# ============================================================
# 5. CHANNEL-LEVEL CONNECTIVITY VARIABILITY
# ============================================================

def calculate_channel_variability(
    matrices,
    bands,
    channel_ids,
    channel_locations,
):

    print("\nCalculating channel-level variability...")

    records = []

    for metric in METRICS:

        for channel_index, channel_id in enumerate(channel_ids):

            profile_means = []
            profile_stds = []

            for band_index, band in enumerate(bands):

                profile = matrices[metric][
                    band_index,
                    channel_index,
                    :
                ].copy()

                profile = np.delete(
                    profile,
                    channel_index,
                )

                profile_means.append(float(np.mean(profile)))
                profile_stds.append(float(np.std(profile)))

            values = np.array(profile_means)

            records.append({
                "connectivity_metric": metric,
                "channel_id": int(channel_id),
                "channel_location": channel_locations[channel_index],
                "mean_profile_connectivity": float(np.mean(values)),
                "profile_mean_across_band_sd": float(np.std(values)),
                "minimum_band_mean": float(np.min(values)),
                "maximum_band_mean": float(np.max(values)),
                "band_mean_range": float(np.ptp(values)),
                "band_with_maximum_mean": bands[int(np.argmax(values))],
                "band_with_minimum_mean": bands[int(np.argmin(values))],
            })

    result = pd.DataFrame(records)

    output = RESULTS / "cross_frequency_channel_variability.csv"
    result.to_csv(output, index=False)

    print("Saved:", output)

    return result


# ============================================================
# 6. CROSS-FREQUENCY CORRELATION HEATMAPS
# ============================================================

def generate_correlation_heatmaps(
    correlation_results,
    bands,
):

    print("\nGenerating cross-frequency correlation heatmaps...")

    for metric in METRICS:

        subset = correlation_results[
            correlation_results["connectivity_metric"] == metric
        ]

        for method in [
            "spearman_correlation",
            "pearson_correlation",
        ]:

            matrix = np.eye(len(bands), dtype=float)

            band_index = {
                band: index
                for index, band in enumerate(bands)
            }

            for row in subset.itertuples(index=False):

                i = band_index[row.band_a]
                j = band_index[row.band_b]

                value = getattr(row, method)

                matrix[i, j] = value
                matrix[j, i] = value

            method_label = (
                "Spearman"
                if method == "spearman_correlation"
                else "Pearson"
            )

            plot_heatmap(
                matrix,
                bands,
                (
                    f"Cross-frequency connectivity correlation "
                    f"| {metric} | {method_label}"
                ),
                (
                    f"cross_frequency_connectivity_"
                    f"{metric}_{method_label.lower()}.png"
                ),
                f"{method_label} correlation",
                vmin=-1,
                vmax=1,
                cmap="coolwarm",
            )


# ============================================================
# 7. EDGE VARIABILITY HEATMAPS
# ============================================================

def generate_edge_variability_heatmaps(
    matrices,
    bands,
    channel_ids,
):

    print("\nGenerating edge variability heatmaps...")

    for metric in METRICS:

        stack = matrices[metric]

        # Standard deviation across the six frequency bands.
        variability = np.nanstd(stack, axis=0)

        fig, ax = plt.subplots(figsize=(8, 7))

        image = ax.imshow(
            variability,
            cmap="magma",
            aspect="equal",
        )

        ax.set_xticks(range(len(channel_ids)))
        ax.set_yticks(range(len(channel_ids)))

        ax.set_xticklabels(channel_ids, rotation=45, ha="right")
        ax.set_yticklabels(channel_ids)

        ax.set_title(
            f"Edge connectivity variability across bands | {metric}",
            fontweight="bold",
        )

        ax.set_xlabel("Channel ID")
        ax.set_ylabel("Channel ID")

        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label("Standard deviation across bands")

        save_figure(
            fig,
            f"cross_frequency_edge_variability_{metric}.png",
        )


# ============================================================
# 8. SUMMARY
# ============================================================

def print_summary(
    correlation_results,
    pairwise_results,
    edge_variability,
    channel_variability,
):

    print("\n" + "=" * 85)
    print("CROSS-FREQUENCY CONNECTIVITY ANALYSIS SUMMARY")
    print("=" * 85)

    print("\nMATRIX CORRELATION SUMMARY:")

    print(
        correlation_results.groupby(
            "connectivity_metric"
        )[[
            "spearman_correlation",
            "pearson_correlation",
            "mean_absolute_difference",
            "root_mean_squared_difference",
        ]]
        .mean()
        .round(4)
        .to_string()
    )

    print("\nMOST SIMILAR FREQUENCY PAIRS BY SPEARMAN CORRELATION:")

    for metric in METRICS:

        subset = correlation_results[
            correlation_results["connectivity_metric"] == metric
        ]

        print(f"\n{metric}:")

        print(
            subset.sort_values(
                "spearman_correlation",
                ascending=False,
            )
            .head(5)[[
                "band_a",
                "band_b",
                "spearman_correlation",
                "mean_absolute_difference",
            ]]
            .round(4)
            .to_string(index=False)
        )

    print("\nLEAST SIMILAR FREQUENCY PAIRS:")

    for metric in METRICS:

        subset = correlation_results[
            correlation_results["connectivity_metric"] == metric
        ]

        print(f"\n{metric}:")

        print(
            subset.sort_values(
                "spearman_correlation",
                ascending=True,
            )
            .head(5)[[
                "band_a",
                "band_b",
                "spearman_correlation",
                "mean_absolute_difference",
            ]]
            .round(4)
            .to_string(index=False)
        )

    print("\nEDGE VARIABILITY SUMMARY:")

    print(
        edge_variability.groupby(
            "connectivity_metric"
        )[[
            "mean_connectivity",
            "standard_deviation",
            "range",
        ]]
        .mean()
        .round(4)
        .to_string()
    )

    print("\nCHANNEL VARIABILITY SUMMARY:")

    print(
        channel_variability.groupby(
            "connectivity_metric"
        )[[
            "profile_mean_across_band_sd",
            "band_mean_range",
        ]]
        .mean()
        .round(4)
        .to_string()
    )

    print("\nPAIRWISE OBSERVATIONS:", len(pairwise_results))


# ============================================================
# MAIN
# ============================================================

def main():

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("=" * 85)
    print("CROSS-FREQUENCY CONNECTIVITY ANALYSIS")
    print("=" * 85)

    (
        channel_ids,
        channel_locations,
        bands,
        matrices,
        valid_fraction,
    ) = load_data()

    validate_data(
        channel_ids,
        channel_locations,
        bands,
        matrices,
        valid_fraction,
    )

    correlation_results = calculate_matrix_correlations(
        matrices,
        bands,
    )

    pairwise_results = calculate_pairwise_comparisons(
        matrices,
        bands,
        channel_ids,
    )

    channel_profiles = calculate_channel_profiles(
        matrices,
        bands,
        channel_ids,
    )

    edge_variability = calculate_edge_variability(
        matrices,
        bands,
        channel_ids,
    )

    channel_variability = calculate_channel_variability(
        matrices,
        bands,
        channel_ids,
        channel_locations,
    )

    generate_correlation_heatmaps(
        correlation_results,
        bands,
    )

    generate_edge_variability_heatmaps(
        matrices,
        bands,
        channel_ids,
    )

    print_summary(
        correlation_results,
        pairwise_results,
        edge_variability,
        channel_variability,
    )

    print("\n" + "=" * 85)
    print("CROSS-FREQUENCY CONNECTIVITY ANALYSIS COMPLETED")
    print("=" * 85)

    print("\nCSV OUTPUTS:")
    print("cross_frequency_matrix_correlations.csv")
    print("cross_frequency_pairwise_comparison.csv")
    print("cross_frequency_channel_profiles.csv")
    print("cross_frequency_edge_variability.csv")
    print("cross_frequency_channel_variability.csv")

    print("\nFIGURES:")
    print("8 matrix correlation heatmaps")
    print("4 edge variability heatmaps")


if __name__ == "__main__":
    main()
