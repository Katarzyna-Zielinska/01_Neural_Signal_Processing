
#!/usr/bin/env python3
"""
29_cross_frequency_community_comparison.py

Cross-frequency comparison of functional network communities.

Analyses:
1. Adjusted Rand Index (ARI) between consensus community partitions.
2. Similarity of pairwise co-assignment profiles between frequency bands.
3. Channel-level similarity of co-assignment profiles.

Metrics:
- dwPLI
- wPLI

Densities:
- 0.20
- 0.30
- 0.40
- 0.50

Input:
    results/community_node_assignments.csv
    results/community_coassignment.csv

Outputs:
    results/cross_frequency_ari.csv
    results/cross_frequency_coassignment.csv
    results/cross_frequency_channel_profiles.csv
    results/figures/cross_frequency_*.png
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import adjusted_rand_score


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

NODE_FILE = RESULTS / "community_node_assignments.csv"
COASSIGNMENT_FILE = RESULTS / "community_coassignment.csv"

METRICS = ["dwPLI", "wPLI"]

BANDS = [
    "delta",
    "theta",
    "alpha",
    "beta",
    "gamma",
    "high_gamma",
]

DENSITIES = [0.20, 0.30, 0.40, 0.50]

DENSITY_TOLERANCE = 1e-8

CHANNEL_IDS = [
    1234, 1242, 1250, 1258, 1266,
    1274, 1282, 1290, 1298, 1306,
]

EXPECTED_CHANNELS = len(CHANNEL_IDS)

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

def density_mask(series, density):
    return np.isclose(
        series.astype(float),
        density,
        atol=DENSITY_TOLERANCE,
    )


def safe_correlation(x, y, method="spearman"):
    """
    Return correlation coefficient.
    Returns NaN for constant or insufficient vectors.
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
    else:
        result = pearsonr(x, y)

    return float(result.statistic)


def save_figure(fig, filename):
    path = FIGURES / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_similarity_matrix(matrix, labels, title, filename,
                           colorbar_label, vmin=None, vmax=None,
                           cmap="viridis"):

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
                    color="white" if value < 0.45 else "black",
                )

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label(colorbar_label)

    save_figure(fig, filename)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLoading input files...")

    if not NODE_FILE.exists():
        raise FileNotFoundError(NODE_FILE)

    if not COASSIGNMENT_FILE.exists():
        raise FileNotFoundError(COASSIGNMENT_FILE)

    nodes = pd.read_csv(NODE_FILE)
    coassignment = pd.read_csv(COASSIGNMENT_FILE)

    required_nodes = {
        "connectivity_metric",
        "band",
        "density",
        "run",
        "channel_id",
        "community",
    }

    required_coassignment = {
        "connectivity_metric",
        "band",
        "density",
        "channel_i",
        "channel_j",
        "coassignment_probability",
    }

    if not required_nodes.issubset(nodes.columns):
        raise ValueError(
            f"Missing node columns: "
            f"{required_nodes - set(nodes.columns)}"
        )

    if not required_coassignment.issubset(coassignment.columns):
        raise ValueError(
            f"Missing co-assignment columns: "
            f"{required_coassignment - set(coassignment.columns)}"
        )

    nodes["channel_id"] = nodes["channel_id"].astype(int)
    nodes["density"] = nodes["density"].astype(float)

    coassignment["channel_i"] = coassignment["channel_i"].astype(int)
    coassignment["channel_j"] = coassignment["channel_j"].astype(int)
    coassignment["density"] = coassignment["density"].astype(float)

    coassignment["coassignment_probability"] = (
        coassignment["coassignment_probability"].astype(float)
    )

    # Only consensus partitions are used.
    nodes = nodes[
        nodes["run"].astype(str).str.lower() == "consensus"
    ].copy()

    print("Consensus node assignments:", len(nodes))
    print("Co-assignment observations:", len(coassignment))

    expected_consensus_rows = (
        len(METRICS) * len(BANDS) * len(DENSITIES) * EXPECTED_CHANNELS
    )

    if len(nodes) != expected_consensus_rows:
        raise ValueError(
            f"Expected {expected_consensus_rows} consensus rows, "
            f"found {len(nodes)}. Check the 'run' field."
        )

    expected_coassignment_rows = (
        len(METRICS)
        * len(BANDS)
        * len(DENSITIES)
        * (EXPECTED_CHANNELS * (EXPECTED_CHANNELS - 1) // 2)
    )

    if len(coassignment) != expected_coassignment_rows:
        raise ValueError(
            f"Expected {expected_coassignment_rows} co-assignment rows, "
            f"found {len(coassignment)}."
        )

    return nodes, coassignment


# ============================================================
# VALIDATION
# ============================================================

def validate_data(nodes, coassignment):

    print("\nValidating consensus partitions...")

    for metric in METRICS:
        for band in BANDS:
            for density in DENSITIES:

                subset = nodes[
                    (nodes["connectivity_metric"] == metric)
                    & (nodes["band"] == band)
                    & density_mask(nodes["density"], density)
                ]

                if len(subset) != EXPECTED_CHANNELS:
                    raise ValueError(
                        f"Unexpected number of nodes: "
                        f"{metric}, {band}, {density}"
                    )

                if subset["channel_id"].nunique() != EXPECTED_CHANNELS:
                    raise ValueError(
                        f"Duplicate or missing channel IDs: "
                        f"{metric}, {band}, {density}"
                    )

                if set(subset["channel_id"]) != set(CHANNEL_IDS):
                    raise ValueError(
                        f"Unexpected channel IDs: "
                        f"{metric}, {band}, {density}"
                    )

    print("Consensus partition validation passed.")

    print("\nValidating co-assignment probabilities...")

    values = coassignment["coassignment_probability"]

    if values.isna().any():
        raise ValueError("NaN values found in co-assignment probabilities.")

    if ((values < 0) | (values > 1)).any():
        raise ValueError(
            "Co-assignment probabilities must be between 0 and 1."
        )

    for metric in METRICS:
        for band in BANDS:
            for density in DENSITIES:

                subset = coassignment[
                    (coassignment["connectivity_metric"] == metric)
                    & (coassignment["band"] == band)
                    & density_mask(coassignment["density"], density)
                ]

                if len(subset) != 45:
                    raise ValueError(
                        f"Expected 45 channel pairs: "
                        f"{metric}, {band}, {density}"
                    )

    print("Co-assignment validation passed.")


# ============================================================
# 1. ARI BETWEEN FREQUENCY BANDS
# ============================================================

def calculate_ari(nodes):

    print("\nCalculating cross-frequency ARI...")

    records = []

    for metric in METRICS:
        for density in DENSITIES:

            partitions = {}

            for band in BANDS:

                subset = nodes[
                    (nodes["connectivity_metric"] == metric)
                    & (nodes["band"] == band)
                    & density_mask(nodes["density"], density)
                ].sort_values("channel_id")

                partitions[band] = subset["community"].to_numpy()

            for band_a, band_b in combinations(BANDS, 2):

                ari = adjusted_rand_score(
                    partitions[band_a],
                    partitions[band_b],
                )

                records.append({
                    "connectivity_metric": metric,
                    "density": density,
                    "band_a": band_a,
                    "band_b": band_b,
                    "adjusted_rand_index": ari,
                })

    result = pd.DataFrame(records)

    output = RESULTS / "cross_frequency_ari.csv"
    result.to_csv(output, index=False)

    print("ARI results saved:", output)

    return result


# ============================================================
# 2. PAIRWISE CO-ASSIGNMENT PROFILE COMPARISON
# ============================================================

def calculate_coassignment_similarity(coassignment):

    print("\nComparing pairwise co-assignment profiles...")

    records = []

    for metric in METRICS:
        for density in DENSITIES:

            matrices = {}

            for band in BANDS:

                subset = coassignment[
                    (coassignment["connectivity_metric"] == metric)
                    & (coassignment["band"] == band)
                    & density_mask(coassignment["density"], density)
                ]

                pair_values = {}

                for row in subset.itertuples(index=False):

                    pair = tuple(sorted((
                        int(row.channel_i),
                        int(row.channel_j),
                    )))

                    pair_values[pair] = float(
                        row.coassignment_probability
                    )

                matrices[band] = pair_values

            for band_a, band_b in combinations(BANDS, 2):

                values_a = matrices[band_a]
                values_b = matrices[band_b]

                common_pairs = sorted(
                    set(values_a) & set(values_b)
                )

                x = np.array(
                    [values_a[pair] for pair in common_pairs]
                )

                y = np.array(
                    [values_b[pair] for pair in common_pairs]
                )

                records.append({
                    "connectivity_metric": metric,
                    "density": density,
                    "band_a": band_a,
                    "band_b": band_b,
                    "n_channel_pairs": len(common_pairs),
                    "spearman_correlation": safe_correlation(
                        x, y, "spearman"
                    ),
                    "pearson_correlation": safe_correlation(
                        x, y, "pearson"
                    ),
                    "mean_absolute_difference": float(
                        np.mean(np.abs(x - y))
                    ),
                    "root_mean_squared_difference": float(
                        np.sqrt(np.mean((x - y) ** 2))
                    ),
                })

    result = pd.DataFrame(records)

    output = RESULTS / "cross_frequency_coassignment.csv"
    result.to_csv(output, index=False)

    print("Co-assignment results saved:", output)

    return result


# ============================================================
# 3. CHANNEL-LEVEL CO-ASSIGNMENT PROFILE COMPARISON
# ============================================================

def calculate_channel_profiles(coassignment):

    print("\nCalculating channel-level profile similarity...")

    records = []

    for metric in METRICS:
        for density in DENSITIES:

            matrices = {}

            for band in BANDS:

                subset = coassignment[
                    (coassignment["connectivity_metric"] == metric)
                    & (coassignment["band"] == band)
                    & density_mask(coassignment["density"], density)
                ]

                matrix = np.zeros(
                    (EXPECTED_CHANNELS, EXPECTED_CHANNELS),
                    dtype=float,
                )

                channel_index = {
                    channel: index
                    for index, channel in enumerate(CHANNEL_IDS)
                }

                for row in subset.itertuples(index=False):

                    i = channel_index[int(row.channel_i)]
                    j = channel_index[int(row.channel_j)]

                    value = float(row.coassignment_probability)

                    matrix[i, j] = value
                    matrix[j, i] = value

                matrices[band] = matrix

            for band_a, band_b in combinations(BANDS, 2):

                matrix_a = matrices[band_a]
                matrix_b = matrices[band_b]

                for channel_index, channel_id in enumerate(CHANNEL_IDS):

                    # Exclude the channel itself.
                    mask = np.ones(
                        EXPECTED_CHANNELS,
                        dtype=bool,
                    )

                    mask[channel_index] = False

                    profile_a = matrix_a[channel_index, mask]
                    profile_b = matrix_b[channel_index, mask]

                    records.append({
                        "connectivity_metric": metric,
                        "density": density,
                        "band_a": band_a,
                        "band_b": band_b,
                        "channel_id": channel_id,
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

    print("Channel profile results saved:", output)

    return result


# ============================================================
# 4. ARI HEATMAPS
# ============================================================

def generate_ari_heatmaps(ari_results):

    print("\nGenerating ARI heatmaps...")

    for metric in METRICS:
        for density in DENSITIES:

            subset = ari_results[
                (ari_results["connectivity_metric"] == metric)
                & density_mask(ari_results["density"], density)
            ]

            matrix = np.eye(len(BANDS), dtype=float)

            band_index = {
                band: index
                for index, band in enumerate(BANDS)
            }

            for row in subset.itertuples(index=False):

                i = band_index[row.band_a]
                j = band_index[row.band_b]

                matrix[i, j] = row.adjusted_rand_index
                matrix[j, i] = row.adjusted_rand_index

            plot_similarity_matrix(
                matrix,
                BANDS,
                (
                    f"Cross-frequency community similarity "
                    f"| {metric} | density={density:.0%}"
                ),
                (
                    f"cross_frequency_ari_"
                    f"{metric}_{int(density * 100)}.png"
                ),
                "Adjusted Rand Index",
                vmin=-1,
                vmax=1,
                cmap="coolwarm",
            )


# ============================================================
# 5. CO-ASSIGNMENT SIMILARITY HEATMAPS
# ============================================================

def generate_coassignment_heatmaps(coassignment_results):

    print("\nGenerating co-assignment similarity heatmaps...")

    for metric in METRICS:
        for density in DENSITIES:

            subset = coassignment_results[
                (coassignment_results["connectivity_metric"] == metric)
                & density_mask(coassignment_results["density"], density)
            ]

            matrix = np.eye(len(BANDS), dtype=float)

            band_index = {
                band: index
                for index, band in enumerate(BANDS)
            }

            for row in subset.itertuples(index=False):

                i = band_index[row.band_a]
                j = band_index[row.band_b]

                matrix[i, j] = row.spearman_correlation
                matrix[j, i] = row.spearman_correlation

            plot_similarity_matrix(
                matrix,
                BANDS,
                (
                    f"Co-assignment profile correlation "
                    f"| {metric} | density={density:.0%}"
                ),
                (
                    f"cross_frequency_coassignment_"
                    f"{metric}_{int(density * 100)}.png"
                ),
                "Spearman correlation",
                vmin=-1,
                vmax=1,
                cmap="coolwarm",
            )


# ============================================================
# 6. SUMMARY
# ============================================================

def print_summary(ari_results, coassignment_results,
                  channel_results):

    print("\n" + "=" * 78)
    print("CROSS-FREQUENCY COMMUNITY COMPARISON")
    print("=" * 78)

    print("\nARI SUMMARY:")
    print(
        ari_results.groupby(
            ["connectivity_metric", "density"]
        )["adjusted_rand_index"]
        .agg(["mean", "median", "min", "max"])
        .round(4)
        .to_string()
    )

    print("\nCO-ASSIGNMENT SIMILARITY SUMMARY:")
    print(
        coassignment_results.groupby(
            ["connectivity_metric", "density"]
        )[[
            "spearman_correlation",
            "mean_absolute_difference",
        ]]
        .mean()
        .round(4)
        .to_string()
    )

    print("\nCHANNEL PROFILE SUMMARY:")
    print(
        channel_results.groupby(
            ["connectivity_metric", "density"]
        )[[
            "spearman_correlation",
            "mean_absolute_difference",
        ]]
        .mean()
        .round(4)
        .to_string()
    )

    print("\nMost similar community partitions:")

    top = ari_results.sort_values(
        "adjusted_rand_index",
        ascending=False,
    ).head(10)

    print(top.to_string(index=False))

    print("\nLeast similar community partitions:")

    bottom = ari_results.sort_values(
        "adjusted_rand_index",
        ascending=True,
    ).head(10)

    print(bottom.to_string(index=False))


# ============================================================
# MAIN
# ============================================================

def main():

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("CROSS-FREQUENCY COMMUNITY COMPARISON")
    print("=" * 78)

    nodes, coassignment = load_data()

    validate_data(nodes, coassignment)

    ari_results = calculate_ari(nodes)

    coassignment_results = (
        calculate_coassignment_similarity(coassignment)
    )

    channel_results = calculate_channel_profiles(coassignment)

    generate_ari_heatmaps(ari_results)

    generate_coassignment_heatmaps(coassignment_results)

    print_summary(
        ari_results,
        coassignment_results,
        channel_results,
    )

    print("\n" + "=" * 78)
    print("ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 78)

    print("\nCSV OUTPUTS:")
    print(RESULTS / "cross_frequency_ari.csv")
    print(RESULTS / "cross_frequency_coassignment.csv")
    print(RESULTS / "cross_frequency_channel_profiles.csv")

    print("\nFIGURES:")
    print("8 ARI heatmaps")
    print("8 co-assignment correlation heatmaps")

    print("\nTotal ARI comparisons:", len(ari_results))
    print(
        "Total co-assignment comparisons:",
        len(coassignment_results),
    )
    print(
        "Total channel profile comparisons:",
        len(channel_results),
    )


if __name__ == "__main__":
    main()
