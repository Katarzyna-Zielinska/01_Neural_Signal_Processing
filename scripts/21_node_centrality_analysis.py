
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from scipy.stats import spearmanr


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    "/mnt/e/Neuroinformatics/P1_Neural_Signal_Processing"
)

INPUT_PATH = (
    PROJECT_DIR
    / "results"
    / "dwpli_connectivity_matrices.npz"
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

METRICS = ["dwPLI", "wPLI"]

DENSITIES = [0.20, 0.30, 0.40, 0.50]

SELECTED_DENSITY = 0.30

EXPECTED_CHANNELS = 10


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading connectivity matrices...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(INPUT_PATH)

data = np.load(INPUT_PATH)

channel_ids = data["channel_ids"]
stored_bands = [str(x) for x in data["bands"]]

matrices = {
    "dwPLI": data["dwPLI"].astype(float),
    "wPLI": data["wPLI"].astype(float),
}

n_channels = len(channel_ids)

if n_channels != EXPECTED_CHANNELS:
    raise ValueError(
        f"Expected {EXPECTED_CHANNELS} channels, "
        f"found {n_channels}"
    )

expected_shape = (
    len(BANDS),
    n_channels,
    n_channels,
)

for metric_name, matrix_array in matrices.items():

    if matrix_array.shape != expected_shape:
        raise ValueError(
            f"Unexpected shape for {metric_name}: "
            f"{matrix_array.shape}"
        )

if stored_bands != BANDS:
    raise ValueError(
        f"Unexpected frequency band order: {stored_bands}"
    )

print("Data loaded successfully.")
print(f"Channels: {n_channels}")
print(f"Bands: {BANDS}")


# ============================================================
# 3. GRAPH CONSTRUCTION
# ============================================================

def build_graph(matrix, density):

    n = matrix.shape[0]

    possible_edges = n * (n - 1) // 2

    candidates = []

    for i in range(n):

        for j in range(i + 1, n):

            weight = float(matrix[i, j])

            if np.isfinite(weight) and weight > 0:

                candidates.append(
                    (i, j, weight)
                )

    candidates.sort(
        key=lambda item: item[2],
        reverse=True
    )

    requested_edges = int(
        round(density * possible_edges)
    )

    selected_edges = candidates[
        :requested_edges
    ]

    graph = nx.Graph()

    for index, channel_id in enumerate(channel_ids):

        graph.add_node(
            index,
            channel_id=str(channel_id)
        )

    for i, j, weight in selected_edges:

        graph.add_edge(
            i,
            j,
            weight=weight,
            distance=1.0 / weight
        )

    return graph, len(candidates)


# ============================================================
# 4. CENTRALITY CALCULATIONS
# ============================================================

def calculate_centrality(graph):

    n = graph.number_of_nodes()

    # Degree centrality
    degree = nx.degree_centrality(graph)

    # Weighted strength
    strength = dict(
        graph.degree(weight="weight")
    )

    # Betweenness centrality using inverse edge weights
    betweenness = nx.betweenness_centrality(
        graph,
        normalized=True,
        weight="distance"
    )

    # Closeness centrality using inverse edge weights
    closeness = nx.closeness_centrality(
        graph,
        distance="distance"
    )

    # Eigenvector centrality
    try:

        eigenvector = nx.eigenvector_centrality(
            graph,
            max_iter=5000,
            tol=1e-8,
            weight="weight"
        )

    except nx.PowerIterationFailedConvergence:

        eigenvector = {
            node: np.nan
            for node in graph.nodes()
        }

    return {
        "degree_centrality": degree,
        "strength": strength,
        "betweenness": betweenness,
        "closeness": closeness,
        "eigenvector": eigenvector,
    }


# ============================================================
# 5. ANALYSIS
# ============================================================

print("\nSTARTING NODE CENTRALITY ANALYSIS...")

centrality_rows = []
network_rows = []

for metric_name in METRICS:

    print(f"\nMETRIC: {metric_name}")

    matrix_array = matrices[metric_name]

    for band_index, band in enumerate(BANDS):

        matrix = matrix_array[band_index]

        for density in DENSITIES:

            graph, available_edges = build_graph(
                matrix,
                density
            )

            centralities = calculate_centrality(
                graph
            )

            for node_index, channel_id in enumerate(
                channel_ids
            ):

                row = {

                    "metric": metric_name,
                    "band": band,
                    "density": density,
                    "channel_id": channel_id,

                }

                for centrality_name, values in (
                    centralities.items()
                ):

                    row[centrality_name] = values[
                        node_index
                    ]

                centrality_rows.append(row)

            network_rows.append({

                "metric": metric_name,
                "band": band,
                "density": density,

                "number_of_nodes": graph.number_of_nodes(),

                "number_of_edges": graph.number_of_edges(),

                "available_positive_edges": available_edges,

                "number_of_components": (
                    nx.number_connected_components(graph)
                ),

                "largest_component_size": max(
                    len(component)
                    for component in nx.connected_components(graph)
                ),

            })

            print(
                f"  {band:12s} "
                f"density={density:.2f} "
                f"edges={graph.number_of_edges():2d} "
                f"components="
                f"{nx.number_connected_components(graph)}"
            )


# ============================================================
# 6. SAVE RESULTS
# ============================================================

centrality_df = pd.DataFrame(
    centrality_rows
)

network_df = pd.DataFrame(
    network_rows
)

centrality_path = (
    RESULTS_DIR
    / "node_centrality_results.csv"
)

network_path = (
    RESULTS_DIR
    / "node_centrality_network_structure.csv"
)

centrality_df.to_csv(
    centrality_path,
    index=False
)

network_df.to_csv(
    network_path,
    index=False
)

print("\nCentrality results saved.")
print(centrality_path)

print("Network structure saved.")
print(network_path)


# ============================================================
# 7. CENTRALITY RANKINGS
# ============================================================

print("\nGENERATING CENTRALITY RANKINGS...")

ranking_rows = []

centrality_columns = [
    "degree_centrality",
    "strength",
    "betweenness",
    "closeness",
    "eigenvector",
]

for metric_name in METRICS:

    for band in BANDS:

        subset = centrality_df[
            (centrality_df["metric"] == metric_name)
            & (centrality_df["band"] == band)
            & (
                centrality_df["density"]
                == SELECTED_DENSITY
            )
        ].copy()

        for centrality_name in centrality_columns:

            subset["rank"] = subset[
                centrality_name
            ].rank(
                ascending=False,
                method="average"
            )

            for _, row in subset.iterrows():

                ranking_rows.append({

                    "metric": metric_name,
                    "band": band,
                    "density": SELECTED_DENSITY,
                    "centrality": centrality_name,
                    "channel_id": row["channel_id"],
                    "value": row[centrality_name],
                    "rank": row["rank"],

                })

ranking_df = pd.DataFrame(
    ranking_rows
)

ranking_path = (
    RESULTS_DIR
    / "node_centrality_rankings.csv"
)

ranking_df.to_csv(
    ranking_path,
    index=False
)

print(f"Saved: {ranking_path}")


# ============================================================
# 8. RANK STABILITY ACROSS DENSITIES
# ============================================================

print("\nCALCULATING RANK STABILITY...")

stability_rows = []

for metric_name in METRICS:

    for band in BANDS:

        for centrality_name in centrality_columns:

            pivot = centrality_df[
                (centrality_df["metric"] == metric_name)
                & (centrality_df["band"] == band)
            ].pivot(
                index="channel_id",
                columns="density",
                values=centrality_name
            )

            for density_a, density_b in [
                (0.20, 0.30),
                (0.30, 0.40),
                (0.40, 0.50),
                (0.20, 0.50),
            ]:

                values_a = pivot[density_a]
                values_b = pivot[density_b]

                valid = (
                    values_a.notna()
                    & values_b.notna()
                )

                if valid.sum() >= 3:

                    rank_a = values_a[valid].rank(
                        ascending=False,
                        method="average"
                    )

                    rank_b = values_b[valid].rank(
                        ascending=False,
                        method="average"
                    )

                    correlation, p_value = spearmanr(
                        rank_a,
                        rank_b
                    )

                else:

                    correlation = np.nan
                    p_value = np.nan

                stability_rows.append({

                    "metric": metric_name,
                    "band": band,
                    "centrality": centrality_name,

                    "density_a": density_a,
                    "density_b": density_b,

                    "spearman_rank_correlation": correlation,
                    "p_value": p_value,

                    "number_of_channels": int(valid.sum()),

                })

stability_df = pd.DataFrame(
    stability_rows
)

stability_path = (
    RESULTS_DIR
    / "node_centrality_rank_stability.csv"
)

stability_df.to_csv(
    stability_path,
    index=False
)

print(f"Saved: {stability_path}")


# ============================================================
# 9. CENTRALITY HEATMAPS
# ============================================================

print("\nGENERATING CENTRALITY HEATMAPS...")

for metric_name in METRICS:

    for centrality_name in centrality_columns:

        fig, axes = plt.subplots(
            2,
            3,
            figsize=(17, 10),
            constrained_layout=True
        )

        axes = axes.flatten()

        for index, band in enumerate(BANDS):

            ax = axes[index]

            subset = centrality_df[
                (centrality_df["metric"] == metric_name)
                & (centrality_df["band"] == band)
            ]

            pivot = subset.pivot(
                index="channel_id",
                columns="density",
                values=centrality_name
            )

            image = ax.imshow(
                pivot.to_numpy(),
                aspect="auto",
                cmap="viridis"
            )

            ax.set_title(
                band.replace("_", " ").capitalize()
            )

            ax.set_xlabel(
                "Network density"
            )

            ax.set_ylabel(
                "Channel"
            )

            ax.set_xticks(
                range(len(pivot.columns))
            )

            ax.set_xticklabels(
                [
                    f"{x:.1f}"
                    for x in pivot.columns
                ]
            )

            ax.set_yticks(
                range(len(pivot.index))
            )

            ax.set_yticklabels(
                pivot.index,
                fontsize=8
            )

            fig.colorbar(
                image,
                ax=ax,
                shrink=0.8
            )

        fig.suptitle(
            f"{metric_name}: {centrality_name}",
            fontsize=15
        )

        figure_path = (
            FIGURES_DIR
            / f"centrality_{metric_name}_{centrality_name}.png"
        )

        fig.savefig(
            figure_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Saved: {figure_path}")


# ============================================================
# 10. TOP CHANNELS AT SELECTED DENSITY
# ============================================================

print("\nTOP CHANNELS AT 30% DENSITY")

for metric_name in METRICS:

    for band in BANDS:

        subset = centrality_df[
            (centrality_df["metric"] == metric_name)
            & (centrality_df["band"] == band)
            & (
                centrality_df["density"]
                == SELECTED_DENSITY
            )
        ].copy()

        subset = subset.sort_values(
            "strength",
            ascending=False
        )

        print(
            f"\n{metric_name} | {band}"
        )

        print(
            subset[
                [
                    "channel_id",
                    "degree_centrality",
                    "strength",
                    "betweenness",
                    "closeness",
                    "eigenvector",
                ]
            ].head(5).to_string(index=False)
        )


# ============================================================
# 11. FINAL VALIDATION
# ============================================================

expected_rows = (
    len(METRICS)
    * len(BANDS)
    * len(DENSITIES)
    * n_channels
)

print("\nFINAL VALIDATION")

print(f"Expected centrality rows: {expected_rows}")
print(f"Actual centrality rows: {len(centrality_df)}")

if len(centrality_df) != expected_rows:

    raise RuntimeError(
        "Unexpected number of centrality rows."
    )

if centrality_df["channel_id"].isna().any():

    raise RuntimeError(
        "Missing channel IDs in results."
    )

print("\n" + "=" * 65)
print("NODE CENTRALITY ANALYSIS COMPLETED")
print("=" * 65)

print(f"Channels: {n_channels}")
print(f"Bands: {len(BANDS)}")
print(f"Metrics: {METRICS}")
print(f"Densities: {DENSITIES}")

print("\nGenerated files:")

print("- results/node_centrality_results.csv")
print("- results/node_centrality_network_structure.csv")
print("- results/node_centrality_rankings.csv")
print("- results/node_centrality_rank_stability.csv")

print("- results/figures/centrality_*.png")

print("=" * 65)
