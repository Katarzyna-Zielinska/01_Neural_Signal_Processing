
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from scipy.sparse.csgraph import shortest_path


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

DENSITIES = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
]

EXPECTED_CHANNELS = 10

SELECTED_DENSITY = 0.30


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading connectivity matrices...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(INPUT_PATH)

data = np.load(INPUT_PATH)

required_keys = [
    "channel_ids",
    "bands",
    "dwPLI",
    "wPLI",
]

missing_keys = [
    key for key in required_keys
    if key not in data.files
]

if missing_keys:
    raise ValueError(
        f"Missing NPZ keys: {missing_keys}"
    )

channel_ids = data["channel_ids"]

stored_bands = [
    str(x) for x in data["bands"]
]

dwpli_matrices = data["dwPLI"].astype(float)
wpli_matrices = data["wPLI"].astype(float)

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

if dwpli_matrices.shape != expected_shape:
    raise ValueError(
        f"Unexpected dwPLI shape: {dwpli_matrices.shape}"
    )

if wpli_matrices.shape != expected_shape:
    raise ValueError(
        f"Unexpected wPLI shape: {wpli_matrices.shape}"
    )

if stored_bands != BANDS:
    raise ValueError(
        f"Band order mismatch: {stored_bands}"
    )

print("Data loaded successfully.")
print(f"Channels: {n_channels}")
print(f"Bands: {stored_bands}")
print(f"Matrix shape: {dwpli_matrices.shape}")


# ============================================================
# 3. MATRIX VALIDATION
# ============================================================

def validate_matrix(matrix, band, metric):

    """
    Validate only off-diagonal entries.

    Diagonal values are expected to be NaN because
    self-connections are not analyzed.
    """

    diagonal = np.diag(matrix)

    if not np.all(np.isnan(diagonal)):
        raise ValueError(
            f"Expected NaN diagonal in {band} {metric}"
        )

    off_diagonal_mask = ~np.eye(
        matrix.shape[0],
        dtype=bool
    )

    off_diagonal = matrix[
        off_diagonal_mask
    ]

    if not np.all(np.isfinite(off_diagonal)):
        raise ValueError(
            f"Non-finite off-diagonal values "
            f"in {band} {metric}"
        )

    if not np.allclose(
        matrix,
        matrix.T,
        equal_nan=True,
        atol=1e-6
    ):
        raise ValueError(
            f"Matrix is not symmetric: {band} {metric}"
        )

    return {
        "nan_diagonal": int(
            np.isnan(diagonal).sum()
        ),
        "finite_edges": int(
            np.isfinite(off_diagonal).sum() // 2
        ),
        "negative_edges": int(
            (off_diagonal < 0).sum() // 2
        ),
        "positive_edges": int(
            (off_diagonal > 0).sum() // 2
        ),
    }


print("\nVALIDATING MATRICES...")

validation_rows = []

for index, band in enumerate(BANDS):

    for metric_name, matrices in [
        ("dwPLI", dwpli_matrices),
        ("wPLI", wpli_matrices),
    ]:

        result = validate_matrix(
            matrices[index],
            band,
            metric_name
        )

        validation_rows.append({

            "metric": metric_name,
            "band": band,
            **result

        })

        print(
            f"{band:12s} {metric_name:6s} "
            f"finite edges={result['finite_edges']} "
            f"positive={result['positive_edges']} "
            f"negative={result['negative_edges']}"
        )

validation_df = pd.DataFrame(
    validation_rows
)

validation_df.to_csv(
    RESULTS_DIR / "graph_matrix_validation.csv",
    index=False
)

print("\nAll off-diagonal matrix values validated.")


# ============================================================
# 4. BUILD GRAPH
# ============================================================

def build_graph(matrix, density, channel_ids):

    """
    Construct an undirected weighted graph.

    Only strictly positive off-diagonal weights
    are eligible as edges.

    Negative dwPLI estimates are excluded.
    They are not converted to absolute values.

    Density is defined relative to all possible
    undirected channel pairs.
    """

    n = matrix.shape[0]

    possible_edges = (
        n * (n - 1) // 2
    )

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
            weight=weight
        )

    actual_density = (
        graph.number_of_edges()
        / possible_edges
    )

    return graph, actual_density, len(candidates)


# ============================================================
# 5. WEIGHTED GLOBAL EFFICIENCY
# ============================================================

def calculate_weighted_global_efficiency(graph):

    """
    Stronger edges correspond to shorter path lengths.

    distance = 1 / weight
    """

    n = graph.number_of_nodes()

    if n < 2:
        return np.nan

    distance_matrix = np.full(
        (n, n),
        np.inf,
        dtype=float
    )

    np.fill_diagonal(
        distance_matrix,
        0.0
    )

    for i, j, attributes in graph.edges(data=True):

        weight = attributes["weight"]

        if weight <= 0:
            continue

        distance = 1.0 / weight

        distance_matrix[i, j] = distance
        distance_matrix[j, i] = distance

    shortest_paths = shortest_path(
        distance_matrix,
        directed=False,
        method="D"
    )

    inverse_paths = np.zeros_like(
        shortest_paths
    )

    valid = (
        np.isfinite(shortest_paths)
        & (shortest_paths > 0)
    )

    inverse_paths[valid] = (
        1.0 / shortest_paths[valid]
    )

    return float(
        inverse_paths.sum()
        / (n * (n - 1))
    )


# ============================================================
# 6. GRAPH METRICS
# ============================================================

def calculate_graph_metrics(graph):

    n = graph.number_of_nodes()
    m = graph.number_of_edges()

    possible_edges = (
        n * (n - 1) // 2
    )

    density = (
        m / possible_edges
        if possible_edges
        else np.nan
    )

    weights = [
        attributes["weight"]
        for _, _, attributes
        in graph.edges(data=True)
    ]

    mean_weight = (
        float(np.mean(weights))
        if weights
        else 0.0
    )

    median_weight = (
        float(np.median(weights))
        if weights
        else 0.0
    )

    degree = dict(
        graph.degree()
    )

    node_strength = dict(
        graph.degree(weight="weight")
    )

    clustering = nx.clustering(
        graph,
        weight="weight"
    )

    mean_clustering = float(
        np.mean(list(clustering.values()))
    )

    global_efficiency = (
        calculate_weighted_global_efficiency(
            graph
        )
    )

    if m > 0:

        communities = list(
            nx.community.greedy_modularity_communities(
                graph,
                weight="weight"
            )
        )

        if len(communities) > 1:

            modularity = float(
                nx.community.modularity(
                    graph,
                    communities,
                    weight="weight"
                )
            )

        else:

            modularity = 0.0

    else:

        communities = [
            {node}
            for node in graph.nodes()
        ]

        modularity = np.nan

    return {

        "number_of_nodes": n,
        "number_of_edges": m,
        "density": density,
        "mean_edge_weight": mean_weight,
        "median_edge_weight": median_weight,
        "mean_clustering": mean_clustering,
        "global_efficiency": global_efficiency,
        "modularity": modularity,
        "number_of_communities": len(communities),
        "degree": degree,
        "node_strength": node_strength,
        "clustering": clustering,
        "communities": communities,

    }


# ============================================================
# 7. MAIN ANALYSIS
# ============================================================

print("\nSTARTING GRAPH THEORY ANALYSIS...")

network_rows = []
node_rows = []
community_rows = []

graph_storage = {}

for metric_name, matrices in [
    ("dwPLI", dwpli_matrices),
    ("wPLI", wpli_matrices),
]:

    print(f"\nMETRIC: {metric_name}")

    for band_index, band in enumerate(BANDS):

        matrix = matrices[band_index]

        for density in DENSITIES:

            graph, actual_density, available_edges = (
                build_graph(
                    matrix,
                    density,
                    channel_ids
                )
            )

            metrics = calculate_graph_metrics(
                graph
            )

            graph_storage[
                (metric_name, band, density)
            ] = graph

            network_row = {

                "metric": metric_name,
                "band": band,
                "target_density": density,
                "actual_density": actual_density,
                "available_positive_edges": available_edges,

            }

            for key, value in metrics.items():

                if key not in [
                    "degree",
                    "node_strength",
                    "clustering",
                    "communities",
                ]:

                    network_row[key] = value

            network_rows.append(
                network_row
            )

            for node_index, channel_id in enumerate(
                channel_ids
            ):

                node_rows.append({

                    "metric": metric_name,
                    "band": band,
                    "target_density": density,
                    "channel_id": channel_id,

                    "degree": metrics[
                        "degree"
                    ][node_index],

                    "node_strength": metrics[
                        "node_strength"
                    ][node_index],

                    "clustering": metrics[
                        "clustering"
                    ][node_index],

                })

            for community_index, community in enumerate(
                metrics["communities"]
            ):

                for node_index in community:

                    community_rows.append({

                        "metric": metric_name,
                        "band": band,
                        "target_density": density,
                        "community": community_index,
                        "channel_id": channel_ids[node_index],

                    })

            print(
                f"  {band:12s} "
                f"density={density:.2f} "
                f"edges={metrics['number_of_edges']:2d} "
                f"available={available_edges:2d} "
                f"clustering={metrics['mean_clustering']:.4f} "
                f"efficiency={metrics['global_efficiency']:.4f} "
                f"modularity={metrics['modularity']:.4f}"
            )


# ============================================================
# 8. SAVE TABLES
# ============================================================

network_df = pd.DataFrame(
    network_rows
)

node_df = pd.DataFrame(
    node_rows
)

community_df = pd.DataFrame(
    community_rows
)

network_df.to_csv(
    RESULTS_DIR / "graph_network_metrics.csv",
    index=False
)

node_df.to_csv(
    RESULTS_DIR / "graph_node_metrics.csv",
    index=False
)

community_df.to_csv(
    RESULTS_DIR / "graph_community_membership.csv",
    index=False
)

print("\nCSV FILES SAVED.")


# ============================================================
# 9. GLOBAL METRIC FIGURES
# ============================================================

print("\nGENERATING GLOBAL METRIC FIGURES...")

global_metrics = [
    "mean_clustering",
    "global_efficiency",
    "modularity",
]

for metric in global_metrics:

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 10),
        constrained_layout=True
    )

    axes = axes.flatten()

    for index, band in enumerate(BANDS):

        ax = axes[index]

        for metric_name in ["dwPLI", "wPLI"]:

            subset = network_df[
                (network_df["band"] == band)
                & (network_df["metric"] == metric_name)
            ].sort_values(
                "target_density"
            )

            ax.plot(
                subset["target_density"],
                subset[metric],
                marker="o",
                label=metric_name
            )

        ax.set_title(
            band.replace("_", " ").capitalize()
        )

        ax.set_xlabel(
            "Target network density"
        )

        ax.set_ylabel(
            metric.replace("_", " ").capitalize()
        )

        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"Graph Metric: {metric}",
        fontsize=16
    )

    figure_path = (
        FIGURES_DIR
        / f"graph_{metric}.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {figure_path}")


# ============================================================
# 10. NODE STRENGTH HEATMAP
# ============================================================

print("\nGENERATING NODE STRENGTH HEATMAP...")

fig, axes = plt.subplots(
    2,
    3,
    figsize=(17, 10),
    constrained_layout=True
)

axes = axes.flatten()

for index, band in enumerate(BANDS):

    ax = axes[index]

    subset = node_df[
        (node_df["band"] == band)
        & (node_df["metric"] == "dwPLI")
        & (
            node_df["target_density"]
            == SELECTED_DENSITY
        )
    ]

    pivot = subset.pivot(
        index="channel_id",
        columns="metric",
        values="node_strength"
    )

    image = ax.imshow(
        pivot.to_numpy(),
        aspect="auto",
        cmap="viridis"
    )

    ax.set_title(
        band.replace("_", " ").capitalize()
    )

    ax.set_ylabel("Channel")
    ax.set_xticks([0])
    ax.set_xticklabels(["Strength"])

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
    "Node Strength Across Frequency Bands "
    f"(dwPLI, density={SELECTED_DENSITY:.2f})"
)

figure_path = (
    FIGURES_DIR
    / "graph_node_strength.png"
)

fig.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Saved: {figure_path}")


# ============================================================
# 11. NETWORK VISUALIZATIONS
# ============================================================

print("\nGENERATING NETWORK VISUALIZATIONS...")

fig, axes = plt.subplots(
    2,
    3,
    figsize=(17, 12),
    constrained_layout=True
)

axes = axes.flatten()

for index, band in enumerate(BANDS):

    ax = axes[index]

    graph = graph_storage[
        ("dwPLI", band, SELECTED_DENSITY)
    ]

    positions = nx.circular_layout(graph)

    weights = [
        graph[u][v]["weight"]
        for u, v in graph.edges()
    ]

    if weights:

        maximum_weight = max(weights)

        widths = [
            0.5 + 4.0 * weight / maximum_weight
            for weight in weights
        ]

    else:

        widths = []

    nx.draw_networkx_nodes(
        graph,
        positions,
        ax=ax,
        node_size=700
    )

    nx.draw_networkx_labels(
        graph,
        positions,
        labels={
            i: str(channel_ids[i])
            for i in graph.nodes()
        },
        font_size=8,
        ax=ax
    )

    nx.draw_networkx_edges(
        graph,
        positions,
        width=widths,
        alpha=0.7,
        ax=ax
    )

    ax.set_title(
        band.replace("_", " ").capitalize()
    )

    ax.axis("off")

fig.suptitle(
    "Functional Networks Based on dwPLI "
    f"(density={SELECTED_DENSITY:.2f})"
)

figure_path = (
    FIGURES_DIR
    / "graph_network_examples.png"
)

fig.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Saved: {figure_path}")


# ============================================================
# 12. FINAL VALIDATION
# ============================================================

print("\nFINAL VALIDATION")

expected_network_rows = (
    2 * len(BANDS) * len(DENSITIES)
)

expected_node_rows = (
    expected_network_rows * n_channels
)

print(
    f"Expected network rows: {expected_network_rows}"
)

print(
    f"Actual network rows: {len(network_df)}"
)

print(
    f"Expected node rows: {expected_node_rows}"
)

print(
    f"Actual node rows: {len(node_df)}"
)

if len(network_df) != expected_network_rows:
    raise RuntimeError(
        "Unexpected number of network rows."
    )

if len(node_df) != expected_node_rows:
    raise RuntimeError(
        "Unexpected number of node rows."
    )

print("\n" + "=" * 65)
print("GRAPH THEORY ANALYSIS COMPLETED")
print("=" * 65)

print(f"Channels: {n_channels}")
print(f"Bands: {len(BANDS)}")
print(f"Densities: {DENSITIES}")

print("\nGenerated files:")

print("- results/graph_matrix_validation.csv")
print("- results/graph_network_metrics.csv")
print("- results/graph_node_metrics.csv")
print("- results/graph_community_membership.csv")

print("- results/figures/graph_mean_clustering.png")
print("- results/figures/graph_global_efficiency.png")
print("- results/figures/graph_modularity.png")
print("- results/figures/graph_node_strength.png")
print("- results/figures/graph_network_examples.png")

print("=" * 65)
