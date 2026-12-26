
#!/usr/bin/env python3
"""
22_small_world_analysis.py

Exploratory comparison of binary functional connectivity graphs
against a fixed-edge-count random graph null model: G(n,m).

The random graphs preserve:
- number of nodes (n),
- number of edges (m).

They do NOT preserve:
- node degree sequence,
- edge weights,
- electrode geometry or spatial constraints.

Metrics:
- average clustering coefficient,
- global efficiency,
- number of connected components,
- largest connected component fraction.

The analysis is exploratory. It does not by itself establish
that the observed networks are small-world networks.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "results"
    / "dwpli_connectivity_matrices.npz"
)

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DENSITIES = [0.20, 0.30, 0.40, 0.50]

CONNECTIVITY_METRICS = ["dwPLI", "wPLI"]

N_RANDOM = 200
RANDOM_SEED = 42

# Expected number of edges is calculated from:
# density * number of all possible undirected edges.


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def decode_strings(values):
    """Decode string arrays loaded from an NPZ file."""

    decoded = []

    for value in values:
        if isinstance(value, bytes):
            decoded.append(value.decode("utf-8"))
        else:
            decoded.append(str(value))

    return np.asarray(decoded, dtype=str)


def calculate_graph_metrics(graph):
    """Calculate binary graph metrics."""

    n_components = nx.number_connected_components(graph)

    components = list(nx.connected_components(graph))

    largest_component_size = max(
        len(component) for component in components
    )

    largest_component_fraction = (
        largest_component_size / graph.number_of_nodes()
    )

    return {
        "clustering": nx.average_clustering(graph),
        "global_efficiency": nx.global_efficiency(graph),
        "n_components": n_components,
        "largest_component_fraction": largest_component_fraction,
    }


def build_observed_graph(matrix, n_nodes, density):
    """
    Build a binary graph using the strongest positive weights.

    Only positive, finite upper-triangle values are eligible.
    The graph contains the requested number of strongest edges.
    """

    possible_edges = n_nodes * (n_nodes - 1) // 2

    target_edges = int(round(density * possible_edges))

    upper_i, upper_j = np.triu_indices(n_nodes, k=1)

    weights = matrix[upper_i, upper_j]

    valid_mask = np.isfinite(weights) & (weights > 0)

    eligible_i = upper_i[valid_mask]
    eligible_j = upper_j[valid_mask]
    eligible_weights = weights[valid_mask]

    if len(eligible_weights) < target_edges:
        raise ValueError(
            f"Not enough positive edges for density {density:.2f}. "
            f"Required: {target_edges}; "
            f"available: {len(eligible_weights)}."
        )

    # Sort eligible edges by descending weight.
    order = np.argsort(eligible_weights)[::-1]

    selected_indices = order[:target_edges]

    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))

    for idx in selected_indices:
        i = int(eligible_i[idx])
        j = int(eligible_j[idx])

        graph.add_edge(i, j)

    if graph.number_of_edges() != target_edges:
        raise RuntimeError(
            "Observed graph does not contain the expected "
            "number of edges."
        )

    return graph


def generate_gnm_random_graph(
    n_nodes,
    n_edges,
    all_possible_edges,
    rng,
):
    """
    Generate one uniform fixed-edge-count random graph G(n,m).

    Exactly n_nodes nodes and n_edges unique undirected edges
    are included. Self-loops and duplicate edges are impossible.
    """

    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))

    selected_indices = rng.choice(
        len(all_possible_edges),
        size=n_edges,
        replace=False,
    )

    selected_edges = [
        all_possible_edges[int(idx)]
        for idx in selected_indices
    ]

    graph.add_edges_from(selected_edges)

    if graph.number_of_nodes() != n_nodes:
        raise RuntimeError("Incorrect number of nodes in random graph.")

    if graph.number_of_edges() != n_edges:
        raise RuntimeError("Incorrect number of edges in random graph.")

    return graph


def calculate_z_score(observed, random_values):
    """Calculate a descriptive standardized difference."""

    random_mean = float(np.mean(random_values))
    random_sd = float(np.std(random_values, ddof=1))

    if random_sd == 0:
        return np.nan

    return (observed - random_mean) / random_sd


# ============================================================
# 3. LOAD CONNECTIVITY MATRICES
# ============================================================

print("\nLoading connectivity matrices...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

data = np.load(INPUT_FILE, allow_pickle=True)

required_keys = [
    "channel_ids",
    "channel_locations",
    "bands",
    "dwPLI",
    "wPLI",
]

missing_keys = [
    key for key in required_keys
    if key not in data.files
]

if missing_keys:
    raise KeyError(
        f"Missing arrays in NPZ file: {missing_keys}"
    )

channel_ids = np.asarray(data["channel_ids"])
channel_locations = decode_strings(data["channel_locations"])
bands = decode_strings(data["bands"])

n_nodes = len(channel_ids)

dwpli_matrices = np.asarray(data["dwPLI"], dtype=float)
wpli_matrices = np.asarray(data["wPLI"], dtype=float)

expected_shape = (len(bands), n_nodes, n_nodes)

if dwpli_matrices.shape != expected_shape:
    raise ValueError(
        f"Unexpected dwPLI shape: {dwpli_matrices.shape}; "
        f"expected {expected_shape}"
    )

if wpli_matrices.shape != expected_shape:
    raise ValueError(
        f"Unexpected wPLI shape: {wpli_matrices.shape}; "
        f"expected {expected_shape}"
    )

print(f"Number of channels: {n_nodes}")
print(f"Frequency bands: {list(bands)}")
print(f"Connectivity metrics: {CONNECTIVITY_METRICS}")
print(f"Densities: {DENSITIES}")
print(f"Random networks per configuration: {N_RANDOM}")


# ============================================================
# 4. PREPARE ALL POSSIBLE UNDIRECTED EDGES
# ============================================================

all_possible_edges = [
    (i, j)
    for i in range(n_nodes)
    for j in range(i + 1, n_nodes)
]

n_possible_edges = len(all_possible_edges)

print(f"\nAll possible undirected edges: {n_possible_edges}")


# ============================================================
# 5. RANDOM NUMBER GENERATOR
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# 6. RUN SMALL-WORLD NULL MODEL ANALYSIS
# ============================================================

summary_rows = []
random_rows = []

total_configurations = (
    len(CONNECTIVITY_METRICS)
    * len(bands)
    * len(DENSITIES)
)

configuration_number = 0

print("\nStarting G(n,m) random network analysis...\n")


for metric_name in CONNECTIVITY_METRICS:

    if metric_name == "dwPLI":
        matrices = dwpli_matrices
    else:
        matrices = wpli_matrices

    for band_idx, band_name in enumerate(bands):

        matrix = matrices[band_idx]

        for density in DENSITIES:

            configuration_number += 1

            print(
                f"[{configuration_number}/{total_configurations}] "
                f"{metric_name} | {band_name} | "
                f"density={density:.2f}"
            )

            # ------------------------------------------------
            # 6A. OBSERVED GRAPH
            # ------------------------------------------------

            observed_graph = build_observed_graph(
                matrix=matrix,
                n_nodes=n_nodes,
                density=density,
            )

            observed_metrics = calculate_graph_metrics(
                observed_graph
            )

            n_edges = observed_graph.number_of_edges()

            # ------------------------------------------------
            # 6B. RANDOM G(n,m) NETWORKS
            # ------------------------------------------------

            random_clustering = []
            random_efficiency = []
            random_components = []
            random_largest_component = []

            for random_idx in range(N_RANDOM):

                random_graph = generate_gnm_random_graph(
                    n_nodes=n_nodes,
                    n_edges=n_edges,
                    all_possible_edges=all_possible_edges,
                    rng=rng,
                )

                random_metrics = calculate_graph_metrics(
                    random_graph
                )

                random_clustering.append(
                    random_metrics["clustering"]
                )

                random_efficiency.append(
                    random_metrics["global_efficiency"]
                )

                random_components.append(
                    random_metrics["n_components"]
                )

                random_largest_component.append(
                    random_metrics["largest_component_fraction"]
                )

                random_rows.append({
                    "connectivity_metric": metric_name,
                    "band": band_name,
                    "density": density,
                    "random_network": random_idx + 1,
                    "n_nodes": n_nodes,
                    "n_edges": n_edges,
                    "clustering": random_metrics["clustering"],
                    "global_efficiency": (
                        random_metrics["global_efficiency"]
                    ),
                    "n_components": random_metrics["n_components"],
                    "largest_component_fraction": (
                        random_metrics["largest_component_fraction"]
                    ),
                })

            random_clustering = np.asarray(random_clustering)
            random_efficiency = np.asarray(random_efficiency)

            random_components = np.asarray(random_components)
            random_largest_component = np.asarray(
                random_largest_component
            )

            # ------------------------------------------------
            # 6C. RANDOM DISTRIBUTION SUMMARIES
            # ------------------------------------------------

            mean_random_clustering = float(
                np.mean(random_clustering)
            )

            mean_random_efficiency = float(
                np.mean(random_efficiency)
            )

            sd_random_clustering = float(
                np.std(random_clustering, ddof=1)
            )

            sd_random_efficiency = float(
                np.std(random_efficiency, ddof=1)
            )

            # ------------------------------------------------
            # 6D. OBSERVED / RANDOM MEAN RATIOS
            # ------------------------------------------------

            if mean_random_clustering > 0:
                clustering_ratio = (
                    observed_metrics["clustering"]
                    / mean_random_clustering
                )
            else:
                clustering_ratio = np.nan

            if mean_random_efficiency > 0:
                efficiency_ratio = (
                    observed_metrics["global_efficiency"]
                    / mean_random_efficiency
                )
            else:
                efficiency_ratio = np.nan

            # ------------------------------------------------
            # 6E. DESCRIPTIVE Z-SCORES
            # ------------------------------------------------

            clustering_z = calculate_z_score(
                observed_metrics["clustering"],
                random_clustering,
            )

            efficiency_z = calculate_z_score(
                observed_metrics["global_efficiency"],
                random_efficiency,
            )

            # ------------------------------------------------
            # 6F. SAVE CONFIGURATION SUMMARY
            # ------------------------------------------------

            summary_rows.append({

                "connectivity_metric": metric_name,
                "band": band_name,
                "density": density,

                "n_nodes": n_nodes,
                "n_edges": n_edges,

                "observed_clustering": (
                    observed_metrics["clustering"]
                ),

                "random_mean_clustering": (
                    mean_random_clustering
                ),

                "random_sd_clustering": (
                    sd_random_clustering
                ),

                "clustering_ratio": clustering_ratio,

                "clustering_z_score": clustering_z,

                "observed_global_efficiency": (
                    observed_metrics["global_efficiency"]
                ),

                "random_mean_global_efficiency": (
                    mean_random_efficiency
                ),

                "random_sd_global_efficiency": (
                    sd_random_efficiency
                ),

                "efficiency_ratio": efficiency_ratio,

                "efficiency_z_score": efficiency_z,

                "observed_n_components": (
                    observed_metrics["n_components"]
                ),

                "observed_largest_component_fraction": (
                    observed_metrics["largest_component_fraction"]
                ),

                "random_mean_n_components": float(
                    np.mean(random_components)
                ),

                "random_mean_largest_component_fraction": float(
                    np.mean(random_largest_component)
                ),

                "n_random_networks": N_RANDOM,
            })

            print(
                f"    Observed clustering: "
                f"{observed_metrics['clustering']:.4f}"
            )

            print(
                f"    Random mean clustering: "
                f"{mean_random_clustering:.4f}"
            )

            print(
                f"    Clustering ratio: "
                f"{clustering_ratio:.4f}"
            )

            print(
                f"    Observed efficiency: "
                f"{observed_metrics['global_efficiency']:.4f}"
            )

            print(
                f"    Random mean efficiency: "
                f"{mean_random_efficiency:.4f}"
            )

            print(
                f"    Efficiency ratio: "
                f"{efficiency_ratio:.4f}"
            )

            print(
                f"    Observed components: "
                f"{observed_metrics['n_components']}"
            )

            print("    Completed.\n")


# ============================================================
# 7. CREATE DATAFRAMES
# ============================================================

summary_df = pd.DataFrame(summary_rows)
random_df = pd.DataFrame(random_rows)

if len(summary_df) != total_configurations:
    raise RuntimeError(
        "Unexpected number of completed configurations."
    )

expected_random_rows = total_configurations * N_RANDOM

if len(random_df) != expected_random_rows:
    raise RuntimeError(
        f"Expected {expected_random_rows} random networks, "
        f"obtained {len(random_df)}."
    )


# ============================================================
# 8. SAVE RESULTS
# ============================================================

summary_file = RESULTS_DIR / "small_world_summary.csv"

random_file = RESULTS_DIR / "small_world_random_networks.csv"

summary_df.to_csv(summary_file, index=False)

random_df.to_csv(random_file, index=False)

print("\nResults saved:")
print(summary_file)
print(random_file)


# ============================================================
# 9. PLOT CLUSTERING RATIOS
# ============================================================

for metric_name in CONNECTIVITY_METRICS:

    subset = summary_df[
        summary_df["connectivity_metric"] == metric_name
    ]

    plt.figure(figsize=(10, 6))

    for band_name in bands:

        band_data = subset[
            subset["band"] == band_name
        ].sort_values("density")

        plt.plot(
            band_data["density"],
            band_data["clustering_ratio"],
            marker="o",
            linewidth=2,
            label=band_name,
        )

    plt.axhline(
        y=1,
        linestyle="--",
        linewidth=1,
        label="Random network reference",
    )

    plt.xlabel("Network density")
    plt.ylabel("Observed / random mean clustering")
    plt.title(
        f"Clustering ratio relative to G(n,m) - {metric_name}"
    )

    plt.legend(title="Frequency band")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_file = (
        FIGURES_DIR
        / f"small_world_clustering_ratio_{metric_name}.png"
    )

    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Saved: {output_file}")


# ============================================================
# 10. PLOT GLOBAL EFFICIENCY RATIOS
# ============================================================

for metric_name in CONNECTIVITY_METRICS:

    subset = summary_df[
        summary_df["connectivity_metric"] == metric_name
    ]

    plt.figure(figsize=(10, 6))

    for band_name in bands:

        band_data = subset[
            subset["band"] == band_name
        ].sort_values("density")

        plt.plot(
            band_data["density"],
            band_data["efficiency_ratio"],
            marker="o",
            linewidth=2,
            label=band_name,
        )

    plt.axhline(
        y=1,
        linestyle="--",
        linewidth=1,
        label="Random network reference",
    )

    plt.xlabel("Network density")
    plt.ylabel("Observed / random mean global efficiency")
    plt.title(
        f"Global efficiency ratio relative to G(n,m) - "
        f"{metric_name}"
    )

    plt.legend(title="Frequency band")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_file = (
        FIGURES_DIR
        / f"small_world_efficiency_ratio_{metric_name}.png"
    )

    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Saved: {output_file}")


# ============================================================
# 11. PLOT DESCRIPTIVE Z-SCORES
# ============================================================

for metric_name in CONNECTIVITY_METRICS:

    subset = summary_df[
        summary_df["connectivity_metric"] == metric_name
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
    )

    for band_name in bands:

        band_data = subset[
            subset["band"] == band_name
        ].sort_values("density")

        axes[0].plot(
            band_data["density"],
            band_data["clustering_z_score"],
            marker="o",
            linewidth=2,
            label=band_name,
        )

        axes[1].plot(
            band_data["density"],
            band_data["efficiency_z_score"],
            marker="o",
            linewidth=2,
            label=band_name,
        )

    axes[0].axhline(
        y=0,
        linestyle="--",
        linewidth=1,
    )

    axes[1].axhline(
        y=0,
        linestyle="--",
        linewidth=1,
    )

    axes[0].set_title("Clustering z-score")
    axes[1].set_title("Global efficiency z-score")

    for ax in axes:
        ax.set_xlabel("Network density")
        ax.set_ylabel("Descriptive z-score")
        ax.grid(alpha=0.3)

    axes[1].legend(title="Frequency band")

    fig.suptitle(
        f"Observed vs G(n,m) random networks - {metric_name}"
    )

    fig.tight_layout()

    output_file = (
        FIGURES_DIR
        / f"small_world_zscores_{metric_name}.png"
    )

    fig.savefig(output_file, dpi=300)
    plt.close(fig)

    print(f"Saved: {output_file}")


# ============================================================
# 12. PRINT FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SMALL-WORLD ANALYSIS COMPLETED")
print("=" * 70)

print(f"Configurations completed: {len(summary_df)}")
print(f"Random networks generated: {len(random_df)}")
print(f"Random networks per configuration: {N_RANDOM}")

print("\nClustering ratios:")
print(
    summary_df[
        [
            "connectivity_metric",
            "band",
            "density",
            "clustering_ratio",
        ]
    ].to_string(index=False)
)

print("\nGlobal efficiency ratios:")
print(
    summary_df[
        [
            "connectivity_metric",
            "band",
            "density",
            "efficiency_ratio",
        ]
    ].to_string(index=False)
)

print("\nAnalysis finished successfully.")
