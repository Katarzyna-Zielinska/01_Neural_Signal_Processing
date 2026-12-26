
#!/usr/bin/env python3
"""
26_community_detection.py

Weighted community detection using the Louvain algorithm.

Analysis:
- dwPLI and wPLI connectivity matrices,
- six frequency bands,
- four graph densities,
- 100 Louvain runs per configuration,
- weighted modularity,
- number of detected communities,
- pairwise partition stability using Adjusted Rand Index (ARI),
- node-level community assignments,
- co-assignment matrices.

Only positive finite weights are eligible.
For dwPLI, negative debiased estimates are excluded.

The strongest positive connections are selected at each density.
The resulting graphs are weighted, not binary.
"""

from pathlib import Path
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "results" / "dwpli_connectivity_matrices.npz"
)

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DENSITIES = [0.20, 0.30, 0.40, 0.50]

CONNECTIVITY_METRICS = ["dwPLI", "wPLI"]

N_RUNS = 100
BASE_SEED = 2601

LOUVAIN_RESOLUTION = 1.0


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def decode_strings(values):
    """Decode string arrays."""

    result = []

    for value in values:
        if isinstance(value, bytes):
            result.append(value.decode("utf-8"))
        else:
            result.append(str(value))

    return np.asarray(result, dtype=str)


def build_weighted_graph(matrix, n_nodes, density):
    """
    Build a weighted undirected graph.

    Select the strongest positive finite weights.
    Preserve their original values as edge weights.
    """

    n_possible = n_nodes * (n_nodes - 1) // 2

    target_edges = int(round(density * n_possible))

    upper_i, upper_j = np.triu_indices(n_nodes, k=1)

    weights = matrix[upper_i, upper_j]

    valid = np.isfinite(weights) & (weights > 0)

    edge_i = upper_i[valid]
    edge_j = upper_j[valid]
    edge_weights = weights[valid]

    if len(edge_weights) < target_edges:
        raise ValueError(
            f"Not enough positive edges for density {density:.2f}. "
            f"Available: {len(edge_weights)}, "
            f"required: {target_edges}."
        )

    order = np.argsort(edge_weights)[::-1]

    selected = order[:target_edges]

    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))

    for idx in selected:

        i = int(edge_i[idx])
        j = int(edge_j[idx])

        graph.add_edge(
            i,
            j,
            weight=float(edge_weights[idx]),
        )

    if graph.number_of_edges() != target_edges:
        raise RuntimeError(
            "Incorrect number of edges in weighted graph."
        )

    return graph


def partition_to_labels(partition, n_nodes):
    """Convert Louvain communities into a node-label array."""

    labels = np.full(n_nodes, -1, dtype=int)

    ordered_communities = sorted(
        partition,
        key=lambda community: min(community),
    )

    for community_id, community in enumerate(
        ordered_communities
    ):
        for node in community:
            labels[node] = community_id

    if np.any(labels < 0):
        raise RuntimeError(
            "At least one node has no community assignment."
        )

    return labels


def adjusted_rand_index(labels_a, labels_b):
    """
    Calculate Adjusted Rand Index without external dependencies.
    """

    labels_a = np.asarray(labels_a)
    labels_b = np.asarray(labels_b)

    if len(labels_a) != len(labels_b):
        raise ValueError("Partition lengths do not match.")

    n = len(labels_a)

    contingency = {}

    for a, b in zip(labels_a, labels_b):
        contingency[(a, b)] = (
            contingency.get((a, b), 0) + 1
        )

    counts_a = {}
    counts_b = {}

    for (a, b), count in contingency.items():
        counts_a[a] = counts_a.get(a, 0) + count
        counts_b[b] = counts_b.get(b, 0) + count

    sum_cells = sum(
        comb(count, 2)
        for count in contingency.values()
        if count >= 2
    )

    sum_a = sum(
        comb(count, 2)
        for count in counts_a.values()
        if count >= 2
    )

    sum_b = sum(
        comb(count, 2)
        for count in counts_b.values()
        if count >= 2
    )

    total_pairs = comb(n, 2)

    expected_index = (
        sum_a * sum_b / total_pairs
        if total_pairs > 0
        else 0
    )

    max_index = 0.5 * (sum_a + sum_b)

    denominator = max_index - expected_index

    if denominator == 0:
        return 1.0

    return (
        sum_cells - expected_index
    ) / denominator


def calculate_pairwise_ari(partitions):
    """Calculate mean pairwise ARI across repeated runs."""

    ari_values = []

    for i, j in combinations(range(len(partitions)), 2):

        ari_values.append(
            adjusted_rand_index(
                partitions[i],
                partitions[j],
            )
        )

    return np.asarray(ari_values, dtype=float)


def calculate_coassignment(partitions, n_nodes):
    """
    Calculate the fraction of runs in which each node pair
    belongs to the same community.
    """

    coassignment = np.zeros(
        (n_nodes, n_nodes),
        dtype=float,
    )

    for labels in partitions:

        coassignment += (
            labels[:, None] == labels[None, :]
        )

    coassignment /= len(partitions)

    return coassignment


# ============================================================
# 3. LOAD CONNECTIVITY MATRICES
# ============================================================

print("\nLoading connectivity matrices...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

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
        f"Missing arrays: {missing_keys}"
    )

channel_ids = np.asarray(data["channel_ids"])

channel_locations = decode_strings(
    data["channel_locations"]
)

bands = decode_strings(data["bands"])

matrices_by_metric = {
    "dwPLI": np.asarray(data["dwPLI"], dtype=float),
    "wPLI": np.asarray(data["wPLI"], dtype=float),
}

n_nodes = len(channel_ids)

expected_shape = (
    len(bands),
    n_nodes,
    n_nodes,
)

for metric_name, matrices in matrices_by_metric.items():

    if matrices.shape != expected_shape:
        raise ValueError(
            f"Unexpected shape for {metric_name}: "
            f"{matrices.shape}"
        )

print(f"Channels: {n_nodes}")
print(f"Bands: {list(bands)}")
print(f"Densities: {DENSITIES}")
print(f"Louvain runs per configuration: {N_RUNS}")


# ============================================================
# 4. RUN LOUVAIN COMMUNITY DETECTION
# ============================================================

summary_rows = []
assignment_rows = []
coassignment_rows = []

total_configurations = (
    len(CONNECTIVITY_METRICS)
    * len(bands)
    * len(DENSITIES)
)

configuration = 0

print("\nStarting Louvain community detection...\n")


for metric_name in CONNECTIVITY_METRICS:

    matrices = matrices_by_metric[metric_name]

    for band_idx, band_name in enumerate(bands):

        matrix = matrices[band_idx]

        for density in DENSITIES:

            configuration += 1

            print(
                f"[{configuration}/{total_configurations}] "
                f"{metric_name} | {band_name} | "
                f"density={density:.2f}"
            )

            # ------------------------------------------------
            # 4A. BUILD WEIGHTED GRAPH
            # ------------------------------------------------

            graph = build_weighted_graph(
                matrix=matrix,
                n_nodes=n_nodes,
                density=density,
            )

            # ------------------------------------------------
            # 4B. REPEATED LOUVAIN RUNS
            # ------------------------------------------------

            partitions = []
            modularity_values = []
            community_counts = []

            for run_idx in range(N_RUNS):

                seed = (
                    BASE_SEED
                    + configuration * 1000
                    + run_idx
                )

                partition = nx.community.louvain_communities(
                    graph,
                    weight="weight",
                    resolution=LOUVAIN_RESOLUTION,
                    seed=seed,
                )

                modularity = nx.community.modularity(
                    graph,
                    partition,
                    weight="weight",
                    resolution=LOUVAIN_RESOLUTION,
                )

                labels = partition_to_labels(
                    partition,
                    n_nodes,
                )

                partitions.append(labels)

                modularity_values.append(modularity)

                community_counts.append(len(partition))

                for node_idx, label in enumerate(labels):

                    assignment_rows.append({

                        "connectivity_metric": metric_name,
                        "band": band_name,
                        "density": density,

                        "run": run_idx + 1,

                        "channel_id": channel_ids[node_idx],

                        "channel_location": (
                            channel_locations[node_idx]
                        ),

                        "community": int(label),
                    })

            modularity_values = np.asarray(
                modularity_values,
                dtype=float,
            )

            community_counts = np.asarray(
                community_counts,
                dtype=int,
            )

            # ------------------------------------------------
            # 4C. PARTITION STABILITY
            # ------------------------------------------------

            pairwise_ari = calculate_pairwise_ari(
                partitions
            )

            coassignment = calculate_coassignment(
                partitions,
                n_nodes,
            )

            upper_i, upper_j = np.triu_indices(
                n_nodes,
                k=1,
            )

            mean_pair_coassignment = float(
                np.mean(
                    coassignment[upper_i, upper_j]
                )
            )

            # ------------------------------------------------
            # 4D. CONSENSUS PARTITION
            # ------------------------------------------------

            consensus_graph = nx.Graph()

            consensus_graph.add_nodes_from(
                range(n_nodes)
            )

            for i, j in zip(upper_i, upper_j):

                consensus_graph.add_edge(
                    int(i),
                    int(j),
                    weight=float(coassignment[i, j]),
                )

            consensus_partition = (
                nx.community.louvain_communities(
                    consensus_graph,
                    weight="weight",
                    resolution=LOUVAIN_RESOLUTION,
                    seed=BASE_SEED,
                )
            )

            consensus_labels = partition_to_labels(
                consensus_partition,
                n_nodes,
            )

            for node_idx, label in enumerate(
                consensus_labels
            ):

                assignment_rows.append({

                    "connectivity_metric": metric_name,
                    "band": band_name,
                    "density": density,

                    "run": "consensus",

                    "channel_id": channel_ids[node_idx],

                    "channel_location": (
                        channel_locations[node_idx]
                    ),

                    "community": int(label),
                })

            # ------------------------------------------------
            # 4E. SAVE COASSIGNMENT VALUES
            # ------------------------------------------------

            for i in range(n_nodes):

                for j in range(i + 1, n_nodes):

                    coassignment_rows.append({

                        "connectivity_metric": metric_name,
                        "band": band_name,
                        "density": density,

                        "channel_i": channel_ids[i],
                        "channel_j": channel_ids[j],

                        "coassignment_probability": (
                            coassignment[i, j]
                        ),
                    })

            # ------------------------------------------------
            # 4F. SUMMARY
            # ------------------------------------------------

            summary_rows.append({

                "connectivity_metric": metric_name,
                "band": band_name,
                "density": density,

                "n_nodes": n_nodes,
                "n_edges": graph.number_of_edges(),

                "n_runs": N_RUNS,

                "modularity_mean": float(
                    np.mean(modularity_values)
                ),

                "modularity_sd": float(
                    np.std(modularity_values, ddof=1)
                ),

                "modularity_min": float(
                    np.min(modularity_values)
                ),

                "modularity_max": float(
                    np.max(modularity_values)
                ),

                "communities_mean": float(
                    np.mean(community_counts)
                ),

                "communities_min": int(
                    np.min(community_counts)
                ),

                "communities_max": int(
                    np.max(community_counts)
                ),

                "pairwise_ari_mean": float(
                    np.mean(pairwise_ari)
                ),

                "pairwise_ari_sd": float(
                    np.std(pairwise_ari, ddof=1)
                ),

                "mean_pair_coassignment": (
                    mean_pair_coassignment
                ),

                "consensus_communities": len(
                    consensus_partition
                ),
            })

            print(
                f"    Mean modularity: "
                f"{np.mean(modularity_values):.4f}"
            )

            print(
                f"    Mean number of communities: "
                f"{np.mean(community_counts):.2f}"
            )

            print(
                f"    Mean pairwise ARI: "
                f"{np.mean(pairwise_ari):.4f}"
            )

            print(
                f"    Consensus communities: "
                f"{len(consensus_partition)}"
            )

            print("    Completed.\n")


# ============================================================
# 5. SAVE CSV RESULTS
# ============================================================

summary_df = pd.DataFrame(summary_rows)

assignments_df = pd.DataFrame(assignment_rows)

coassignment_df = pd.DataFrame(coassignment_rows)

summary_file = (
    RESULTS_DIR / "community_detection_summary.csv"
)

assignments_file = (
    RESULTS_DIR / "community_node_assignments.csv"
)

coassignment_file = (
    RESULTS_DIR / "community_coassignment.csv"
)

summary_df.to_csv(
    summary_file,
    index=False,
)

assignments_df.to_csv(
    assignments_file,
    index=False,
)

coassignment_df.to_csv(
    coassignment_file,
    index=False,
)

print("\nCSV results saved:")
print(summary_file)
print(assignments_file)
print(coassignment_file)


# ============================================================
# 6. PLOT MODULARITY BY DENSITY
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

        plt.errorbar(
            band_data["density"],
            band_data["modularity_mean"],
            yerr=band_data["modularity_sd"],
            marker="o",
            capsize=4,
            linewidth=2,
            label=band_name,
        )

    plt.xlabel("Network density")
    plt.ylabel("Weighted modularity Q")
    plt.title(
        f"Louvain modularity - {metric_name}"
    )

    plt.legend(title="Frequency band")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_file = (
        FIGURES_DIR
        / f"community_modularity_{metric_name}.png"
    )

    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Saved: {output_file}")


# ============================================================
# 7. PLOT PARTITION STABILITY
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
            band_data["pairwise_ari_mean"],
            marker="o",
            linewidth=2,
            label=band_name,
        )

    plt.xlabel("Network density")
    plt.ylabel("Mean pairwise adjusted Rand index")
    plt.title(
        f"Louvain partition stability - {metric_name}"
    )

    plt.ylim(-0.05, 1.05)

    plt.legend(title="Frequency band")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_file = (
        FIGURES_DIR
        / f"community_stability_{metric_name}.png"
    )

    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Saved: {output_file}")


# ============================================================
# 8. PLOT CONSENSUS COASSIGNMENT MATRICES
# ============================================================

for metric_name in CONNECTIVITY_METRICS:

    for band_name in bands:

        for density in DENSITIES:

            subset = coassignment_df[
                (coassignment_df["connectivity_metric"] == metric_name)
                & (coassignment_df["band"] == band_name)
                & (
                    np.isclose(
                        coassignment_df["density"],
                        density,
                    )
                )
            ]

            matrix = np.eye(n_nodes, dtype=float)

            id_to_index = {
                channel_id: idx
                for idx, channel_id in enumerate(channel_ids)
            }

            for _, row in subset.iterrows():

                i = id_to_index[row["channel_i"]]
                j = id_to_index[row["channel_j"]]

                value = float(
                    row["coassignment_probability"]
                )

                matrix[i, j] = value
                matrix[j, i] = value

            fig, ax = plt.subplots(figsize=(8, 7))

            image = ax.imshow(
                matrix,
                vmin=0,
                vmax=1,
                aspect="auto",
                interpolation="nearest",
            )

            ax.set_xticks(range(n_nodes))
            ax.set_yticks(range(n_nodes))

            ax.set_xticklabels(
                channel_ids,
                rotation=45,
                ha="right",
            )

            ax.set_yticklabels(channel_ids)

            ax.set_title(
                f"Community co-assignment: "
                f"{metric_name}, {band_name}, "
                f"density={density:.2f}"
            )

            ax.set_xlabel("Channel ID")
            ax.set_ylabel("Channel ID")

            fig.colorbar(
                image,
                ax=ax,
                label="Co-assignment probability",
            )

            fig.tight_layout()

            output_file = (
                FIGURES_DIR
                / (
                    f"community_coassignment_"
                    f"{metric_name}_{band_name}_"
                    f"{int(density * 100)}.png"
                )
            )

            fig.savefig(
                output_file,
                dpi=300,
            )

            plt.close(fig)


# ============================================================
# 9. FINAL REPORT
# ============================================================

if len(summary_df) != total_configurations:
    raise RuntimeError(
        "Unexpected number of completed configurations."
    )

print("\n" + "=" * 75)
print("COMMUNITY DETECTION COMPLETED")
print("=" * 75)

print(f"Configurations: {len(summary_df)}")
print(f"Louvain runs per configuration: {N_RUNS}")
print(f"Node assignments: {len(assignments_df)}")
print(f"Co-assignment records: {len(coassignment_df)}")

print("\nSUMMARY:")
print(
    summary_df[
        [
            "connectivity_metric",
            "band",
            "density",
            "modularity_mean",
            "modularity_sd",
            "communities_mean",
            "pairwise_ari_mean",
            "consensus_communities",
        ]
    ].to_string(index=False)
)

print("\nAnalysis finished successfully.")
