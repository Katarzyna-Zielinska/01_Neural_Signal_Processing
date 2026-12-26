
#!/usr/bin/env python3
"""
28_community_network_visualization.py

Visualizes weighted neuronal functional networks and Louvain
communities for beta, gamma and high_gamma bands.

Connectivity:
- dwPLI
- wPLI

Network densities:
- 30%
- 50%

Outputs:
- Network visualizations with community colors.
- Connectivity matrices ordered by community.
- Edge-level CSV files.
- Summary of community and network structure.

IMPORTANT:
Node positions use a force-directed layout, not anatomical coordinates.
VISpm labels are displayed as channel metadata only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

INPUT_MATRIX = (
    RESULTS_DIR / "dwpli_connectivity_matrices.npz"
)

INPUT_ASSIGNMENTS = (
    RESULTS_DIR / "community_node_assignments.csv"
)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_BANDS = [
    "beta",
    "gamma",
    "high_gamma",
]

SELECTED_METRICS = [
    "dwPLI",
    "wPLI",
]

SELECTED_DENSITIES = [
    0.30,
    0.50,
]

LAYOUT_SEED = 2801

# Spring layout parameters
SPRING_K = 1.0
SPRING_ITERATIONS = 300

# Edge width range
MIN_EDGE_WIDTH = 0.8
MAX_EDGE_WIDTH = 5.0


# ============================================================
# 2. LOAD INPUT DATA
# ============================================================

print("\nLoading connectivity matrices and community assignments...")

if not INPUT_MATRIX.exists():
    raise FileNotFoundError(INPUT_MATRIX)

if not INPUT_ASSIGNMENTS.exists():
    raise FileNotFoundError(INPUT_ASSIGNMENTS)

data = np.load(
    INPUT_MATRIX,
    allow_pickle=True,
)

channel_ids = np.asarray(data["channel_ids"])

channel_locations = np.asarray(
    data["channel_locations"]
).astype(str)

bands = np.asarray(data["bands"]).astype(str)

matrices = {
    "dwPLI": np.asarray(data["dwPLI"], dtype=float),
    "wPLI": np.asarray(data["wPLI"], dtype=float),
}

assignments = pd.read_csv(
    INPUT_ASSIGNMENTS,
    dtype={"run": str},
)

assignments["density"] = (
    assignments["density"].astype(float)
)

assignments["community"] = (
    assignments["community"].astype(int)
)

n_nodes = len(channel_ids)

band_to_index = {
    band: index
    for index, band in enumerate(bands)
}

channel_to_index = {
    channel_id: index
    for index, channel_id in enumerate(channel_ids)
}

print(f"Channels: {n_nodes}")
print(f"Bands: {list(bands)}")
print(f"Selected bands: {SELECTED_BANDS}")
print(f"Selected metrics: {SELECTED_METRICS}")
print(f"Selected densities: {SELECTED_DENSITIES}")


# ============================================================
# 3. VALIDATE INPUTS
# ============================================================

for band in SELECTED_BANDS:

    if band not in band_to_index:
        raise ValueError(
            f"Band not found in matrix: {band}"
        )

for metric in SELECTED_METRICS:

    if metric not in matrices:
        raise ValueError(
            f"Connectivity metric not found: {metric}"
        )

    if matrices[metric].shape != (
        len(bands),
        n_nodes,
        n_nodes,
    ):
        raise ValueError(
            f"Invalid matrix dimensions for {metric}."
        )

print("Matrix validation passed.")


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def get_consensus_communities(metric, band, density):
    """
    Retrieve the consensus community assignment for every channel.
    """

    subset = assignments[
        (assignments["connectivity_metric"] == metric)
        & (assignments["band"] == band)
        & np.isclose(
            assignments["density"],
            density,
        )
        & (
            assignments["run"].str.lower()
            == "consensus"
        )
    ].copy()

    if len(subset) != n_nodes:
        raise ValueError(
            f"Expected {n_nodes} consensus assignments for "
            f"{metric}, {band}, {density}; "
            f"received {len(subset)}."
        )

    subset["channel_index"] = (
        subset["channel_id"].map(channel_to_index)
    )

    if subset["channel_index"].isna().any():
        raise ValueError(
            "Unknown channel ID in consensus assignments."
        )

    subset = subset.sort_values("channel_index")

    if subset["channel_id"].nunique() != n_nodes:
        raise ValueError(
            "Duplicate channel IDs in consensus assignments."
        )

    return subset["community"].to_numpy()


def build_weighted_graph(matrix, density):
    """
    Construct an undirected weighted graph by selecting
    the strongest positive finite upper-triangle connections.
    """

    n = matrix.shape[0]

    possible_edges = n * (n - 1) // 2

    target_edges = int(
        round(density * possible_edges)
    )

    upper_i, upper_j = np.triu_indices(
        n,
        k=1,
    )

    weights = matrix[upper_i, upper_j]

    valid = (
        np.isfinite(weights)
        & (weights > 0)
    )

    edge_i = upper_i[valid]
    edge_j = upper_j[valid]
    edge_weights = weights[valid]

    if len(edge_weights) < target_edges:
        raise ValueError(
            f"Not enough positive edges. "
            f"Available={len(edge_weights)}, "
            f"required={target_edges}."
        )

    selected = np.argsort(
        edge_weights
    )[::-1][:target_edges]

    graph = nx.Graph()

    for index in range(n):

        graph.add_node(
            index,
            channel_id=str(channel_ids[index]),
            location=str(channel_locations[index]),
        )

    for selected_index in selected:

        i = int(edge_i[selected_index])
        j = int(edge_j[selected_index])

        weight = float(
            edge_weights[selected_index]
        )

        graph.add_edge(
            i,
            j,
            weight=weight,
        )

    if graph.number_of_edges() != target_edges:
        raise RuntimeError(
            "Incorrect number of selected edges."
        )

    return graph


def get_node_order(community_labels):
    """
    Sort channels by community and then channel ID.
    """

    return sorted(
        range(n_nodes),
        key=lambda index: (
            community_labels[index],
            int(channel_ids[index]),
        ),
    )


def make_community_palette(community_labels):
    """
    Assign consistent colors to community identifiers.
    """

    community_ids = sorted(
        np.unique(community_labels)
    )

    cmap = plt.get_cmap("tab10")

    palette = {
        community: cmap(index % 10)
        for index, community in enumerate(
            community_ids
        )
    }

    return palette


# ============================================================
# 5. NETWORK VISUALIZATION
# ============================================================

def plot_network(
    ax,
    graph,
    community_labels,
    metric,
    band,
    density,
):
    """
    Draw network with:
    - community-colored nodes,
    - intra-community and inter-community edges,
    - channel ID and anatomical metadata labels.
    """

    palette = make_community_palette(
        community_labels
    )

    positions = nx.spring_layout(
        graph,
        seed=LAYOUT_SEED,
        k=SPRING_K,
        iterations=SPRING_ITERATIONS,
        weight="weight",
    )

    # Edge weights for width normalization
    edge_weights = np.array([
        attributes["weight"]
        for _, _, attributes in graph.edges(data=True)
    ])

    min_weight = float(np.min(edge_weights))
    max_weight = float(np.max(edge_weights))

    if np.isclose(min_weight, max_weight):

        edge_widths = np.full(
            len(edge_weights),
            (MIN_EDGE_WIDTH + MAX_EDGE_WIDTH) / 2,
        )

    else:

        edge_widths = (
            MIN_EDGE_WIDTH
            +
            (
                edge_weights - min_weight
            )
            /
            (
                max_weight - min_weight
            )
            *
            (
                MAX_EDGE_WIDTH - MIN_EDGE_WIDTH
            )
        )

    intra_edges = []
    inter_edges = []

    for i, j in graph.edges():

        if community_labels[i] == community_labels[j]:
            intra_edges.append((i, j))
        else:
            inter_edges.append((i, j))

    edge_width_map = {
        edge: width
        for edge, width in zip(
            graph.edges(),
            edge_widths,
        )
    }

    intra_widths = [
        edge_width_map[edge]
        for edge in intra_edges
    ]

    inter_widths = [
        edge_width_map[edge]
        for edge in inter_edges
    ]

    # Intra-community connections
    if intra_edges:

        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=intra_edges,
            width=intra_widths,
            alpha=0.75,
            ax=ax,
        )

    # Inter-community connections
    if inter_edges:

        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=inter_edges,
            width=inter_widths,
            style="dashed",
            alpha=0.55,
            ax=ax,
        )

    node_colors = [
        palette[community_labels[index]]
        for index in range(n_nodes)
    ]

    nx.draw_networkx_nodes(
        graph,
        positions,
        node_size=1050,
        node_color=node_colors,
        edgecolors="black",
        linewidths=1.1,
        ax=ax,
    )

    # Channel IDs
    node_labels = {
        index: str(channel_ids[index])
        for index in range(n_nodes)
    }

    nx.draw_networkx_labels(
        graph,
        positions,
        labels=node_labels,
        font_size=8,
        font_weight="bold",
        ax=ax,
    )

    # Metadata labels next to nodes
    for index, (x, y) in positions.items():

        location = str(
            channel_locations[index]
        )

        ax.annotate(
            location,
            (x, y),
            xytext=(0, -23),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )

    # Community legend
    legend_handles = []

    for community in sorted(palette):

        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=palette[community],
                markeredgecolor="black",
                markersize=9,
                label=f"Community {community}",
            )
        )

    legend_handles.extend([
        Line2D(
            [0],
            [0],
            color="gray",
            linewidth=2,
            label="Within-community edge",
        ),
        Line2D(
            [0],
            [0],
            color="gray",
            linewidth=2,
            linestyle="dashed",
            label="Between-community edge",
        ),
    ])

    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        fontsize=8,
        frameon=False,
    )

    ax.set_title(
        f"{metric} | {band} | density={density:.0%}\n"
        f"Nodes: {n_nodes}, edges: {graph.number_of_edges()}",
        fontsize=11,
        fontweight="bold",
    )

    ax.axis("off")


# ============================================================
# 6. CONNECTIVITY MATRIX VISUALIZATION
# ============================================================

def plot_ordered_matrix(
    ax,
    matrix,
    community_labels,
    order,
    metric,
    band,
    density,
):
    """
    Plot connectivity matrix reordered by consensus communities.
    """

    ordered_matrix = matrix[
        np.ix_(order, order)
    ].copy()

    # Hide diagonal self-connections
    np.fill_diagonal(
        ordered_matrix,
        np.nan,
    )

    masked_matrix = np.ma.masked_invalid(
        ordered_matrix
    )

    image = ax.imshow(
        masked_matrix,
        interpolation="nearest",
        aspect="equal",
    )

    ordered_ids = [
        channel_ids[index]
        for index in order
    ]

    ordered_labels = [
        community_labels[index]
        for index in order
    ]

    ax.set_xticks(range(n_nodes))
    ax.set_yticks(range(n_nodes))

    ax.set_xticklabels(
        ordered_ids,
        rotation=45,
        ha="right",
        fontsize=8,
    )

    ax.set_yticklabels(
        ordered_ids,
        fontsize=8,
    )

    ax.set_title(
        "Connectivity matrix\n"
        "Channels ordered by community",
        fontsize=10,
        fontweight="bold",
    )

    ax.set_xlabel("Channel ID")
    ax.set_ylabel("Channel ID")

    # Community boundaries
    for position in range(1, n_nodes):

        if (
            ordered_labels[position]
            != ordered_labels[position - 1]
        ):

            ax.axhline(
                position - 0.5,
                linewidth=1.5,
            )

            ax.axvline(
                position - 0.5,
                linewidth=1.5,
            )

    return image


# ============================================================
# 7. MAIN ANALYSIS
# ============================================================

summary_rows = []
edge_rows = []

total = (
    len(SELECTED_METRICS)
    * len(SELECTED_BANDS)
    * len(SELECTED_DENSITIES)
)

configuration = 0

print("\nGenerating community network figures...\n")


for metric in SELECTED_METRICS:

    for band in SELECTED_BANDS:

        band_idx = band_to_index[band]

        matrix = matrices[metric][band_idx]

        for density in SELECTED_DENSITIES:

            configuration += 1

            print(
                f"[{configuration}/{total}] "
                f"{metric} | {band} | "
                f"density={density:.0%}"
            )

            # ------------------------------------------------
            # 7A. COMMUNITY ASSIGNMENTS
            # ------------------------------------------------

            community_labels = get_consensus_communities(
                metric,
                band,
                density,
            )

            community_ids = sorted(
                np.unique(community_labels)
            )

            # ------------------------------------------------
            # 7B. BUILD GRAPH
            # ------------------------------------------------

            graph = build_weighted_graph(
                matrix,
                density,
            )

            # ------------------------------------------------
            # 7C. NODE ORDER
            # ------------------------------------------------

            order = get_node_order(
                community_labels
            )

            # ------------------------------------------------
            # 7D. PLOT NETWORK AND MATRIX
            # ------------------------------------------------

            fig, axes = plt.subplots(
                1,
                2,
                figsize=(17, 8),
                gridspec_kw={
                    "width_ratios": [1.35, 1],
                },
            )

            plot_network(
                axes[0],
                graph,
                community_labels,
                metric,
                band,
                density,
            )

            image = plot_ordered_matrix(
                axes[1],
                matrix,
                community_labels,
                order,
                metric,
                band,
                density,
            )

            fig.colorbar(
                image,
                ax=axes[1],
                fraction=0.046,
                pad=0.04,
                label="Connectivity weight",
            )

            fig.suptitle(
                f"Functional network communities: "
                f"{metric} | {band} | {density:.0%}",
                fontsize=14,
                fontweight="bold",
            )

            fig.tight_layout(
                rect=[0, 0, 1, 0.94]
            )

            output_file = (
                FIGURES_DIR
                /
                (
                    f"community_network_{metric}_"
                    f"{band}_{int(density * 100)}.png"
                )
            )

            fig.savefig(
                output_file,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close(fig)

            print(f"    Saved: {output_file}")

            # ------------------------------------------------
            # 7E. EDGE-LEVEL RESULTS
            # ------------------------------------------------

            intra_count = 0
            inter_count = 0

            for i, j, attributes in graph.edges(data=True):

                same_community = (
                    community_labels[i]
                    == community_labels[j]
                )

                if same_community:
                    intra_count += 1
                else:
                    inter_count += 1

                edge_rows.append({

                    "connectivity_metric": metric,
                    "band": band,
                    "density": density,

                    "channel_i": channel_ids[i],
                    "channel_j": channel_ids[j],

                    "location_i": channel_locations[i],
                    "location_j": channel_locations[j],

                    "community_i": int(
                        community_labels[i]
                    ),

                    "community_j": int(
                        community_labels[j]
                    ),

                    "weight": attributes["weight"],

                    "edge_type": (
                        "within_community"
                        if same_community
                        else "between_communities"
                    ),
                })

            # ------------------------------------------------
            # 7F. COMMUNITY SUMMARY
            # ------------------------------------------------

            community_sizes = {
                int(community): int(
                    np.sum(
                        community_labels == community
                    )
                )
                for community in community_ids
            }

            component_count = nx.number_connected_components(
                graph
            )

            summary_rows.append({

                "connectivity_metric": metric,
                "band": band,
                "density": density,

                "n_nodes": graph.number_of_nodes(),
                "n_edges": graph.number_of_edges(),

                "n_communities": len(community_ids),

                "community_sizes": ";".join(
                    f"{key}:{value}"
                    for key, value in community_sizes.items()
                ),

                "within_community_edges": intra_count,
                "between_community_edges": inter_count,

                "within_edge_fraction": (
                    intra_count / graph.number_of_edges()
                ),

                "between_edge_fraction": (
                    inter_count / graph.number_of_edges()
                ),

                "connected_components": component_count,
            })

            print(
                f"    Communities: {len(community_ids)}"
            )

            print(
                f"    Within-community edges: {intra_count}"
            )

            print(
                f"    Between-community edges: {inter_count}"
            )

            print(
                f"    Connected components: {component_count}"
            )


# ============================================================
# 8. SAVE TABLES
# ============================================================

summary_df = pd.DataFrame(summary_rows)

edges_df = pd.DataFrame(edge_rows)

summary_file = (
    RESULTS_DIR / "community_network_visualization_summary.csv"
)

edges_file = (
    RESULTS_DIR / "community_network_edges.csv"
)

summary_df.to_csv(
    summary_file,
    index=False,
)

edges_df.to_csv(
    edges_file,
    index=False,
)

print("\nCSV files saved:")
print(summary_file)
print(edges_file)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

if len(summary_df) != total:
    raise RuntimeError(
        "Unexpected number of completed configurations."
    )

expected_edges = {
    0.30: int(round(0.30 * 45)),
    0.50: int(round(0.50 * 45)),
}

for density in SELECTED_DENSITIES:

    observed = summary_df[
        np.isclose(summary_df["density"], density)
    ]["n_edges"].unique()

    if len(observed) != 1:
        raise RuntimeError(
            "Unexpected edge count across configurations."
        )

    if int(observed[0]) != expected_edges[density]:
        raise RuntimeError(
            f"Unexpected edge count for density {density}."
        )

print("\n" + "=" * 75)
print("COMMUNITY NETWORK VISUALIZATION COMPLETED")
print("=" * 75)

print(f"Configurations: {len(summary_df)}")
print(f"Figures generated: {len(summary_df)}")
print(f"Edges exported: {len(edges_df)}")

print("\nSUMMARY:")
print(
    summary_df.to_string(index=False)
)

print("\nOUTPUT FILES:")
print(summary_file)
print(edges_file)

print("\nAnalysis finished successfully.")
