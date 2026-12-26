
#!/usr/bin/env python3
"""
24_extended_empirical_null_testing.py

Extended empirical null-model analysis using G(n,m).

For each connectivity metric, frequency band and density:
- build the observed binary graph,
- generate 2000 random G(n,m) graphs,
- calculate clustering and global efficiency,
- calculate empirical p-values,
- apply Benjamini-Hochberg FDR separately for:
    1. each connectivity metric,
    2. each statistical endpoint.

Clustering:
    One-sided upper-tail empirical test.

Global efficiency:
    Two-sided empirical test based on absolute deviation
    from the random-distribution mean.

The analysis is exploratory and does not by itself establish
small-world organization.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx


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
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N_RANDOM = 2000
RANDOM_SEED = 2401

DENSITIES = [0.20, 0.30, 0.40, 0.50]

CONNECTIVITY_METRICS = ["dwPLI", "wPLI"]

ALPHA = 0.05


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


def build_observed_graph(matrix, n_nodes, density):
    """
    Build an undirected binary graph using the strongest
    positive finite connectivity values.

    The number of selected edges is determined by the
    requested graph density.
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
            f"Not enough positive edges: "
            f"{len(edge_weights)} available, "
            f"{target_edges} required."
        )

    order = np.argsort(edge_weights)[::-1]

    selected = order[:target_edges]

    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))

    graph.add_edges_from(
        [
            (int(edge_i[idx]), int(edge_j[idx]))
            for idx in selected
        ]
    )

    if graph.number_of_edges() != target_edges:
        raise RuntimeError(
            "Observed graph has an incorrect edge count."
        )

    return graph


def calculate_metrics(graph):
    """Calculate metrics for an unweighted graph."""

    return {
        "clustering": float(
            nx.average_clustering(graph)
        ),
        "global_efficiency": float(
            nx.global_efficiency(graph)
        ),
        "n_components": int(
            nx.number_connected_components(graph)
        ),
    }


def generate_gnm_graph(
    n_nodes,
    n_edges,
    all_possible_edges,
    rng,
):
    """
    Generate a uniform G(n,m) graph.

    The graph preserves the exact number of nodes and edges.
    It does not preserve the degree sequence.
    """

    selected_indices = rng.choice(
        len(all_possible_edges),
        size=n_edges,
        replace=False,
    )

    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))

    graph.add_edges_from(
        all_possible_edges[int(idx)]
        for idx in selected_indices
    )

    if graph.number_of_edges() != n_edges:
        raise RuntimeError(
            "Random graph has an incorrect edge count."
        )

    return graph


def empirical_upper_p(observed, random_values):
    """
    Upper-tail Monte Carlo p-value.

    Tests whether the observed value is unusually high.
    """

    random_values = np.asarray(random_values, dtype=float)

    count = np.sum(random_values >= observed)

    return (count + 1) / (len(random_values) + 1)


def empirical_lower_p(observed, random_values):
    """
    Lower-tail Monte Carlo p-value.

    Tests whether the observed value is unusually low.
    """

    random_values = np.asarray(random_values, dtype=float)

    count = np.sum(random_values <= observed)

    return (count + 1) / (len(random_values) + 1)


def empirical_two_sided_p(observed, random_values):
    """
    Two-sided Monte Carlo p-value based on deviations
    from the random-distribution mean.
    """

    random_values = np.asarray(random_values, dtype=float)

    random_mean = np.mean(random_values)

    observed_deviation = abs(observed - random_mean)

    random_deviations = np.abs(
        random_values - random_mean
    )

    count = np.sum(
        random_deviations >= observed_deviation
    )

    return (count + 1) / (len(random_values) + 1)


def benjamini_hochberg(p_values):
    """Return BH-adjusted p-values in original order."""

    p_values = np.asarray(p_values, dtype=float)

    if np.any(~np.isfinite(p_values)):
        raise ValueError("Non-finite p-values detected.")

    n_tests = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    ranks = np.arange(1, n_tests + 1)

    adjusted_sorted = sorted_p * n_tests / ranks

    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(adjusted_sorted, 0, 1)

    adjusted = np.empty(n_tests, dtype=float)

    adjusted[order] = adjusted_sorted

    return adjusted


# ============================================================
# 3. LOAD INPUT DATA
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

missing = [
    key for key in required_keys
    if key not in data.files
]

if missing:
    raise KeyError(
        f"Missing NPZ arrays: {missing}"
    )

channel_ids = np.asarray(data["channel_ids"])

channel_locations = decode_strings(
    data["channel_locations"]
)

bands = decode_strings(data["bands"])

dwpli_matrices = np.asarray(
    data["dwPLI"],
    dtype=float,
)

wpli_matrices = np.asarray(
    data["wPLI"],
    dtype=float,
)

n_nodes = len(channel_ids)

expected_shape = (
    len(bands),
    n_nodes,
    n_nodes,
)

if dwpli_matrices.shape != expected_shape:
    raise ValueError(
        f"Unexpected dwPLI shape: {dwpli_matrices.shape}"
    )

if wpli_matrices.shape != expected_shape:
    raise ValueError(
        f"Unexpected wPLI shape: {wpli_matrices.shape}"
    )

print(f"Channels: {n_nodes}")
print(f"Bands: {list(bands)}")
print(f"Densities: {DENSITIES}")
print(f"Random graphs per configuration: {N_RANDOM}")


# ============================================================
# 4. PREPARE POSSIBLE EDGES AND RNG
# ============================================================

all_possible_edges = [
    (i, j)
    for i in range(n_nodes)
    for j in range(i + 1, n_nodes)
]

n_possible_edges = len(all_possible_edges)

rng = np.random.default_rng(RANDOM_SEED)

print(
    f"Possible undirected edges: {n_possible_edges}"
)


# ============================================================
# 5. GENERATE RANDOM NETWORKS
# ============================================================

observed_rows = []
random_rows = []

total_configurations = (
    len(CONNECTIVITY_METRICS)
    * len(bands)
    * len(DENSITIES)
)

configuration = 0

print("\nStarting extended G(n,m) analysis...\n")

for metric_name in CONNECTIVITY_METRICS:

    if metric_name == "dwPLI":
        matrices = dwpli_matrices
    else:
        matrices = wpli_matrices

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
            # 5A. OBSERVED GRAPH
            # ------------------------------------------------

            observed_graph = build_observed_graph(
                matrix=matrix,
                n_nodes=n_nodes,
                density=density,
            )

            observed = calculate_metrics(
                observed_graph
            )

            n_edges = observed_graph.number_of_edges()

            observed_rows.append({

                "connectivity_metric": metric_name,
                "band": band_name,
                "density": density,

                "n_nodes": n_nodes,
                "n_edges": n_edges,

                "observed_clustering": (
                    observed["clustering"]
                ),

                "observed_global_efficiency": (
                    observed["global_efficiency"]
                ),

                "observed_n_components": (
                    observed["n_components"]
                ),
            })

            # ------------------------------------------------
            # 5B. RANDOM G(n,m) GRAPHS
            # ------------------------------------------------

            for random_idx in range(N_RANDOM):

                random_graph = generate_gnm_graph(
                    n_nodes=n_nodes,
                    n_edges=n_edges,
                    all_possible_edges=all_possible_edges,
                    rng=rng,
                )

                random_metrics = calculate_metrics(
                    random_graph
                )

                random_rows.append({

                    "connectivity_metric": metric_name,
                    "band": band_name,
                    "density": density,

                    "random_network": random_idx + 1,

                    "clustering": (
                        random_metrics["clustering"]
                    ),

                    "global_efficiency": (
                        random_metrics["global_efficiency"]
                    ),

                    "n_components": (
                        random_metrics["n_components"]
                    ),
                })

            print(
                f"    Observed clustering: "
                f"{observed['clustering']:.4f}"
            )

            print(
                f"    Observed efficiency: "
                f"{observed['global_efficiency']:.4f}"
            )

            print(
                f"    Random graphs generated: {N_RANDOM}"
            )


# ============================================================
# 6. CONVERT TO DATAFRAMES
# ============================================================

observed_df = pd.DataFrame(observed_rows)

random_df = pd.DataFrame(random_rows)

if len(observed_df) != total_configurations:
    raise RuntimeError(
        "Incorrect number of observed configurations."
    )

expected_random_rows = (
    total_configurations * N_RANDOM
)

if len(random_df) != expected_random_rows:
    raise RuntimeError(
        f"Expected {expected_random_rows} random records, "
        f"obtained {len(random_df)}."
    )

print("\nRandom graph generation completed.")
print(f"Observed configurations: {len(observed_df)}")
print(f"Random graph records: {len(random_df)}")


# ============================================================
# 7. EMPIRICAL TESTING
# ============================================================

test_rows = []

group_columns = [
    "connectivity_metric",
    "band",
    "density",
]

print("\nCalculating empirical p-values...\n")

for _, observed_row in observed_df.iterrows():

    metric_name = observed_row["connectivity_metric"]
    band_name = observed_row["band"]
    density = observed_row["density"]

    matching = random_df[
        (random_df["connectivity_metric"] == metric_name)
        & (random_df["band"] == band_name)
        & (
            np.isclose(
                random_df["density"],
                density,
            )
        )
    ]

    random_clustering = matching[
        "clustering"
    ].to_numpy(dtype=float)

    random_efficiency = matching[
        "global_efficiency"
    ].to_numpy(dtype=float)

    if len(random_clustering) != N_RANDOM:
        raise RuntimeError(
            f"Incorrect random sample size for "
            f"{metric_name}, {band_name}, {density}"
        )

    observed_clustering = float(
        observed_row["observed_clustering"]
    )

    observed_efficiency = float(
        observed_row["observed_global_efficiency"]
    )

    clustering_p = empirical_upper_p(
        observed_clustering,
        random_clustering,
    )

    efficiency_p_two_sided = empirical_two_sided_p(
        observed_efficiency,
        random_efficiency,
    )

    efficiency_p_lower = empirical_lower_p(
        observed_efficiency,
        random_efficiency,
    )

    efficiency_p_upper = empirical_upper_p(
        observed_efficiency,
        random_efficiency,
    )

    test_rows.append({

        "connectivity_metric": metric_name,
        "band": band_name,
        "density": density,

        "n_random_networks": len(matching),

        "observed_clustering": observed_clustering,

        "random_mean_clustering": float(
            np.mean(random_clustering)
        ),

        "random_sd_clustering": float(
            np.std(random_clustering, ddof=1)
        ),

        "clustering_ratio": (
            observed_clustering
            / np.mean(random_clustering)
            if np.mean(random_clustering) > 0
            else np.nan
        ),

        "clustering_p_upper": clustering_p,

        "observed_global_efficiency": observed_efficiency,

        "random_mean_global_efficiency": float(
            np.mean(random_efficiency)
        ),

        "random_sd_global_efficiency": float(
            np.std(random_efficiency, ddof=1)
        ),

        "efficiency_ratio": (
            observed_efficiency
            / np.mean(random_efficiency)
            if np.mean(random_efficiency) > 0
            else np.nan
        ),

        "efficiency_p_two_sided": efficiency_p_two_sided,

        "efficiency_p_lower": efficiency_p_lower,

        "efficiency_p_upper": efficiency_p_upper,
    })

    print(
        f"{metric_name:5s} | "
        f"{band_name:11s} | "
        f"density={density:.2f} | "
        f"clustering p={clustering_p:.4f} | "
        f"efficiency p={efficiency_p_two_sided:.4f}"
    )


tests_df = pd.DataFrame(test_rows)


# ============================================================
# 8. FDR CORRECTION
# ============================================================

print("\nApplying FDR correction separately...")

tests_df["clustering_q_fdr"] = np.nan

tests_df["efficiency_q_fdr"] = np.nan

for metric_name in CONNECTIVITY_METRICS:

    mask = (
        tests_df["connectivity_metric"] == metric_name
    )

    tests_df.loc[
        mask,
        "clustering_q_fdr",
    ] = benjamini_hochberg(
        tests_df.loc[
            mask,
            "clustering_p_upper",
        ].to_numpy()
    )

    tests_df.loc[
        mask,
        "efficiency_q_fdr",
    ] = benjamini_hochberg(
        tests_df.loc[
            mask,
            "efficiency_p_two_sided",
        ].to_numpy()
    )

tests_df["clustering_significant_fdr"] = (
    tests_df["clustering_q_fdr"] < ALPHA
)

tests_df["efficiency_significant_fdr"] = (
    tests_df["efficiency_q_fdr"] < ALPHA
)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

observed_file = (
    RESULTS_DIR
    / "small_world_extended_observed.csv"
)

random_file = (
    RESULTS_DIR
    / "small_world_extended_random_networks.csv"
)

tests_file = (
    RESULTS_DIR
    / "small_world_extended_empirical_tests.csv"
)

observed_df.to_csv(
    observed_file,
    index=False,
)

random_df.to_csv(
    random_file,
    index=False,
)

tests_df.to_csv(
    tests_file,
    index=False,
)

print("\nFiles saved:")
print(observed_file)
print(random_file)
print(tests_file)


# ============================================================
# 10. SUMMARY BY CONNECTIVITY METRIC AND BAND
# ============================================================

summary_rows = []

for metric_name in CONNECTIVITY_METRICS:

    metric_subset = tests_df[
        tests_df["connectivity_metric"] == metric_name
    ]

    for band_name in bands:

        band_subset = metric_subset[
            metric_subset["band"] == band_name
        ]

        summary_rows.append({

            "connectivity_metric": metric_name,
            "band": band_name,

            "clustering_significant": int(
                band_subset[
                    "clustering_significant_fdr"
                ].sum()
            ),

            "efficiency_significant": int(
                band_subset[
                    "efficiency_significant_fdr"
                ].sum()
            ),

            "mean_clustering_ratio": float(
                band_subset["clustering_ratio"].mean()
            ),

            "mean_efficiency_ratio": float(
                band_subset["efficiency_ratio"].mean()
            ),
        })


summary_df = pd.DataFrame(summary_rows)

summary_file = (
    RESULTS_DIR
    / "small_world_extended_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False,
)

print(f"\nSummary saved:\n{summary_file}")


# ============================================================
# 11. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("EXTENDED EMPIRICAL NULL MODEL ANALYSIS")
print("=" * 75)

print(f"Configurations: {len(tests_df)}")
print(f"Random graphs generated: {len(random_df)}")
print(f"Random graphs per configuration: {N_RANDOM}")

for metric_name in CONNECTIVITY_METRICS:

    subset = tests_df[
        tests_df["connectivity_metric"] == metric_name
    ]

    print(f"\n{metric_name}")

    print(
        "Clustering significant after FDR:",
        int(subset["clustering_significant_fdr"].sum()),
        "/ 24",
    )

    print(
        "Efficiency significant after FDR:",
        int(subset["efficiency_significant_fdr"].sum()),
        "/ 24",
    )

    print("\nDetailed results:")

    print(
        subset[
            [
                "band",
                "density",
                "clustering_ratio",
                "clustering_p_upper",
                "clustering_q_fdr",
                "clustering_significant_fdr",
                "efficiency_ratio",
                "efficiency_p_two_sided",
                "efficiency_q_fdr",
                "efficiency_significant_fdr",
            ]
        ].to_string(index=False)
    )


print("\nSUMMARY BY BAND")
print(summary_df.to_string(index=False))

print("\nAnalysis completed successfully.")
