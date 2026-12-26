
#!/usr/bin/env python3
"""
27_community_stability_analysis.py

Analysis of community partition stability across:
1. Network densities.
2. Connectivity metrics (dwPLI versus wPLI).
3. Repeated channel-pair co-assignment.

Uses outputs from script 26.
Does not rerun Louvain.
"""

from pathlib import Path
from math import comb
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

ASSIGNMENTS_FILE = (
    RESULTS_DIR / "community_node_assignments.csv"
)

COASSIGNMENT_FILE = (
    RESULTS_DIR / "community_coassignment.csv"
)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DENSITIES = [0.20, 0.30, 0.40, 0.50]

METRICS = ["dwPLI", "wPLI"]

BANDS = [
    "delta",
    "theta",
    "alpha",
    "beta",
    "gamma",
    "high_gamma",
]


# ============================================================
# 2. ADJUSTED RAND INDEX
# ============================================================

def adjusted_rand_index(labels_a, labels_b):

    labels_a = np.asarray(labels_a)
    labels_b = np.asarray(labels_b)

    if len(labels_a) != len(labels_b):
        raise ValueError("Partition lengths differ.")

    n = len(labels_a)

    pairs = list(zip(labels_a, labels_b))

    contingency = {}

    counts_a = {}
    counts_b = {}

    for a, b in pairs:

        contingency[(a, b)] = (
            contingency.get((a, b), 0) + 1
        )

        counts_a[a] = counts_a.get(a, 0) + 1
        counts_b[b] = counts_b.get(b, 0) + 1

    sum_cells = sum(
        comb(value, 2)
        for value in contingency.values()
        if value >= 2
    )

    sum_a = sum(
        comb(value, 2)
        for value in counts_a.values()
        if value >= 2
    )

    sum_b = sum(
        comb(value, 2)
        for value in counts_b.values()
        if value >= 2
    )

    total_pairs = comb(n, 2)

    expected = sum_a * sum_b / total_pairs

    maximum = 0.5 * (sum_a + sum_b)

    denominator = maximum - expected

    if denominator == 0:
        return 1.0

    return (
        sum_cells - expected
    ) / denominator


# ============================================================
# 3. LOAD INPUT DATA
# ============================================================

print("\nLoading community results...")

if not ASSIGNMENTS_FILE.exists():
    raise FileNotFoundError(ASSIGNMENTS_FILE)

if not COASSIGNMENT_FILE.exists():
    raise FileNotFoundError(COASSIGNMENT_FILE)

assignments = pd.read_csv(
    ASSIGNMENTS_FILE,
    dtype={"run": str},
)

coassignment = pd.read_csv(
    COASSIGNMENT_FILE,
)

required_assignment_columns = [
    "connectivity_metric",
    "band",
    "density",
    "run",
    "channel_id",
    "channel_location",
    "community",
]

required_coassignment_columns = [
    "connectivity_metric",
    "band",
    "density",
    "channel_i",
    "channel_j",
    "coassignment_probability",
]

for column in required_assignment_columns:

    if column not in assignments.columns:
        raise KeyError(
            f"Missing assignment column: {column}"
        )

for column in required_coassignment_columns:

    if column not in coassignment.columns:
        raise KeyError(
            f"Missing co-assignment column: {column}"
        )

assignments["density"] = assignments["density"].astype(float)

coassignment["density"] = (
    coassignment["density"].astype(float)
)

assignments["community"] = (
    assignments["community"].astype(int)
)

coassignment["coassignment_probability"] = (
    coassignment["coassignment_probability"].astype(float)
)

# Retain consensus partitions only.
consensus = assignments[
    assignments["run"].str.lower() == "consensus"
].copy()

if len(consensus) != 480:
    raise ValueError(
        f"Expected 480 consensus assignments, got {len(consensus)}."
    )

print(f"Consensus assignments: {len(consensus)}")
print(f"Co-assignment records: {len(coassignment)}")


# ============================================================
# 4. VALIDATE INPUT DATA
# ============================================================

expected_pairs = 45

for metric in METRICS:

    for band in BANDS:

        for density in DENSITIES:

            subset = consensus[
                (consensus["connectivity_metric"] == metric)
                & (consensus["band"] == band)
                & np.isclose(consensus["density"], density)
            ]

            if len(subset) != 10:
                raise ValueError(
                    f"Expected 10 consensus nodes for "
                    f"{metric}, {band}, {density}."
                )

            if subset["channel_id"].nunique() != 10:
                raise ValueError(
                    "Duplicate or missing channel IDs."
                )

            pair_subset = coassignment[
                (coassignment["connectivity_metric"] == metric)
                & (coassignment["band"] == band)
                & np.isclose(coassignment["density"], density)
            ]

            if len(pair_subset) != expected_pairs:
                raise ValueError(
                    f"Expected 45 pairs for "
                    f"{metric}, {band}, {density}; "
                    f"got {len(pair_subset)}."
                )

            values = pair_subset[
                "coassignment_probability"
            ].to_numpy()

            if (
                np.any(values < 0)
                or np.any(values > 1)
                or np.any(~np.isfinite(values))
            ):
                raise ValueError(
                    "Invalid co-assignment probabilities."
                )

print("Input validation passed.")


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def get_consensus_labels(metric, band, density):

    subset = consensus[
        (consensus["connectivity_metric"] == metric)
        & (consensus["band"] == band)
        & np.isclose(consensus["density"], density)
    ].sort_values("channel_id")

    return subset["community"].to_numpy()


def get_pairwise_coassignment(metric, band, density):

    subset = coassignment[
        (coassignment["connectivity_metric"] == metric)
        & (coassignment["band"] == band)
        & np.isclose(coassignment["density"], density)
    ]

    return subset.set_index(
        ["channel_i", "channel_j"]
    )["coassignment_probability"]


# ============================================================
# 6. STABILITY BETWEEN NETWORK DENSITIES
# ============================================================

print("\nAnalyzing stability between densities...")

density_rows = []

for metric in METRICS:

    for band in BANDS:

        for density_a, density_b in zip(
            DENSITIES[:-1],
            DENSITIES[1:],
        ):

            labels_a = get_consensus_labels(
                metric,
                band,
                density_a,
            )

            labels_b = get_consensus_labels(
                metric,
                band,
                density_b,
            )

            ari = adjusted_rand_index(
                labels_a,
                labels_b,
            )

            density_rows.append({

                "connectivity_metric": metric,
                "band": band,

                "density_a": density_a,
                "density_b": density_b,

                "adjusted_rand_index": ari,
            })

density_stability = pd.DataFrame(density_rows)

density_stability_file = (
    RESULTS_DIR / "community_density_stability.csv"
)

density_stability.to_csv(
    density_stability_file,
    index=False,
)


# ============================================================
# 7. DWPLI VERSUS WPLI PARTITION COMPARISON
# ============================================================

print("\nComparing dwPLI and wPLI partitions...")

metric_rows = []

for band in BANDS:

    for density in DENSITIES:

        labels_dwpli = get_consensus_labels(
            "dwPLI",
            band,
            density,
        )

        labels_wpli = get_consensus_labels(
            "wPLI",
            band,
            density,
        )

        ari = adjusted_rand_index(
            labels_dwpli,
            labels_wpli,
        )

        metric_rows.append({

            "band": band,
            "density": density,

            "ARI_dwPLI_vs_wPLI": ari,
        })

metric_comparison = pd.DataFrame(metric_rows)

metric_comparison_file = (
    RESULTS_DIR / "community_metric_comparison.csv"
)

metric_comparison.to_csv(
    metric_comparison_file,
    index=False,
)


# ============================================================
# 8. CO-ASSIGNMENT COMPARISON BETWEEN METRICS
# ============================================================

print("\nComparing co-assignment matrices...")

coassignment_metric_rows = []

for band in BANDS:

    for density in DENSITIES:

        dwpli_values = get_pairwise_coassignment(
            "dwPLI",
            band,
            density,
        )

        wpli_values = get_pairwise_coassignment(
            "wPLI",
            band,
            density,
        )

        common_index = dwpli_values.index.intersection(
            wpli_values.index
        )

        x = dwpli_values.loc[common_index].to_numpy()
        y = wpli_values.loc[common_index].to_numpy()

        mae = float(np.mean(np.abs(x - y)))

        correlation = (
            float(np.corrcoef(x, y)[0, 1])
            if np.std(x) > 0 and np.std(y) > 0
            else np.nan
        )

        coassignment_metric_rows.append({

            "band": band,
            "density": density,

            "coassignment_MAE": mae,
            "coassignment_correlation": correlation,
        })

coassignment_metric_comparison = pd.DataFrame(
    coassignment_metric_rows
)

coassignment_metric_file = (
    RESULTS_DIR / "community_coassignment_metric_comparison.csv"
)

coassignment_metric_comparison.to_csv(
    coassignment_metric_file,
    index=False,
)


# ============================================================
# 9. CHANNEL-PAIR STABILITY ACROSS DENSITIES
# ============================================================

print("\nAnalyzing channel-pair stability...")

pair_stability_rows = []

for metric in METRICS:

    for band in BANDS:

        for channel_i, channel_j in combinations(
            sorted(consensus["channel_id"].unique()),
            2,
        ):

            values = []

            for density in DENSITIES:

                subset = coassignment[
                    (coassignment["connectivity_metric"] == metric)
                    & (coassignment["band"] == band)
                    & np.isclose(
                        coassignment["density"],
                        density,
                    )
                ]

                match = subset[
                    (
                        (subset["channel_i"] == channel_i)
                        & (subset["channel_j"] == channel_j)
                    )
                    |
                    (
                        (subset["channel_i"] == channel_j)
                        & (subset["channel_j"] == channel_i)
                    )
                ]

                if len(match) != 1:
                    raise ValueError(
                        "Expected exactly one record per channel pair."
                    )

                values.append(
                    float(
                        match["coassignment_probability"].iloc[0]
                    )
                )

            pair_stability_rows.append({

                "connectivity_metric": metric,
                "band": band,

                "channel_i": channel_i,
                "channel_j": channel_j,

                "mean_coassignment": float(np.mean(values)),
                "min_coassignment": float(np.min(values)),
                "max_coassignment": float(np.max(values)),
                "sd_coassignment": float(np.std(values, ddof=1)),
            })

pair_stability = pd.DataFrame(pair_stability_rows)

pair_stability_file = (
    RESULTS_DIR / "community_channel_pair_stability.csv"
)

pair_stability.to_csv(
    pair_stability_file,
    index=False,
)


# ============================================================
# 10. SUMMARY BY BAND
# ============================================================

density_summary = (
    density_stability.groupby(
        ["connectivity_metric", "band"]
    )["adjusted_rand_index"]
    .agg(["mean", "median", "min", "max"])
    .reset_index()
)

density_summary_file = (
    RESULTS_DIR / "community_density_stability_summary.csv"
)

density_summary.to_csv(
    density_summary_file,
    index=False,
)


# ============================================================
# 11. PLOT DENSITY STABILITY
# ============================================================

for metric in METRICS:

    subset = density_stability[
        density_stability["connectivity_metric"] == metric
    ]

    plt.figure(figsize=(10, 6))

    for band in BANDS:

        band_data = subset[
            subset["band"] == band
        ]

        plt.plot(
            band_data["density_a"].astype(str)
            + "-"
            + band_data["density_b"].astype(str),

            band_data["adjusted_rand_index"],

            marker="o",
            linewidth=2,
            label=band,
        )

    plt.axhline(
        1.0,
        linestyle="--",
        linewidth=1,
    )

    plt.xlabel("Adjacent network densities")
    plt.ylabel("Adjusted Rand index")

    plt.title(
        f"Consensus partition stability across densities - {metric}"
    )

    plt.ylim(-0.05, 1.05)

    plt.legend(title="Frequency band")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output = (
        FIGURES_DIR
        / f"community_density_stability_{metric}.png"
    )

    plt.savefig(output, dpi=300)
    plt.close()

    print(f"Saved: {output}")


# ============================================================
# 12. PLOT DWPLI VS WPLI PARTITION AGREEMENT
# ============================================================

plt.figure(figsize=(10, 6))

for band in BANDS:

    subset = metric_comparison[
        metric_comparison["band"] == band
    ].sort_values("density")

    plt.plot(
        subset["density"],
        subset["ARI_dwPLI_vs_wPLI"],
        marker="o",
        linewidth=2,
        label=band,
    )

plt.xlabel("Network density")
plt.ylabel("Adjusted Rand index")

plt.title(
    "Consensus partition agreement: dwPLI versus wPLI"
)

plt.ylim(-0.05, 1.05)

plt.legend(title="Frequency band")
plt.grid(alpha=0.3)
plt.tight_layout()

output = (
    FIGURES_DIR / "community_dwPLI_wPLI_agreement.png"
)

plt.savefig(output, dpi=300)
plt.close()

print(f"Saved: {output}")


# ============================================================
# 13. PLOT CO-ASSIGNMENT AGREEMENT
# ============================================================

plt.figure(figsize=(10, 6))

for band in BANDS:

    subset = coassignment_metric_comparison[
        coassignment_metric_comparison["band"] == band
    ].sort_values("density")

    plt.plot(
        subset["density"],
        subset["coassignment_MAE"],
        marker="o",
        linewidth=2,
        label=band,
    )

plt.xlabel("Network density")
plt.ylabel("Mean absolute co-assignment difference")

plt.title(
    "dwPLI versus wPLI: co-assignment matrix difference"
)

plt.legend(title="Frequency band")
plt.grid(alpha=0.3)
plt.tight_layout()

output = (
    FIGURES_DIR / "community_coassignment_metric_MAE.png"
)

plt.savefig(output, dpi=300)
plt.close()

print(f"Saved: {output}")


# ============================================================
# 14. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("COMMUNITY STABILITY ANALYSIS COMPLETED")
print("=" * 75)

print("\nSTABILITY ACROSS DENSITIES:")

print(
    density_summary.to_string(index=False)
)

print("\nDWPLI VERSUS WPLI PARTITION AGREEMENT:")

print(
    metric_comparison.to_string(index=False)
)

print("\nCO-ASSIGNMENT MATRIX COMPARISON:")

print(
    coassignment_metric_comparison.to_string(index=False)
)

print("\nTOP 10 MOST STABLE CHANNEL PAIRS:")

top_pairs = (
    pair_stability.sort_values(
        ["connectivity_metric", "band", "mean_coassignment"],
        ascending=[True, True, False],
    )
    .groupby(
        ["connectivity_metric", "band"],
        group_keys=False,
    )
    .head(3)
)

print(
    top_pairs[
        [
            "connectivity_metric",
            "band",
            "channel_i",
            "channel_j",
            "mean_coassignment",
            "min_coassignment",
        ]
    ].to_string(index=False)
)

print("\nOUTPUT FILES:")
print(density_stability_file)
print(metric_comparison_file)
print(coassignment_metric_file)
print(pair_stability_file)
print(density_summary_file)

print("\nAnalysis finished successfully.")
