
#!/usr/bin/env python3
"""
23_empirical_null_testing.py

Empirical comparison of observed network metrics against
fixed-edge-count random graph distributions G(n,m).

Input:
- small_world_summary.csv
- small_world_random_networks.csv

Tests:
1. Clustering: one-sided upper-tail empirical test.
2. Global efficiency: two-sided empirical test.
3. Benjamini-Hochberg FDR correction, separately for
   clustering and global efficiency, across all 48 configurations.

The empirical p-values are Monte Carlo estimates based on
200 random networks per configuration.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

SUMMARY_FILE = RESULTS_DIR / "small_world_summary.csv"
RANDOM_FILE = RESULTS_DIR / "small_world_random_networks.csv"

OUTPUT_FILE = RESULTS_DIR / "small_world_empirical_tests.csv"
SUMMARY_OUTPUT_FILE = (
    RESULTS_DIR / "small_world_empirical_tests_summary.csv"
)

ALPHA = 0.05
EXPECTED_RANDOM_NETWORKS = 200
EXPECTED_CONFIGURATIONS = 48


# ============================================================
# 2. BENJAMINI-HOCHBERG FDR CORRECTION
# ============================================================

def benjamini_hochberg(p_values):
    """
    Benjamini-Hochberg correction.

    Returns adjusted p-values (q-values), in the original order.
    """

    p_values = np.asarray(p_values, dtype=float)

    if np.any(~np.isfinite(p_values)):
        raise ValueError("Non-finite p-values detected.")

    if np.any((p_values < 0) | (p_values > 1)):
        raise ValueError("P-values must be between 0 and 1.")

    n_tests = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    ranks = np.arange(1, n_tests + 1)

    adjusted_sorted = (
        sorted_p * n_tests / ranks
    )

    # Enforce monotonicity from the largest p-value backwards.
    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(adjusted_sorted, 0, 1)

    adjusted = np.empty(n_tests, dtype=float)

    adjusted[order] = adjusted_sorted

    return adjusted


# ============================================================
# 3. EMPIRICAL P-VALUE FUNCTIONS
# ============================================================

def empirical_upper_tail_p(observed, random_values):
    """
    One-sided upper-tail Monte Carlo p-value.

    Tests whether the observed value is unusually high
    relative to the random graph distribution.
    """

    random_values = np.asarray(random_values, dtype=float)

    n = len(random_values)

    count = np.sum(random_values >= observed)

    return (count + 1) / (n + 1)


def empirical_lower_tail_p(observed, random_values):
    """
    One-sided lower-tail Monte Carlo p-value.

    Tests whether the observed value is unusually low
    relative to the random graph distribution.
    """

    random_values = np.asarray(random_values, dtype=float)

    n = len(random_values)

    count = np.sum(random_values <= observed)

    return (count + 1) / (n + 1)


def empirical_two_sided_p(observed, random_values):
    """
    Two-sided empirical Monte Carlo p-value.

    Measures how far the observed value lies from the
    random distribution mean, relative to simulated values.
    """

    random_values = np.asarray(random_values, dtype=float)

    n = len(random_values)

    random_mean = np.mean(random_values)

    observed_deviation = abs(observed - random_mean)

    random_deviations = np.abs(
        random_values - random_mean
    )

    count = np.sum(
        random_deviations >= observed_deviation
    )

    return (count + 1) / (n + 1)


# ============================================================
# 4. LOAD INPUT FILES
# ============================================================

print("\nLoading previous small-world analysis results...")

if not SUMMARY_FILE.exists():
    raise FileNotFoundError(SUMMARY_FILE)

if not RANDOM_FILE.exists():
    raise FileNotFoundError(RANDOM_FILE)

summary_df = pd.read_csv(SUMMARY_FILE)

random_df = pd.read_csv(RANDOM_FILE)

required_summary_columns = [
    "connectivity_metric",
    "band",
    "density",
    "observed_clustering",
    "observed_global_efficiency",
]

required_random_columns = [
    "connectivity_metric",
    "band",
    "density",
    "random_network",
    "clustering",
    "global_efficiency",
]

for column in required_summary_columns:
    if column not in summary_df.columns:
        raise KeyError(
            f"Missing column in summary file: {column}"
        )

for column in required_random_columns:
    if column not in random_df.columns:
        raise KeyError(
            f"Missing column in random networks file: {column}"
        )

print(f"Summary configurations: {len(summary_df)}")
print(f"Random network records: {len(random_df)}")


# ============================================================
# 5. VALIDATE INPUT DATA
# ============================================================

if len(summary_df) != EXPECTED_CONFIGURATIONS:
    raise ValueError(
        f"Expected {EXPECTED_CONFIGURATIONS} configurations, "
        f"found {len(summary_df)}."
    )

expected_random_rows = (
    EXPECTED_CONFIGURATIONS * EXPECTED_RANDOM_NETWORKS
)

if len(random_df) != expected_random_rows:
    raise ValueError(
        f"Expected {expected_random_rows} random records, "
        f"found {len(random_df)}."
    )

group_columns = [
    "connectivity_metric",
    "band",
    "density",
]

group_sizes = (
    random_df
    .groupby(group_columns)
    .size()
)

if len(group_sizes) != EXPECTED_CONFIGURATIONS:
    raise ValueError(
        "The number of random network groups is not 48."
    )

if not np.all(
    group_sizes.values == EXPECTED_RANDOM_NETWORKS
):
    raise ValueError(
        "At least one configuration does not contain "
        "exactly 200 random networks."
    )

print("Input validation passed.")


# ============================================================
# 6. CALCULATE EMPIRICAL TESTS
# ============================================================

results = []

print("\nCalculating empirical p-values...\n")

for _, observed_row in summary_df.iterrows():

    metric_name = observed_row["connectivity_metric"]
    band_name = observed_row["band"]
    density = observed_row["density"]

    matching_random = random_df[
        (random_df["connectivity_metric"] == metric_name)
        & (random_df["band"] == band_name)
        & (
            np.isclose(
                random_df["density"].astype(float),
                float(density),
            )
        )
    ]

    random_clustering = matching_random[
        "clustering"
    ].to_numpy(dtype=float)

    random_efficiency = matching_random[
        "global_efficiency"
    ].to_numpy(dtype=float)

    observed_clustering = float(
        observed_row["observed_clustering"]
    )

    observed_efficiency = float(
        observed_row["observed_global_efficiency"]
    )

    if not np.all(np.isfinite(random_clustering)):
        raise ValueError(
            f"Invalid clustering values: "
            f"{metric_name}, {band_name}, {density}"
        )

    if not np.all(np.isfinite(random_efficiency)):
        raise ValueError(
            f"Invalid efficiency values: "
            f"{metric_name}, {band_name}, {density}"
        )

    # Clustering: prespecified upper-tail test.
    clustering_p_upper = empirical_upper_tail_p(
        observed_clustering,
        random_clustering,
    )

    # Efficiency: two-sided test.
    efficiency_p_two_sided = empirical_two_sided_p(
        observed_efficiency,
        random_efficiency,
    )

    # Additional directional information.
    efficiency_p_lower = empirical_lower_tail_p(
        observed_efficiency,
        random_efficiency,
    )

    efficiency_p_upper = empirical_upper_tail_p(
        observed_efficiency,
        random_efficiency,
    )

    results.append({

        "connectivity_metric": metric_name,
        "band": band_name,
        "density": density,

        "n_random_networks": len(matching_random),

        "observed_clustering": observed_clustering,

        "random_mean_clustering": float(
            np.mean(random_clustering)
        ),

        "random_sd_clustering": float(
            np.std(random_clustering, ddof=1)
        ),

        "clustering_p_upper": clustering_p_upper,

        "observed_global_efficiency": observed_efficiency,

        "random_mean_global_efficiency": float(
            np.mean(random_efficiency)
        ),

        "random_sd_global_efficiency": float(
            np.std(random_efficiency, ddof=1)
        ),

        "efficiency_p_two_sided": efficiency_p_two_sided,

        "efficiency_p_lower": efficiency_p_lower,

        "efficiency_p_upper": efficiency_p_upper,
    })

    print(
        f"{metric_name:5s} | "
        f"{band_name:11s} | "
        f"density={density:.2f} | "
        f"clustering p={clustering_p_upper:.4f} | "
        f"efficiency p={efficiency_p_two_sided:.4f}"
    )


results_df = pd.DataFrame(results)


# ============================================================
# 7. APPLY FDR CORRECTION
# ============================================================

print("\nApplying Benjamini-Hochberg FDR correction...")

results_df["clustering_q_fdr"] = benjamini_hochberg(
    results_df["clustering_p_upper"].to_numpy()
)

results_df["efficiency_q_fdr"] = benjamini_hochberg(
    results_df["efficiency_p_two_sided"].to_numpy()
)

results_df["clustering_significant_fdr"] = (
    results_df["clustering_q_fdr"] < ALPHA
)

results_df["efficiency_significant_fdr"] = (
    results_df["efficiency_q_fdr"] < ALPHA
)


# ============================================================
# 8. ADD INTERPRETATION LABELS
# ============================================================

def classify_clustering(row):
    if row["clustering_significant_fdr"]:
        return "Significantly higher than G(n,m)"

    if row["clustering_p_upper"] <= ALPHA:
        return "Upper-tail p below 0.05; not FDR-significant"

    if row["clustering_ratio"] > 1:
        return "Numerically higher; not FDR-significant"

    return "Not higher than random reference"


def classify_efficiency(row):
    if row["efficiency_significant_fdr"]:
        if (
            row["observed_global_efficiency"]
            < row["random_mean_global_efficiency"]
        ):
            return "Significantly lower than G(n,m)"

        return "Significantly different from G(n,m)"

    return "No FDR-significant difference"


# Add the previously calculated ratio for classification.
ratio_lookup = summary_df[
    group_columns + ["clustering_ratio"]
].copy()

results_df = results_df.merge(
    ratio_lookup,
    on=group_columns,
    how="left",
    validate="one_to_one",
)

results_df["clustering_interpretation"] = results_df.apply(
    classify_clustering,
    axis=1,
)

results_df["efficiency_interpretation"] = results_df.apply(
    classify_efficiency,
    axis=1,
)


# ============================================================
# 9. SAVE DETAILED RESULTS
# ============================================================

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
)

print(f"\nDetailed results saved:\n{OUTPUT_FILE}")


# ============================================================
# 10. CREATE SUMMARY TABLE
# ============================================================

summary_rows = []

for metric_name in sorted(
    results_df["connectivity_metric"].unique()
):

    subset = results_df[
        results_df["connectivity_metric"] == metric_name
    ]

    for band_name in sorted(subset["band"].unique()):

        band_data = subset[
            subset["band"] == band_name
        ]

        summary_rows.append({

            "connectivity_metric": metric_name,
            "band": band_name,

            "clustering_fdr_significant": int(
                band_data["clustering_significant_fdr"].sum()
            ),

            "efficiency_fdr_significant": int(
                band_data["efficiency_significant_fdr"].sum()
            ),

            "mean_clustering_ratio": float(
                band_data["clustering_ratio"].mean()
            ),

            "mean_efficiency_ratio": float(
                (
                    band_data["observed_global_efficiency"]
                    / band_data["random_mean_global_efficiency"]
                ).mean()
            ),
        })


summary_results_df = pd.DataFrame(summary_rows)

summary_results_df.to_csv(
    SUMMARY_OUTPUT_FILE,
    index=False,
)

print(f"Summary table saved:\n{SUMMARY_OUTPUT_FILE}")


# ============================================================
# 11. PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 75)
print("EMPIRICAL NULL MODEL TESTING")
print("=" * 75)

print("\nCLUSTERING: UPPER-TAIL TEST + FDR")

print(
    results_df[
        [
            "connectivity_metric",
            "band",
            "density",
            "clustering_p_upper",
            "clustering_q_fdr",
            "clustering_significant_fdr",
        ]
    ].to_string(index=False)
)

print("\nGLOBAL EFFICIENCY: TWO-SIDED TEST + FDR")

print(
    results_df[
        [
            "connectivity_metric",
            "band",
            "density",
            "efficiency_p_two_sided",
            "efficiency_q_fdr",
            "efficiency_significant_fdr",
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 75)

print(
    "Clustering FDR-significant configurations:",
    int(results_df["clustering_significant_fdr"].sum()),
    "/",
    len(results_df),
)

print(
    "Efficiency FDR-significant configurations:",
    int(results_df["efficiency_significant_fdr"].sum()),
    "/",
    len(results_df),
)

print("\nSummary by frequency band:")
print(summary_results_df.to_string(index=False))

print("\nAnalysis completed successfully.")
