
#!/usr/bin/env python3
"""
25_refined_empirical_testing.py

Refined empirical testing of observed network metrics
against the previously generated G(n,m) random networks.

No new random networks are generated.

Clustering:
    One-sided upper-tail empirical test.

Global efficiency:
    Two-sided empirical test calculated as:
    min(1, 2 * min(p_lower, p_upper)).

FDR:
    Benjamini-Hochberg correction is applied separately
    for each connectivity metric and each endpoint.

Important:
    The two-sided tail-doubling method is a conventional
    empirical approximation. For strongly discrete or
    asymmetric null distributions, its calibration should
    be interpreted cautiously.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

OBSERVED_FILE = (
    RESULTS_DIR / "small_world_extended_observed.csv"
)

RANDOM_FILE = (
    RESULTS_DIR / "small_world_extended_random_networks.csv"
)

OUTPUT_FILE = (
    RESULTS_DIR / "small_world_refined_empirical_tests.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR / "small_world_refined_summary.csv"
)

EXPECTED_CONFIGURATIONS = 48
EXPECTED_RANDOM_NETWORKS = 2000

CONNECTIVITY_METRICS = ["dwPLI", "wPLI"]

ALPHA = 0.05


# ============================================================
# 2. BENJAMINI-HOCHBERG CORRECTION
# ============================================================

def benjamini_hochberg(p_values):
    """Calculate BH-adjusted p-values."""

    p_values = np.asarray(p_values, dtype=float)

    if np.any(~np.isfinite(p_values)):
        raise ValueError("Non-finite p-values detected.")

    if np.any((p_values < 0) | (p_values > 1)):
        raise ValueError("Invalid p-values detected.")

    n = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    ranks = np.arange(1, n + 1)

    adjusted_sorted = sorted_p * n / ranks

    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(adjusted_sorted, 0, 1)

    adjusted = np.empty(n, dtype=float)

    adjusted[order] = adjusted_sorted

    return adjusted


# ============================================================
# 3. EMPIRICAL P-VALUE FUNCTIONS
# ============================================================

def empirical_upper_p(observed, random_values):
    """Upper-tail Monte Carlo p-value."""

    random_values = np.asarray(random_values, dtype=float)

    count = np.sum(random_values >= observed)

    return (count + 1) / (len(random_values) + 1)


def empirical_lower_p(observed, random_values):
    """Lower-tail Monte Carlo p-value."""

    random_values = np.asarray(random_values, dtype=float)

    count = np.sum(random_values <= observed)

    return (count + 1) / (len(random_values) + 1)


def empirical_two_sided_p(observed, random_values):
    """
    Two-sided empirical p-value using doubled smaller tail.

    The +1 correction is applied to each one-sided Monte Carlo
    estimate before calculating the two-sided value.
    """

    p_lower = empirical_lower_p(
        observed,
        random_values,
    )

    p_upper = empirical_upper_p(
        observed,
        random_values,
    )

    p_two_sided = min(
        1.0,
        2.0 * min(p_lower, p_upper),
    )

    return p_lower, p_upper, p_two_sided


# ============================================================
# 4. LOAD DATA
# ============================================================

print("\nLoading previously generated results...")

if not OBSERVED_FILE.exists():
    raise FileNotFoundError(OBSERVED_FILE)

if not RANDOM_FILE.exists():
    raise FileNotFoundError(RANDOM_FILE)

observed_df = pd.read_csv(OBSERVED_FILE)

random_df = pd.read_csv(RANDOM_FILE)

required_observed = [
    "connectivity_metric",
    "band",
    "density",
    "observed_clustering",
    "observed_global_efficiency",
]

required_random = [
    "connectivity_metric",
    "band",
    "density",
    "random_network",
    "clustering",
    "global_efficiency",
]

for column in required_observed:
    if column not in observed_df.columns:
        raise KeyError(
            f"Missing observed column: {column}"
        )

for column in required_random:
    if column not in random_df.columns:
        raise KeyError(
            f"Missing random column: {column}"
        )

if len(observed_df) != EXPECTED_CONFIGURATIONS:
    raise ValueError(
        f"Expected {EXPECTED_CONFIGURATIONS} configurations, "
        f"found {len(observed_df)}."
    )

expected_random_rows = (
    EXPECTED_CONFIGURATIONS * EXPECTED_RANDOM_NETWORKS
)

if len(random_df) != expected_random_rows:
    raise ValueError(
        f"Expected {expected_random_rows} random records, "
        f"found {len(random_df)}."
    )

print(f"Observed configurations: {len(observed_df)}")
print(f"Random network records: {len(random_df)}")


# ============================================================
# 5. VALIDATE RANDOM GROUPS
# ============================================================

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
        "Unexpected number of random network groups."
    )

if not np.all(
    group_sizes.values == EXPECTED_RANDOM_NETWORKS
):
    raise ValueError(
        "At least one group does not contain 2000 networks."
    )

print("Random network validation passed.")


# ============================================================
# 6. CALCULATE EMPIRICAL TESTS
# ============================================================

results = []

print("\nCalculating refined empirical p-values...\n")

for _, row in observed_df.iterrows():

    metric_name = row["connectivity_metric"]
    band_name = row["band"]
    density = float(row["density"])

    matching = random_df[
        (random_df["connectivity_metric"] == metric_name)
        & (random_df["band"] == band_name)
        & (
            np.isclose(
                random_df["density"].astype(float),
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

    if len(random_clustering) != EXPECTED_RANDOM_NETWORKS:
        raise ValueError(
            f"Incorrect random sample size: "
            f"{metric_name}, {band_name}, {density}"
        )

    if not np.all(np.isfinite(random_clustering)):
        raise ValueError("Non-finite clustering values.")

    if not np.all(np.isfinite(random_efficiency)):
        raise ValueError("Non-finite efficiency values.")

    observed_clustering = float(
        row["observed_clustering"]
    )

    observed_efficiency = float(
        row["observed_global_efficiency"]
    )

    # Clustering: upper-tail test.
    clustering_p_upper = empirical_upper_p(
        observed_clustering,
        random_clustering,
    )

    # Efficiency: lower-tail, upper-tail and two-sided tests.
    (
        efficiency_p_lower,
        efficiency_p_upper,
        efficiency_p_two_sided,
    ) = empirical_two_sided_p(
        observed_efficiency,
        random_efficiency,
    )

    random_clustering_mean = float(
        np.mean(random_clustering)
    )

    random_efficiency_mean = float(
        np.mean(random_efficiency)
    )

    clustering_ratio = (
        observed_clustering / random_clustering_mean
        if random_clustering_mean > 0
        else np.nan
    )

    efficiency_ratio = (
        observed_efficiency / random_efficiency_mean
        if random_efficiency_mean > 0
        else np.nan
    )

    if efficiency_p_lower < efficiency_p_upper:
        efficiency_direction = "lower_than_random"
    elif efficiency_p_upper < efficiency_p_lower:
        efficiency_direction = "higher_than_random"
    else:
        efficiency_direction = "similar_tail_probability"

    results.append({

        "connectivity_metric": metric_name,
        "band": band_name,
        "density": density,

        "n_random_networks": len(matching),

        "observed_clustering": observed_clustering,

        "random_mean_clustering": random_clustering_mean,

        "clustering_ratio": clustering_ratio,

        "clustering_p_upper": clustering_p_upper,

        "observed_global_efficiency": observed_efficiency,

        "random_mean_global_efficiency": random_efficiency_mean,

        "efficiency_ratio": efficiency_ratio,

        "efficiency_p_lower": efficiency_p_lower,

        "efficiency_p_upper": efficiency_p_upper,

        "efficiency_p_two_sided": efficiency_p_two_sided,

        "efficiency_direction": efficiency_direction,
    })

    print(
        f"{metric_name:5s} | "
        f"{band_name:11s} | "
        f"density={density:.2f} | "
        f"clustering p={clustering_p_upper:.4f} | "
        f"efficiency p2={efficiency_p_two_sided:.4f}"
    )


results_df = pd.DataFrame(results)


# ============================================================
# 7. APPLY FDR SEPARATELY
# ============================================================

print("\nApplying Benjamini-Hochberg correction...")

results_df["clustering_q_fdr"] = np.nan

results_df["efficiency_q_fdr"] = np.nan

for metric_name in CONNECTIVITY_METRICS:

    mask = (
        results_df["connectivity_metric"] == metric_name
    )

    results_df.loc[
        mask,
        "clustering_q_fdr",
    ] = benjamini_hochberg(
        results_df.loc[
            mask,
            "clustering_p_upper",
        ].to_numpy()
    )

    results_df.loc[
        mask,
        "efficiency_q_fdr",
    ] = benjamini_hochberg(
        results_df.loc[
            mask,
            "efficiency_p_two_sided",
        ].to_numpy()
    )


# ============================================================
# 8. SIGNIFICANCE FLAGS
# ============================================================

results_df["clustering_significant_fdr"] = (
    results_df["clustering_q_fdr"] < ALPHA
)

results_df["efficiency_significant_fdr"] = (
    results_df["efficiency_q_fdr"] < ALPHA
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
# 10. SUMMARY BY CONNECTIVITY METRIC AND BAND
# ============================================================

summary_rows = []

for metric_name in CONNECTIVITY_METRICS:

    metric_subset = results_df[
        results_df["connectivity_metric"] == metric_name
    ]

    for band_name in sorted(
        metric_subset["band"].unique()
    ):

        band_subset = metric_subset[
            metric_subset["band"] == band_name
        ]

        summary_rows.append({

            "connectivity_metric": metric_name,
            "band": band_name,

            "clustering_significant_fdr": int(
                band_subset[
                    "clustering_significant_fdr"
                ].sum()
            ),

            "efficiency_significant_fdr": int(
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

summary_df.to_csv(
    SUMMARY_FILE,
    index=False,
)

print(f"\nSummary saved:\n{SUMMARY_FILE}")


# ============================================================
# 11. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("REFINED EMPIRICAL NULL MODEL TESTING")
print("=" * 75)

print("\nCLUSTERING: UPPER-TAIL TEST")

for metric_name in CONNECTIVITY_METRICS:

    subset = results_df[
        results_df["connectivity_metric"] == metric_name
    ]

    print(
        f"{metric_name}: "
        f"{int(subset['clustering_significant_fdr'].sum())}/24 "
        "significant after FDR"
    )


print("\nGLOBAL EFFICIENCY: TWO-SIDED TEST")

for metric_name in CONNECTIVITY_METRICS:

    subset = results_df[
        results_df["connectivity_metric"] == metric_name
    ]

    print(
        f"{metric_name}: "
        f"{int(subset['efficiency_significant_fdr'].sum())}/24 "
        "significant after FDR"
    )


print("\nDETAILED RESULTS")

print(
    results_df[
        [
            "connectivity_metric",
            "band",
            "density",
            "clustering_ratio",
            "clustering_p_upper",
            "clustering_q_fdr",
            "clustering_significant_fdr",
            "efficiency_ratio",
            "efficiency_p_lower",
            "efficiency_p_upper",
            "efficiency_p_two_sided",
            "efficiency_q_fdr",
            "efficiency_significant_fdr",
            "efficiency_direction",
        ]
    ].to_string(index=False)
)

print("\nSUMMARY BY BAND")
print(summary_df.to_string(index=False))

print("\nAnalysis completed successfully.")
