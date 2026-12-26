
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    / "dwpli_pairwise_results.csv"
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

TOP_N = 10


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading pairwise dwPLI results...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(INPUT_PATH)

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "band",
    "channel_i_id",
    "channel_j_id",
    "PLV",
    "PLI",
    "wPLI",
    "dwPLI",
    "n_valid_samples",
    "valid_fraction",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

print("Data loaded successfully.")
print(f"Rows: {len(df)}")
print(f"Bands: {df['band'].nunique()}")
print(f"Unique channel pairs: {df.groupby('band').size().iloc[0]}")


# ============================================================
# 3. CHECK DATA QUALITY
# ============================================================

print("\nDATA QUALITY CHECK")

quality_rows = []

for band in BANDS:

    subset = df[df["band"] == band].copy()

    negative_dwpli = int(
        (subset["dwPLI"] < 0).sum()
    )

    zero_dwpli = int(
        (subset["dwPLI"] == 0).sum()
    )

    positive_dwpli = int(
        (subset["dwPLI"] > 0).sum()
    )

    missing_dwpli = int(
        subset["dwPLI"].isna().sum()
    )

    quality_rows.append({

        "band": band,

        "number_of_pairs": len(subset),

        "negative_dwPLI": negative_dwpli,

        "zero_dwPLI": zero_dwpli,

        "positive_dwPLI": positive_dwpli,

        "missing_dwPLI": missing_dwpli,

        "minimum_dwPLI": subset["dwPLI"].min(),

        "maximum_dwPLI": subset["dwPLI"].max(),

        "mean_dwPLI": subset["dwPLI"].mean(),

        "median_dwPLI": subset["dwPLI"].median(),

    })

quality_df = pd.DataFrame(quality_rows)

quality_path = (
    RESULTS_DIR
    / "dwpli_pairwise_quality.csv"
)

quality_df.to_csv(
    quality_path,
    index=False
)

print(
    quality_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)


# ============================================================
# 4. TOP AND BOTTOM PAIRS
# ============================================================

print("\nTOP AND BOTTOM PAIRS")

ranked_rows = []

for band in BANDS:

    subset = df[
        (df["band"] == band)
        & df["dwPLI"].notna()
    ].copy()

    subset = subset.sort_values(
        "dwPLI",
        ascending=False
    )

    subset["rank_descending"] = np.arange(
        1,
        len(subset) + 1
    )

    ranked_rows.append(subset)

    print(f"\n{band.upper()}")

    print("\nHighest dwPLI:")

    print(
        subset.head(TOP_N)[
            [
                "channel_i_id",
                "channel_j_id",
                "dwPLI",
                "wPLI",
                "PLV",
                "valid_fraction",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}"
        )
    )

    print("\nLowest dwPLI:")

    print(
        subset.tail(TOP_N).sort_values(
            "dwPLI",
            ascending=True
        )[
            [
                "channel_i_id",
                "channel_j_id",
                "dwPLI",
                "wPLI",
                "PLV",
                "valid_fraction",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}"
        )
    )

ranked_df = pd.concat(
    ranked_rows,
    ignore_index=True
)

ranked_path = (
    RESULTS_DIR
    / "dwpli_pairwise_ranked.csv"
)

ranked_df.to_csv(
    ranked_path,
    index=False
)


# ============================================================
# 5. SPEARMAN CORRELATION
# ============================================================

print("\nSPEARMAN CORRELATION: wPLI vs dwPLI")

correlation_rows = []

for band in BANDS:

    subset = df[
        df["band"] == band
    ][
        ["wPLI", "dwPLI"]
    ].dropna()

    if (
        len(subset) < 3
        or subset["wPLI"].nunique() < 2
        or subset["dwPLI"].nunique() < 2
    ):

        rho = np.nan
        p_value = np.nan

    else:

        result = spearmanr(
            subset["wPLI"],
            subset["dwPLI"]
        )

        rho = float(result.statistic)
        p_value = float(result.pvalue)

    correlation_rows.append({

        "band": band,

        "n_pairs": len(subset),

        "spearman_rho": rho,

        "p_value": p_value,

    })

correlation_df = pd.DataFrame(
    correlation_rows
)

correlation_path = (
    RESULTS_DIR
    / "dwpli_spearman_correlation.csv"
)

correlation_df.to_csv(
    correlation_path,
    index=False
)

print(
    correlation_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# 6. DISTRIBUTION SUMMARY
# ============================================================

print("\nDWPLI DISTRIBUTION SUMMARY")

distribution_rows = []

for band in BANDS:

    values = df.loc[
        df["band"] == band,
        "dwPLI"
    ].dropna()

    distribution_rows.append({

        "band": band,

        "count": len(values),

        "mean": values.mean(),

        "median": values.median(),

        "std": values.std(),

        "min": values.min(),

        "q25": values.quantile(0.25),

        "q75": values.quantile(0.75),

        "max": values.max(),

        "negative_fraction": (
            (values < 0).mean()
            if len(values) > 0
            else np.nan
        ),

    })

distribution_df = pd.DataFrame(
    distribution_rows
)

distribution_path = (
    RESULTS_DIR
    / "dwpli_distribution_summary.csv"
)

distribution_df.to_csv(
    distribution_path,
    index=False
)

print(
    distribution_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)


# ============================================================
# 7. DWPLI DISTRIBUTION BOXPLOT
# ============================================================

print("\nGenerating dwPLI distribution plot...")

plot_data = [
    df.loc[
        df["band"] == band,
        "dwPLI"
    ].dropna().values
    for band in BANDS
]

fig, ax = plt.subplots(
    figsize=(12, 7)
)

ax.boxplot(
    plot_data,
    tick_labels=[
        band.replace("_", " ").capitalize()
        for band in BANDS
    ],
    showmeans=True,
    showfliers=True
)

ax.axhline(
    0,
    linestyle="--",
    linewidth=1
)

ax.set_title(
    "Pairwise dwPLI Distribution Across Frequency Bands"
)

ax.set_xlabel("Frequency band")
ax.set_ylabel("Debiased squared wPLI")

ax.grid(
    axis="y",
    alpha=0.3
)

fig.tight_layout()

boxplot_path = (
    FIGURES_DIR
    / "dwpli_pairwise_distribution.png"
)

fig.savefig(
    boxplot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Saved: {boxplot_path}")


# ============================================================
# 8. WPLI VS DWPLI SCATTER PLOTS
# ============================================================

print("\nGenerating wPLI vs dwPLI plots...")

fig, axes = plt.subplots(
    2,
    3,
    figsize=(17, 10),
    constrained_layout=True
)

axes = axes.flatten()

for index, band in enumerate(BANDS):

    ax = axes[index]

    subset = df[
        (df["band"] == band)
        & df["wPLI"].notna()
        & df["dwPLI"].notna()
    ]

    ax.scatter(
        subset["wPLI"],
        subset["dwPLI"],
        alpha=0.8
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=0.8
    )

    ax.set_title(
        band.replace("_", " ").capitalize()
    )

    ax.set_xlabel("Classical wPLI")
    ax.set_ylabel("Debiased squared wPLI")

    ax.grid(alpha=0.3)

fig.suptitle(
    "Classical wPLI vs Debiased Squared wPLI",
    fontsize=16
)

scatter_path = (
    FIGURES_DIR
    / "wpli_vs_dwpli_scatter.png"
)

fig.savefig(
    scatter_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Saved: {scatter_path}")


# ============================================================
# 9. TOP PAIRS ACROSS BANDS
# ============================================================

print("\nTOP 5 PAIRS PER BAND")

top_pairs = (
    ranked_df
    .sort_values(
        ["band", "dwPLI"],
        ascending=[True, False]
    )
    .groupby("band")
    .head(5)
)

top_pairs_path = (
    RESULTS_DIR
    / "dwpli_top5_pairs_per_band.csv"
)

top_pairs.to_csv(
    top_pairs_path,
    index=False
)


# ============================================================
# 10. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("PAIRWISE DWPLI VALIDATION COMPLETED")
print("=" * 65)

print(f"Frequency bands: {len(BANDS)}")
print("Expected pairs per band: 45")
print(f"Total expected observations: {len(BANDS) * 45}")

print("\nGenerated files:")

print("- results/dwpli_pairwise_quality.csv")
print("- results/dwpli_pairwise_ranked.csv")
print("- results/dwpli_spearman_correlation.csv")
print("- results/dwpli_distribution_summary.csv")
print("- results/dwpli_top5_pairs_per_band.csv")

print("- results/figures/dwpli_pairwise_distribution.png")
print("- results/figures/wpli_vs_dwpli_scatter.png")

print("=" * 65)
