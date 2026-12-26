
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    "/mnt/e/Neuroinformatics/P1_Neural_Signal_Processing"
)

INPUT_PATH = (
    PROJECT_DIR
    / "results"
    / "dynamic_connectivity_pairwise.csv"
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

METRICS = [
    "PLV",
    "PLI",
    "wPLI",
]

TOP_N = 10

PERSISTENCE_PERCENTILE = 75


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading dynamic pairwise connectivity results...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(INPUT_PATH)

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "band",
    "window_index",
    "window_start_seconds",
    "window_end_seconds",
    "window_center_seconds",
    "channel_i_id",
    "channel_j_id",
    "PLV",
    "PLI",
    "wPLI",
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

df["pair_label"] = (
    df["channel_i_id"].astype(str)
    + " - "
    + df["channel_j_id"].astype(str)
)

df = df.sort_values(
    [
        "band",
        "channel_i_id",
        "channel_j_id",
        "window_index",
    ]
).reset_index(drop=True)

n_windows = df["window_index"].nunique()

n_pairs = (
    df.groupby("band")["pair_label"]
    .nunique()
    .iloc[0]
)

expected_rows = (
    len(BANDS) * n_windows * n_pairs
)

print("Data loaded successfully.")
print(f"Rows: {len(df)}")
print(f"Bands: {len(BANDS)}")
print(f"Windows: {n_windows}")
print(f"Pairs per band: {n_pairs}")


# ============================================================
# 3. VALIDATE DATA STRUCTURE
# ============================================================

print("\nVALIDATING DATA STRUCTURE...")

if len(df) != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} rows, found {len(df)}"
    )

for band in BANDS:

    subset = df[df["band"] == band]

    if subset["window_index"].nunique() != n_windows:
        raise ValueError(
            f"Unexpected window count in {band}"
        )

    if subset.groupby("window_index")[
        "pair_label"
    ].nunique().min() != n_pairs:

        raise ValueError(
            f"Unexpected pair count in {band}"
        )

print("Data structure validated.")


# ============================================================
# 4. PAIRWISE DYNAMIC SUMMARY
# ============================================================

print("\nCALCULATING PAIRWISE DYNAMIC METRICS...")

summary_rows = []

for band in BANDS:

    band_df = df[
        df["band"] == band
    ].copy()

    for pair_label, pair_df in band_df.groupby(
        "pair_label",
        sort=False
    ):

        pair_df = pair_df.sort_values(
            "window_center_seconds"
        )

        row = {

            "band": band,

            "pair_label": pair_label,

            "channel_i_id": pair_df[
                "channel_i_id"
            ].iloc[0],

            "channel_j_id": pair_df[
                "channel_j_id"
            ].iloc[0],

            "n_windows": len(pair_df),

            "mean_valid_fraction": (
                pair_df["valid_fraction"].mean()
            ),

        }

        times = pair_df[
            "window_center_seconds"
        ].to_numpy(dtype=float)

        for metric in METRICS:

            values = pair_df[
                metric
            ].to_numpy(dtype=float)

            finite = np.isfinite(values)

            valid_values = values[finite]
            valid_times = times[finite]

            if len(valid_values) == 0:

                statistics = {
                    "mean": np.nan,
                    "median": np.nan,
                    "std": np.nan,
                    "minimum": np.nan,
                    "maximum": np.nan,
                    "range": np.nan,
                    "q25": np.nan,
                    "q75": np.nan,
                    "iqr": np.nan,
                    "slope_per_second": np.nan,
                }

            else:

                q25 = np.percentile(
                    valid_values,
                    25
                )

                q75 = np.percentile(
                    valid_values,
                    75
                )

                if len(valid_values) >= 2:
                    slope = np.polyfit(
                        valid_times,
                        valid_values,
                        1
                    )[0]
                else:
                    slope = np.nan

                statistics = {

                    "mean": np.mean(valid_values),

                    "median": np.median(valid_values),

                    "std": np.std(
                        valid_values,
                        ddof=1
                    ) if len(valid_values) > 1 else np.nan,

                    "minimum": np.min(valid_values),

                    "maximum": np.max(valid_values),

                    "range": (
                        np.max(valid_values)
                        - np.min(valid_values)
                    ),

                    "q25": q25,

                    "q75": q75,

                    "iqr": q75 - q25,

                    "slope_per_second": slope,

                }

            for statistic_name, value in statistics.items():

                row[
                    f"{metric}_{statistic_name}"
                ] = value

        summary_rows.append(row)


summary_df = pd.DataFrame(
    summary_rows
)

summary_path = (
    RESULTS_DIR
    / "dynamic_pairwise_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print(f"Summary saved: {summary_path}")


# ============================================================
# 5. PERSISTENCE ANALYSIS
# ============================================================

print("\nCALCULATING HIGH-VALUE PERSISTENCE...")

persistence_rows = []

for band in BANDS:

    band_df = df[
        df["band"] == band
    ].copy()

    for metric in METRICS:

        global_threshold = band_df[
            metric
        ].quantile(
            PERSISTENCE_PERCENTILE / 100
        )

        for pair_label, pair_df in band_df.groupby(
            "pair_label",
            sort=False
        ):

            values = pair_df[
                metric
            ].dropna()

            if len(values) == 0:
                persistence_fraction = np.nan
                n_above = 0

            else:

                n_above = int(
                    (values > global_threshold).sum()
                )

                persistence_fraction = (
                    n_above / len(values)
                )

            persistence_rows.append({

                "band": band,

                "metric": metric,

                "pair_label": pair_label,

                "global_q75_threshold": global_threshold,

                "n_windows_above_q75": n_above,

                "n_valid_windows": len(values),

                "persistence_fraction": persistence_fraction,

            })


persistence_df = pd.DataFrame(
    persistence_rows
)

persistence_path = (
    RESULTS_DIR
    / "dynamic_pairwise_persistence.csv"
)

persistence_df.to_csv(
    persistence_path,
    index=False
)

print(f"Persistence results saved: {persistence_path}")


# ============================================================
# 6. TOP PAIRS: MEAN CONNECTIVITY
# ============================================================

print("\nTOP PAIRS BY MEAN CONNECTIVITY...")

top_mean_rows = []

for band in BANDS:

    for metric in METRICS:

        column = f"{metric}_mean"

        subset = summary_df[
            summary_df["band"] == band
        ].sort_values(
            column,
            ascending=False
        )

        top = subset.head(TOP_N).copy()

        top["metric"] = metric

        top["rank"] = np.arange(
            1,
            len(top) + 1
        )

        top_mean_rows.append(top)

        print(
            f"\n{band.upper()} - {metric}"
        )

        print(
            top[
                [
                    "rank",
                    "pair_label",
                    column,
                    f"{metric}_std",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}"
            )
        )


top_mean_df = pd.concat(
    top_mean_rows,
    ignore_index=True
)

top_mean_path = (
    RESULTS_DIR
    / "dynamic_pairwise_top_mean.csv"
)

top_mean_df.to_csv(
    top_mean_path,
    index=False
)


# ============================================================
# 7. TOP PAIRS: TEMPORAL VARIABILITY
# ============================================================

print("\nTOP PAIRS BY TEMPORAL VARIABILITY...")

top_variability_rows = []

for band in BANDS:

    for metric in METRICS:

        column = f"{metric}_std"

        subset = summary_df[
            summary_df["band"] == band
        ].sort_values(
            column,
            ascending=False
        )

        top = subset.head(TOP_N).copy()

        top["metric"] = metric

        top["rank"] = np.arange(
            1,
            len(top) + 1
        )

        top_variability_rows.append(top)

        print(
            f"\n{band.upper()} - {metric}"
        )

        print(
            top[
                [
                    "rank",
                    "pair_label",
                    column,
                    f"{metric}_mean",
                    f"{metric}_range",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}"
            )
        )


top_variability_df = pd.concat(
    top_variability_rows,
    ignore_index=True
)

top_variability_path = (
    RESULTS_DIR
    / "dynamic_pairwise_top_variability.csv"
)

top_variability_df.to_csv(
    top_variability_path,
    index=False
)


# ============================================================
# 8. PAIRWISE TEMPORAL HEATMAPS
# ============================================================

print("\nGENERATING PAIRWISE TEMPORAL HEATMAPS...")

for metric in METRICS:

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(19, 13),
        constrained_layout=True
    )

    axes = axes.flatten()

    for index, band in enumerate(BANDS):

        ax = axes[index]

        subset = df[
            df["band"] == band
        ].copy()

        pivot = subset.pivot(
            index="pair_label",
            columns="window_index",
            values=metric
        )

        # Order pairs by mean metric value
        pair_order = (
            pivot.mean(axis=1)
            .sort_values(ascending=False)
            .index
        )

        pivot = pivot.loc[pair_order]

        image = ax.imshow(
            pivot.to_numpy(),
            aspect="auto",
            interpolation="nearest",
            cmap="viridis",
            vmin=0,
            vmax=1
        )

        ax.set_title(
            band.replace("_", " ").capitalize()
        )

        ax.set_xlabel(
            "Window index"
        )

        ax.set_ylabel(
            "Channel pair"
        )

        ax.set_xticks(
            range(n_windows)
        )

        ax.set_xticklabels(
            range(1, n_windows + 1)
        )

        ax.set_yticks(
            range(n_pairs)
        )

        ax.set_yticklabels(
            pivot.index,
            fontsize=6
        )

        fig.colorbar(
            image,
            ax=ax,
            shrink=0.8
        )

    fig.suptitle(
        f"Dynamic Pairwise {metric} Across Frequency Bands",
        fontsize=16
    )

    figure_path = (
        FIGURES_DIR
        / f"dynamic_pairwise_{metric.lower()}_heatmap.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {figure_path}")


# ============================================================
# 9. TEMPORAL VARIABILITY HEATMAPS
# ============================================================

print("\nGENERATING TEMPORAL VARIABILITY HEATMAPS...")

for metric in METRICS:

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 9),
        constrained_layout=True
    )

    axes = axes.flatten()

    for index, band in enumerate(BANDS):

        ax = axes[index]

        subset = summary_df[
            summary_df["band"] == band
        ].copy()

        subset = subset.sort_values(
            f"{metric}_std",
            ascending=False
        )

        values = subset[
            f"{metric}_std"
        ].to_numpy()

        labels = subset[
            "pair_label"
        ].tolist()

        image = ax.imshow(
            values[:, np.newaxis],
            aspect="auto",
            interpolation="nearest",
            cmap="magma"
        )

        ax.set_title(
            band.replace("_", " ").capitalize()
        )

        ax.set_ylabel(
            "Channel pair"
        )

        ax.set_xticks([])

        ax.set_yticks(
            range(len(labels))
        )

        ax.set_yticklabels(
            labels,
            fontsize=6
        )

        fig.colorbar(
            image,
            ax=ax,
            shrink=0.8,
            label=f"{metric} SD"
        )

    fig.suptitle(
        f"Temporal Variability of Pairwise {metric}",
        fontsize=16
    )

    figure_path = (
        FIGURES_DIR
        / f"dynamic_pairwise_{metric.lower()}_variability.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {figure_path}")


# ============================================================
# 10. PERSISTENCE SUMMARY
# ============================================================

print("\nTOP PAIRS BY HIGH-VALUE PERSISTENCE...")

for band in BANDS:

    for metric in METRICS:

        subset = persistence_df[
            (persistence_df["band"] == band)
            & (persistence_df["metric"] == metric)
        ].sort_values(
            "persistence_fraction",
            ascending=False
        )

        print(
            f"\n{band.upper()} - {metric}"
        )

        print(
            subset.head(5)[
                [
                    "pair_label",
                    "global_q75_threshold",
                    "n_windows_above_q75",
                    "persistence_fraction",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}"
            )
        )


# ============================================================
# 11. FINAL VALIDATION
# ============================================================

print("\nFINAL VALIDATION")

print(f"Expected pairwise observations: {expected_rows}")
print(f"Actual pairwise observations: {len(df)}")

print(f"Pairs per band: {n_pairs}")
print(f"Windows per pair: {n_windows}")

if len(summary_df) != len(BANDS) * n_pairs:
    raise RuntimeError(
        "Unexpected number of pairwise summary rows."
    )

if len(persistence_df) != len(BANDS) * len(METRICS) * n_pairs:
    raise RuntimeError(
        "Unexpected number of persistence rows."
    )

print("\n" + "=" * 65)
print("DYNAMIC PAIRWISE ANALYSIS COMPLETED")
print("=" * 65)

print("\nGenerated files:")

print("- results/dynamic_pairwise_summary.csv")
print("- results/dynamic_pairwise_persistence.csv")
print("- results/dynamic_pairwise_top_mean.csv")
print("- results/dynamic_pairwise_top_variability.csv")

print("- results/figures/dynamic_pairwise_plv_heatmap.png")
print("- results/figures/dynamic_pairwise_pli_heatmap.png")
print("- results/figures/dynamic_pairwise_wpli_heatmap.png")

print("- results/figures/dynamic_pairwise_plv_variability.png")
print("- results/figures/dynamic_pairwise_pli_variability.png")
print("- results/figures/dynamic_pairwise_wpli_variability.png")

print("=" * 65)
