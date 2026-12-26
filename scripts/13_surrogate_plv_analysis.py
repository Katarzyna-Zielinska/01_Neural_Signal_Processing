
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import percentileofscore
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================

PROJECT_DIR = Path(
    "/mnt/e/Neuroinformatics/P1_Neural_Signal_Processing"
)

INPUT_PATH = PROJECT_DIR / "results" / "hilbert_results.npz"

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

AMPLITUDE_PERCENTILE = 20
EDGE_TRIM_SECONDS = 2.0

N_SURROGATES = 500
MIN_SHIFT_SECONDS = 5.0
RANDOM_SEED = 42

# One-sided empirical test.
# A surrogate is considered at least as extreme
# when its PLV is >= observed PLV.


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading Hilbert results...")

if not INPUT_PATH.exists():
    raise FileNotFoundError(INPUT_PATH)

data = np.load(INPUT_PATH)

time = data["time"]
fs = float(data["fs"])

channel_ids = data["channel_ids"]
channel_locations = data["channel_locations"]

n_samples = len(time)
n_channels = len(channel_ids)

edge_samples = int(EDGE_TRIM_SECONDS * fs)

valid_slice = slice(
    edge_samples,
    n_samples - edge_samples
)

time_valid = time[valid_slice]

rng = np.random.default_rng(RANDOM_SEED)

print("Data loaded.")
print(f"Sampling frequency: {fs:.3f} Hz")
print(f"Channels: {n_channels}")
print(f"Surrogates per pair: {N_SURROGATES}")


# ============================================================
# 3. PLV FUNCTION
# ============================================================

def calculate_pair_plv(
    phase_a,
    phase_b,
    amplitude_a,
    amplitude_b,
    percentile=20
):

    finite = (
        np.isfinite(phase_a)
        & np.isfinite(phase_b)
        & np.isfinite(amplitude_a)
        & np.isfinite(amplitude_b)
    )

    if np.sum(finite) < 2:
        return np.nan, 0.0, 0

    threshold_a = np.percentile(
        amplitude_a[finite],
        percentile
    )

    threshold_b = np.percentile(
        amplitude_b[finite],
        percentile
    )

    mask = (
        finite
        & (amplitude_a > threshold_a)
        & (amplitude_b > threshold_b)
    )

    n_valid = int(np.sum(mask))

    if n_valid < 2:
        return np.nan, n_valid / len(phase_a), n_valid

    phase_difference = (
        phase_a[mask] - phase_b[mask]
    )

    plv = np.abs(
        np.mean(np.exp(1j * phase_difference))
    )

    return float(plv), n_valid / len(phase_a), n_valid


# ============================================================
# 4. SURROGATE SHIFT FUNCTION
# ============================================================

def generate_shifted_indices(
    n,
    min_shift,
    rng
):

    # Choose a random circular shift sufficiently far
    # from zero and from a complete circular rotation.

    lower = min_shift
    upper = n - min_shift

    if upper <= lower:
        raise ValueError(
            "Signal is too short for the selected shift."
        )

    return int(rng.integers(lower, upper))


# ============================================================
# 5. ANALYSIS
# ============================================================

min_shift_samples = int(
    MIN_SHIFT_SECONDS * fs
)

rows = []

print("\nStarting surrogate PLV analysis...")

for band in BANDS:

    print(f"\nProcessing band: {band}")

    phase = data[
        f"{band}_phase"
    ][valid_slice, :].astype(np.float64)

    amplitude = data[
        f"{band}_amplitude"
    ][valid_slice, :].astype(np.float64)

    n = len(phase)

    for i in range(n_channels):

        for j in range(i + 1, n_channels):

            observed_plv, valid_fraction, n_valid = (
                calculate_pair_plv(
                    phase[:, i],
                    phase[:, j],
                    amplitude[:, i],
                    amplitude[:, j],
                    AMPLITUDE_PERCENTILE
                )
            )

            if not np.isfinite(observed_plv):
                continue

            surrogate_values = []

            for iteration in range(N_SURROGATES):

                shift = generate_shifted_indices(
                    n,
                    min_shift_samples,
                    rng
                )

                shifted_phase = np.roll(
                    phase[:, j],
                    shift
                )

                shifted_amplitude = np.roll(
                    amplitude[:, j],
                    shift
                )

                surrogate_plv, _, _ = (
                    calculate_pair_plv(
                        phase[:, i],
                        shifted_phase,
                        amplitude[:, i],
                        shifted_amplitude,
                        AMPLITUDE_PERCENTILE
                    )
                )

                if np.isfinite(surrogate_plv):
                    surrogate_values.append(
                        surrogate_plv
                    )

            surrogate_values = np.asarray(
                surrogate_values
            )

            if len(surrogate_values) == 0:
                continue

            # Empirical one-sided p-value.
            p_value = (
                1 + np.sum(
                    surrogate_values >= observed_plv
                )
            ) / (
                1 + len(surrogate_values)
            )

            surrogate_mean = np.mean(
                surrogate_values
            )

            surrogate_std = np.std(
                surrogate_values,
                ddof=1
            )

            surrogate_95 = np.percentile(
                surrogate_values,
                95
            )

            rows.append({

                "band": band,

                "channel_i_index": i,
                "channel_j_index": j,

                "channel_i_id": int(channel_ids[i]),
                "channel_j_id": int(channel_ids[j]),

                "channel_i_location": str(
                    channel_locations[i]
                ),

                "channel_j_location": str(
                    channel_locations[j]
                ),

                "observed_PLV": observed_plv,

                "surrogate_mean": surrogate_mean,
                "surrogate_std": surrogate_std,
                "surrogate_95th_percentile": surrogate_95,

                "PLV_difference": (
                    observed_plv - surrogate_mean
                ),

                "valid_fraction": valid_fraction,
                "valid_samples": n_valid,

                "n_surrogates": len(surrogate_values),

                "p_value": p_value,

            })

    print(
        f"Completed band: {band}"
    )


# ============================================================
# 6. MULTIPLE TESTING CORRECTION
# ============================================================

results = pd.DataFrame(rows)

if results.empty:
    raise RuntimeError(
        "No valid surrogate results were generated."
    )

# Correct all pair-by-band tests together.
reject, p_adjusted, _, _ = multipletests(
    results["p_value"].values,
    alpha=0.05,
    method="fdr_bh"
)

results["p_fdr"] = p_adjusted
results["significant_fdr"] = reject

results["above_surrogate_95"] = (
    results["observed_PLV"]
    > results["surrogate_95th_percentile"]
)


# ============================================================
# 7. SAVE RESULTS
# ============================================================

output_path = (
    RESULTS_DIR / "surrogate_plv_results.csv"
)

results.to_csv(
    output_path,
    index=False
)

print(f"\nResults saved: {output_path}")


# ============================================================
# 8. SUMMARY
# ============================================================

summary = (
    results.groupby("band")
    .agg(
        mean_observed_PLV=("observed_PLV", "mean"),
        mean_surrogate_PLV=("surrogate_mean", "mean"),
        mean_PLV_difference=("PLV_difference", "mean"),
        significant_pairs=("significant_fdr", "sum"),
        total_pairs=("significant_fdr", "count"),
        mean_valid_fraction=("valid_fraction", "mean"),
    )
    .reset_index()
)

summary_path = (
    RESULTS_DIR / "surrogate_plv_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)

print("\nSURROGATE PLV SUMMARY")
print(summary.to_string(index=False))


# ============================================================
# 9. PLOT OBSERVED VS SURROGATE PLV
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(17, 10),
    constrained_layout=True
)

axes = axes.flatten()

for index, band in enumerate(BANDS):

    ax = axes[index]

    subset = results[
        results["band"] == band
    ]

    x = np.arange(len(subset))

    ax.scatter(
        x,
        subset["observed_PLV"],
        label="Observed PLV",
        s=22
    )

    ax.scatter(
        x,
        subset["surrogate_mean"],
        label="Mean surrogate PLV",
        s=22
    )

    ax.plot(
        x,
        subset["surrogate_95th_percentile"],
        label="Surrogate 95th percentile",
        linestyle="--"
    )

    ax.set_title(
        f"{band.capitalize()}"
    )

    ax.set_xlabel("Channel pair")
    ax.set_ylabel("PLV")
    ax.set_ylim(0, 1)

    ax.grid(alpha=0.3)

    ax.legend(fontsize=7)

fig.suptitle(
    "Observed and Surrogate PLV",
    fontsize=16
)

figure_path = (
    FIGURES_DIR / "surrogate_plv_comparison.png"
)

fig.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"\nFigure saved: {figure_path}")


# ============================================================
# 10. SIGNIFICANCE HEATMAPS
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(17, 11),
    constrained_layout=True
)

axes = axes.flatten()

for index, band in enumerate(BANDS):

    ax = axes[index]

    matrix = np.zeros(
        (n_channels, n_channels)
    )

    subset = results[
        results["band"] == band
    ]

    for _, row in subset.iterrows():

        i = int(row["channel_i_index"])
        j = int(row["channel_j_index"])

        matrix[i, j] = float(
            row["p_fdr"]
        )

        matrix[j, i] = float(
            row["p_fdr"]
        )

    np.fill_diagonal(
        matrix,
        np.nan
    )

    image = ax.imshow(
        matrix,
        cmap="viridis_r",
        vmin=0,
        vmax=0.05,
        interpolation="nearest"
    )

    ax.set_title(
        f"{band.capitalize()} FDR p-values"
    )

    ax.set_xlabel("Channel")
    ax.set_ylabel("Channel")

    ax.set_xticks(range(n_channels))
    ax.set_yticks(range(n_channels))

    fig.colorbar(
        image,
        ax=ax,
        label="FDR-adjusted p-value"
    )

fig.suptitle(
    "Surrogate PLV Statistical Significance",
    fontsize=16
)

significance_path = (
    FIGURES_DIR / "surrogate_plv_significance.png"
)

fig.savefig(
    significance_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"Significance figure saved: {significance_path}")


# ============================================================
# 11. FINAL REPORT
# ============================================================

print("\n" + "=" * 55)
print("SURROGATE PLV ANALYSIS COMPLETED")
print("=" * 55)

print(f"Frequency bands: {len(BANDS)}")
print(f"Surrogates per pair: {N_SURROGATES}")
print(f"Total tests: {len(results)}")

print(
    "FDR-significant pairs:",
    int(results["significant_fdr"].sum())
)

print("\nGenerated files:")
print("- results/surrogate_plv_results.csv")
print("- results/surrogate_plv_summary.csv")
print("- results/figures/surrogate_plv_comparison.png")
print("- results/figures/surrogate_plv_significance.png")

print("=" * 55)
