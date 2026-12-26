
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
    / "hilbert_results.npz"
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

WINDOW_SECONDS = 10
STEP_SECONDS = 5

EDGE_TRIM_SECONDS = 4

AMPLITUDE_PERCENTILE = 20

METRICS = [
    "PLV",
    "PLI",
    "wPLI",
]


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

print("Data loaded successfully.")

print(f"Sampling frequency: {fs:.6f} Hz")
print(f"Original duration: {n_samples / fs:.2f} s")
print(f"Number of channels: {n_channels}")


# ============================================================
# 3. EDGE TRIMMING
# ============================================================

edge_samples = int(
    EDGE_TRIM_SECONDS * fs
)

if 2 * edge_samples >= n_samples:
    raise ValueError(
        "Edge trimming is too large."
    )

analysis_start = edge_samples
analysis_end = n_samples - edge_samples

analysis_time = time[
    analysis_start:analysis_end
]

analysis_duration = (
    len(analysis_time) / fs
)

print("\nEDGE TRIMMING")

print(f"Trimming: {EDGE_TRIM_SECONDS} s per side")
print(f"Remaining duration: {analysis_duration:.2f} s")


# ============================================================
# 4. WINDOW CONFIGURATION
# ============================================================

window_samples = int(
    WINDOW_SECONDS * fs
)

step_samples = int(
    STEP_SECONDS * fs
)

if window_samples <= 1 or step_samples <= 0:
    raise ValueError(
        "Invalid window or step size."
    )

if window_samples > len(analysis_time):
    raise ValueError(
        "Window is longer than the available signal."
    )

window_starts = np.arange(
    0,
    len(analysis_time) - window_samples + 1,
    step_samples
)

n_windows = len(window_starts)

print("\nWINDOW CONFIGURATION")

print(f"Window length: {WINDOW_SECONDS} s")
print(f"Step: {STEP_SECONDS} s")
print(f"Number of windows: {n_windows}")


# ============================================================
# 5. METRIC FUNCTION
# ============================================================

def calculate_metrics(
    phase_a,
    phase_b,
    amplitude_a,
    amplitude_b,
    percentile=20,
):
    """
    Calculate PLV, PLI and classical amplitude-weighted wPLI.

    The same finite-data and amplitude mask is applied
    to all three metrics.
    """

    finite_mask = (
        np.isfinite(phase_a)
        & np.isfinite(phase_b)
        & np.isfinite(amplitude_a)
        & np.isfinite(amplitude_b)
    )

    n_finite = int(
        np.sum(finite_mask)
    )

    if n_finite < 2:
        return np.nan, np.nan, np.nan, 0, 0.0

    threshold_a = np.percentile(
        amplitude_a[finite_mask],
        percentile
    )

    threshold_b = np.percentile(
        amplitude_b[finite_mask],
        percentile
    )

    mask = (
        finite_mask
        & (amplitude_a > threshold_a)
        & (amplitude_b > threshold_b)
    )

    n_valid = int(
        np.sum(mask)
    )

    valid_fraction = (
        n_valid / len(phase_a)
    )

    if n_valid < 2:
        return (
            np.nan,
            np.nan,
            np.nan,
            n_valid,
            valid_fraction
        )

    phase_difference = (
        phase_a[mask] - phase_b[mask]
    )

    # --------------------------------------------------------
    # PLV
    # --------------------------------------------------------

    plv = np.abs(
        np.mean(
            np.exp(1j * phase_difference)
        )
    )

    # --------------------------------------------------------
    # PLI
    # --------------------------------------------------------

    imaginary_phase = np.sin(
        phase_difference
    )

    pli = np.abs(
        np.mean(
            np.sign(imaginary_phase)
        )
    )

    # --------------------------------------------------------
    # Classical amplitude-weighted wPLI
    # --------------------------------------------------------

    amplitude_product = (
        amplitude_a[mask] * amplitude_b[mask]
    )

    imaginary_cross = (
        amplitude_product * imaginary_phase
    )

    denominator = np.sum(
        np.abs(imaginary_cross)
    )

    if denominator <= np.finfo(float).eps:

        wpli = np.nan

    else:

        wpli = (
            np.abs(np.sum(imaginary_cross))
            / denominator
        )

    return (
        float(plv),
        float(pli),
        float(wpli),
        n_valid,
        float(valid_fraction)
    )


# ============================================================
# 6. ANALYSIS INITIALIZATION
# ============================================================

pairwise_rows = []
window_summary_rows = []

matrix_results = {
    metric: {}
    for metric in METRICS
}

valid_fraction_results = {}

total_pairs = (
    n_channels * (n_channels - 1) // 2
)


# ============================================================
# 7. PROCESS ALL FREQUENCY BANDS
# ============================================================

for band in BANDS:

    print(f"\nProcessing band: {band}")

    phase_all = data[
        f"{band}_phase"
    ].astype(np.float64)

    amplitude_all = data[
        f"{band}_amplitude"
    ].astype(np.float64)

    expected_shape = (
        n_samples,
        n_channels
    )

    if phase_all.shape != expected_shape:
        raise ValueError(
            f"Unexpected phase shape for {band}"
        )

    if amplitude_all.shape != expected_shape:
        raise ValueError(
            f"Unexpected amplitude shape for {band}"
        )

    phase_all = phase_all[
        analysis_start:analysis_end,
        :
    ]

    amplitude_all = amplitude_all[
        analysis_start:analysis_end,
        :
    ]

    band_matrices = {
        metric: np.full(
            (n_windows, n_channels, n_channels),
            np.nan,
            dtype=np.float64
        )
        for metric in METRICS
    }

    band_valid_matrices = np.full(
        (n_windows, n_channels, n_channels),
        np.nan,
        dtype=np.float64
    )

    # --------------------------------------------------------
    # Process consecutive windows
    # --------------------------------------------------------

    for window_index, start in enumerate(window_starts):

        end = start + window_samples

        phase_window = phase_all[
            start:end,
            :
        ]

        amplitude_window = amplitude_all[
            start:end,
            :
        ]

        window_start_time = (
            analysis_time[start]
        )

        window_end_time = (
            analysis_time[end - 1]
        )

        window_center_time = (
            window_start_time + window_end_time
        ) / 2

        window_pair_results = []

        for i in range(n_channels):

            for j in range(i + 1, n_channels):

                (
                    plv,
                    pli,
                    wpli,
                    n_valid,
                    valid_fraction
                ) = calculate_metrics(
                    phase_window[:, i],
                    phase_window[:, j],
                    amplitude_window[:, i],
                    amplitude_window[:, j],
                    AMPLITUDE_PERCENTILE
                )

                values = {
                    "PLV": plv,
                    "PLI": pli,
                    "wPLI": wpli,
                }

                for metric, value in values.items():

                    band_matrices[metric][
                        window_index, i, j
                    ] = value

                    band_matrices[metric][
                        window_index, j, i
                    ] = value

                band_valid_matrices[
                    window_index, i, j
                ] = valid_fraction

                band_valid_matrices[
                    window_index, j, i
                ] = valid_fraction

                result = {

                    "band": band,

                    "window_index": window_index,

                    "window_start_seconds": window_start_time,

                    "window_end_seconds": window_end_time,

                    "window_center_seconds": window_center_time,

                    "channel_i_index": i,

                    "channel_j_index": j,

                    "channel_i_id": channel_ids[i],

                    "channel_j_id": channel_ids[j],

                    "channel_i_location": channel_locations[i],

                    "channel_j_location": channel_locations[j],

                    "PLV": plv,

                    "PLI": pli,

                    "wPLI": wpli,

                    "n_valid_samples": n_valid,

                    "valid_fraction": valid_fraction,

                }

                pairwise_rows.append(result)

                window_pair_results.append(result)

        # ----------------------------------------------------
        # Window-level summary
        # ----------------------------------------------------

        window_df = pd.DataFrame(
            window_pair_results
        )

        summary = {

            "band": band,

            "window_index": window_index,

            "window_start_seconds": window_start_time,

            "window_end_seconds": window_end_time,

            "window_center_seconds": window_center_time,

            "number_of_pairs": len(window_df),

            "mean_valid_fraction": (
                window_df["valid_fraction"].mean()
            ),

        }

        for metric in METRICS:

            summary[f"mean_{metric}"] = (
                window_df[metric].mean()
            )

            summary[f"median_{metric}"] = (
                window_df[metric].median()
            )

        window_summary_rows.append(summary)

        if (
            window_index == 0
            or window_index == n_windows - 1
            or (window_index + 1) % 5 == 0
        ):

            print(
                f"  Window {window_index + 1}/{n_windows} "
                f"| center: {window_center_time:.2f} s "
                f"| mean PLV: {summary['mean_PLV']:.4f} "
                f"| mean PLI: {summary['mean_PLI']:.4f} "
                f"| mean wPLI: {summary['mean_wPLI']:.4f}"
            )

    matrix_results["PLV"][band] = (
        band_matrices["PLV"]
    )

    matrix_results["PLI"][band] = (
        band_matrices["PLI"]
    )

    matrix_results["wPLI"][band] = (
        band_matrices["wPLI"]
    )

    valid_fraction_results[band] = (
        band_valid_matrices
    )


# ============================================================
# 8. SAVE PAIRWISE RESULTS
# ============================================================

pairwise_df = pd.DataFrame(
    pairwise_rows
)

pairwise_path = (
    RESULTS_DIR
    / "dynamic_connectivity_pairwise.csv"
)

pairwise_df.to_csv(
    pairwise_path,
    index=False
)

print(
    f"\nPairwise results saved: {pairwise_path}"
)


# ============================================================
# 9. SAVE WINDOW SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    window_summary_rows
)

summary_path = (
    RESULTS_DIR
    / "dynamic_connectivity_window_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print(
    f"Window summary saved: {summary_path}"
)


# ============================================================
# 10. SAVE CONNECTIVITY MATRICES
# ============================================================

matrix_path = (
    RESULTS_DIR
    / "dynamic_connectivity_matrices.npz"
)

save_dict = {

    "channel_ids": channel_ids,

    "channel_locations": channel_locations,

    "bands": np.array(BANDS),

    "window_centers": np.array([
        (
            analysis_time[start]
            + analysis_time[start + window_samples - 1]
        ) / 2
        for start in window_starts
    ]),

    "window_starts": np.array([
        analysis_time[start]
        for start in window_starts
    ]),

    "window_ends": np.array([
        analysis_time[start + window_samples - 1]
        for start in window_starts
    ]),

    "fs": fs,

    "window_seconds": WINDOW_SECONDS,

    "step_seconds": STEP_SECONDS,

    "edge_trim_seconds": EDGE_TRIM_SECONDS,

    "amplitude_percentile": AMPLITUDE_PERCENTILE,

    "valid_fraction_matrices": np.array([
        valid_fraction_results[band]
        for band in BANDS
    ]),

}

for metric in METRICS:

    save_dict[metric] = np.array([
        matrix_results[metric][band]
        for band in BANDS
    ])

np.savez_compressed(
    matrix_path,
    **save_dict
)

print(
    f"Connectivity matrices saved: {matrix_path}"
)


# ============================================================
# 11. DYNAMIC METRIC PLOTS
# ============================================================

print("\nGenerating dynamic connectivity plots...")

for metric in METRICS:

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 10),
        constrained_layout=True
    )

    axes = axes.flatten()

    for index, band in enumerate(BANDS):

        ax = axes[index]

        subset = summary_df[
            summary_df["band"] == band
        ].sort_values(
            "window_center_seconds"
        )

        ax.plot(
            subset["window_center_seconds"],
            subset[f"mean_{metric}"],
            marker="o",
            linewidth=1.5
        )

        ax.set_title(
            band.replace("_", " ").capitalize()
        )

        ax.set_xlabel(
            "Time (seconds)"
        )

        ax.set_ylabel(
            f"Mean {metric}"
        )

        ax.set_ylim(0, 1)

        ax.grid(
            alpha=0.3
        )

    fig.suptitle(
        f"Dynamic Functional Connectivity - {metric}",
        fontsize=16
    )

    figure_path = (
        FIGURES_DIR
        / f"dynamic_connectivity_{metric.lower()}.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"Saved: {figure_path}"
    )


# ============================================================
# 12. DYNAMIC HEATMAPS
# ============================================================

print("\nGenerating dynamic connectivity heatmaps...")

for metric in METRICS:

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 10),
        constrained_layout=True
    )

    axes = axes.flatten()

    for index, band in enumerate(BANDS):

        ax = axes[index]

        subset = summary_df[
            summary_df["band"] == band
        ].sort_values(
            "window_center_seconds"
        )

        values = subset[
            f"mean_{metric}"
        ].to_numpy()

        image = ax.imshow(
            values[np.newaxis, :],
            aspect="auto",
            interpolation="nearest",
            extent=[
                subset["window_center_seconds"].iloc[0],
                subset["window_center_seconds"].iloc[-1],
                0,
                1
            ],
            vmin=0,
            vmax=1,
            cmap="viridis"
        )

        ax.set_title(
            band.replace("_", " ").capitalize()
        )

        ax.set_xlabel(
            "Time (seconds)"
        )

        ax.set_yticks([])

        fig.colorbar(
            image,
            ax=ax,
            shrink=0.8
        )

    fig.suptitle(
        f"Temporal Evolution of Mean {metric}",
        fontsize=16
    )

    figure_path = (
        FIGURES_DIR
        / f"dynamic_connectivity_{metric.lower()}_heatmap.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"Saved: {figure_path}"
    )


# ============================================================
# 13. FINAL VALIDATION
# ============================================================

expected_rows = (
    len(BANDS)
    * n_windows
    * total_pairs
)

actual_rows = len(pairwise_df)

print("\nFINAL VALIDATION")

print(f"Expected windows: {n_windows}")
print(f"Expected pairs per window: {total_pairs}")
print(f"Expected pairwise rows: {expected_rows}")
print(f"Actual pairwise rows: {actual_rows}")

if actual_rows != expected_rows:

    raise RuntimeError(
        "Unexpected number of pairwise observations."
    )

if not pairwise_df["band"].isin(BANDS).all():

    raise RuntimeError(
        "Unexpected frequency band in results."
    )

print("\n" + "=" * 65)
print("DYNAMIC FUNCTIONAL CONNECTIVITY COMPLETED")
print("=" * 65)

print(f"Frequency bands: {len(BANDS)}")
print(f"Channels: {n_channels}")
print(f"Unique pairs: {total_pairs}")
print(f"Windows: {n_windows}")
print(f"Window length: {WINDOW_SECONDS} s")
print(f"Step: {STEP_SECONDS} s")
print(f"Total pairwise observations: {actual_rows}")

print("\nGenerated files:")

print("- results/dynamic_connectivity_pairwise.csv")
print("- results/dynamic_connectivity_window_summary.csv")
print("- results/dynamic_connectivity_matrices.npz")

print("- results/figures/dynamic_connectivity_plv.png")
print("- results/figures/dynamic_connectivity_pli.png")
print("- results/figures/dynamic_connectivity_wpli.png")

print("- results/figures/dynamic_connectivity_plv_heatmap.png")
print("- results/figures/dynamic_connectivity_pli_heatmap.png")
print("- results/figures/dynamic_connectivity_wpli_heatmap.png")

print("=" * 65)
