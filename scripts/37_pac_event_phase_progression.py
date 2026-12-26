#!/usr/bin/env python3
"""
PAC EVENT PHASE PROGRESSION ANALYSIS

Analysis of phase progression across high-frequency amplitude events.

For each detected event, phase is evaluated at:
    1. Onset - event beginning
    2. Peak - maximum amplitude
    3. Offset - event ending

Circular phase differences:
    1. Onset -> Peak
    2. Peak -> Offset
    3. Onset -> Offset

Input:
    results/pac_event_detection.csv

Outputs:
    results/pac_event_phase_progression.csv
    results/pac_event_phase_progression_summary.csv
    results/pac_event_phase_difference_summary.csv
    results/pac_event_phase_progression_results.npz

Figures:
    results/figures/pac_event_phase_progression_polar.png
    results/figures/pac_event_phase_differences_polar.png
    results/figures/pac_event_phase_progression_mrl.png

This is an exploratory analysis of one LFP recording excerpt.
"""

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import circmean, circstd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    "/mnt/e/Neuroinformatics/P1_Neural_Signal_Processing"
)

INPUT_PATH = (
    BASE_DIR
    / "results/pac_event_detection.csv"
)

RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# PARAMETERS
# ============================================================

FDR_ALPHA = 0.05

N_PHASE_BINS = 18

PHASE_COLUMNS = {
    "onset": "phase_at_onset",
    "peak": "phase_at_peak",
    "offset": "phase_at_offset",
}

PHASE_DIFFERENCES = {
    "onset_to_peak": (
        "phase_at_onset",
        "phase_at_peak",
    ),
    "peak_to_offset": (
        "phase_at_peak",
        "phase_at_offset",
    ),
    "onset_to_offset": (
        "phase_at_onset",
        "phase_at_offset",
    ),
}

GROUP_COLUMNS = [
    "channel_id",
    "location",
    "phase_frequency",
    "amplitude_frequency",
    "threshold_percentile",
]


# ============================================================
# GENERAL UTILITIES
# ============================================================

def print_section(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def wrap_phase(phase):

    return (phase + np.pi) % (2 * np.pi) - np.pi


def circular_resultant_length(phases):

    phases = np.asarray(phases, dtype=float)
    phases = phases[np.isfinite(phases)]

    if len(phases) == 0:
        return np.nan

    return float(
        np.abs(np.mean(np.exp(1j * phases)))
    )


def circular_mean_angle(phases):

    phases = np.asarray(phases, dtype=float)
    phases = phases[np.isfinite(phases)]

    if len(phases) == 0:
        return np.nan

    return float(
        circmean(
            phases,
            high=np.pi,
            low=-np.pi
        )
    )


def circular_standard_deviation(phases):

    phases = np.asarray(phases, dtype=float)
    phases = phases[np.isfinite(phases)]

    if len(phases) == 0:
        return np.nan

    return float(
        circstd(
            phases,
            high=np.pi,
            low=-np.pi
        )
    )


# ============================================================
# RAYLEIGH TEST
# ============================================================

def rayleigh_test(phases):

    phases = np.asarray(phases, dtype=float)
    phases = phases[np.isfinite(phases)]

    n = len(phases)

    if n < 2:
        return np.nan, np.nan

    R = circular_resultant_length(phases)

    z = n * R**2

    p = np.exp(
        np.sqrt(
            1 + 4 * n + 4 * (n**2 - (n * R)**2)
        )
        - (1 + 2 * n)
    )

    if n < 50:

        p *= (
            1
            + (2 * z - z**2) / (4 * n)
            - (
                24 * z
                - 132 * z**2
                + 76 * z**3
                - 9 * z**4
            ) / (288 * n**2)
        )

    return (
        float(z),
        float(np.clip(p, 0, 1))
    )


# ============================================================
# BENJAMINI-HOCHBERG FDR
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    q_values = np.full(
        p_values.shape,
        np.nan,
        dtype=float
    )

    valid = np.isfinite(p_values)

    p = p_values[valid]

    if len(p) == 0:
        return q_values

    n = len(p)

    order = np.argsort(p)

    sorted_p = p[order]

    adjusted = (
        sorted_p
        * n
        / np.arange(1, n + 1)
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(
        adjusted,
        0,
        1
    )

    sorted_q = np.empty(n)

    sorted_q[order] = adjusted

    q_values[valid] = sorted_q

    return q_values


# ============================================================
# INPUT VALIDATION
# ============================================================

def load_event_data():

    print("Loading event detection results...")

    if not INPUT_PATH.is_file():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    required_columns = (
        GROUP_COLUMNS
        + [
            "event_index",
            "event_start_seconds",
            "event_peak_seconds",
            "event_end_seconds",
            "duration_seconds",
            "phase_at_onset",
            "phase_at_peak",
            "phase_at_offset",
            "peak_amplitude",
        ]
    )

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError(
            "The event detection file is empty."
        )

    for column in [
        "phase_at_onset",
        "phase_at_peak",
        "phase_at_offset",
    ]:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    phase_values = df[
        [
            "phase_at_onset",
            "phase_at_peak",
            "phase_at_offset",
        ]
    ].to_numpy()

    if not np.all(np.isfinite(phase_values)):
        raise ValueError(
            "Phase columns contain missing or non-finite values."
        )

    if not np.all(
        (phase_values >= -np.pi - 1e-8)
        &
        (phase_values <= np.pi + 1e-8)
    ):
        raise ValueError(
            "Phase values must be expressed in radians "
            "within [-pi, pi]."
        )

    print("Loaded events:", len(df))

    print(
        "Channels:",
        sorted(df["channel_id"].unique().tolist())
    )

    print(
        "Thresholds:",
        sorted(
            df["threshold_percentile"].unique().tolist()
        )
    )

    return df


# ============================================================
# PHASE PROGRESSION
# ============================================================

def calculate_phase_progression(df):

    print_section(
        "CALCULATING EVENT PHASE PROGRESSION"
    )

    output = df.copy()

    # --------------------------------------------------------
    # Circular phase differences
    # --------------------------------------------------------

    output["phase_difference_onset_to_peak"] = wrap_phase(
        output["phase_at_peak"]
        - output["phase_at_onset"]
    )

    output["phase_difference_peak_to_offset"] = wrap_phase(
        output["phase_at_offset"]
        - output["phase_at_peak"]
    )

    output["phase_difference_onset_to_offset"] = wrap_phase(
        output["phase_at_offset"]
        - output["phase_at_onset"]
    )

    # --------------------------------------------------------
    # Convert radians to degrees
    # --------------------------------------------------------

    for column in [
        "phase_at_onset",
        "phase_at_peak",
        "phase_at_offset",
        "phase_difference_onset_to_peak",
        "phase_difference_peak_to_offset",
        "phase_difference_onset_to_offset",
    ]:

        output[f"{column}_degrees"] = np.degrees(
            output[column]
        )

    # --------------------------------------------------------
    # Circular consistency check
    # --------------------------------------------------------

    reconstructed = wrap_phase(
        output["phase_difference_onset_to_peak"]
        + output["phase_difference_peak_to_offset"]
    )

    direct = output[
        "phase_difference_onset_to_offset"
    ].to_numpy()

    circular_error = np.abs(
        wrap_phase(reconstructed - direct)
    )

    output["phase_difference_consistency_error"] = (
        circular_error
    )

    maximum_error = np.max(circular_error)

    print(
        "Maximum circular consistency error:",
        maximum_error
    )

    if maximum_error > 1e-8:
        raise RuntimeError(
            "Circular phase difference consistency check failed."
        )

    return output


# ============================================================
# PHASE POSITION SUMMARY
# ============================================================

def summarize_phase_positions(df):

    print_section(
        "SUMMARIZING PHASE POSITIONS"
    )

    records = []

    for group_values, subset in df.groupby(
        GROUP_COLUMNS,
        sort=True
    ):

        group_info = dict(
            zip(GROUP_COLUMNS, group_values)
        )

        for position, column in PHASE_COLUMNS.items():

            phases = subset[column].to_numpy(
                dtype=float
            )

            R = circular_resultant_length(phases)

            mean_phase = circular_mean_angle(phases)

            circular_sd = circular_standard_deviation(
                phases
            )

            rayleigh_z, rayleigh_p = rayleigh_test(
                phases
            )

            records.append(
                {
                    **group_info,
                    "phase_position": position,
                    "n_events": len(phases),
                    "mean_resultant_length": R,
                    "preferred_phase_radians": mean_phase,
                    "preferred_phase_degrees": (
                        np.degrees(mean_phase)
                    ),
                    "circular_sd_radians": circular_sd,
                    "circular_sd_degrees": (
                        np.degrees(circular_sd)
                    ),
                    "rayleigh_z": rayleigh_z,
                    "rayleigh_p": rayleigh_p,
                }
            )

    summary = pd.DataFrame(records)

    if not summary.empty:

        summary["rayleigh_q"] = (
            benjamini_hochberg(
                summary["rayleigh_p"].to_numpy()
            )
        )

        summary["rayleigh_significant_FDR"] = (
            summary["rayleigh_q"] < FDR_ALPHA
        )

    return summary


# ============================================================
# PHASE DIFFERENCE SUMMARY
# ============================================================

def summarize_phase_differences(df):

    print_section(
        "SUMMARIZING CIRCULAR PHASE DIFFERENCES"
    )

    records = []

    for group_values, subset in df.groupby(
        GROUP_COLUMNS,
        sort=True
    ):

        group_info = dict(
            zip(GROUP_COLUMNS, group_values)
        )

        for difference_name, (start_col, end_col) in (
            PHASE_DIFFERENCES.items()
        ):

            difference = wrap_phase(
                subset[end_col].to_numpy(dtype=float)
                - subset[start_col].to_numpy(dtype=float)
            )

            R = circular_resultant_length(difference)

            mean_difference = circular_mean_angle(
                difference
            )

            circular_sd = circular_standard_deviation(
                difference
            )

            rayleigh_z, rayleigh_p = rayleigh_test(
                difference
            )

            records.append(
                {
                    **group_info,
                    "phase_difference": difference_name,
                    "n_events": len(difference),
                    "mean_resultant_length": R,
                    "mean_phase_difference_radians": (
                        mean_difference
                    ),
                    "mean_phase_difference_degrees": (
                        np.degrees(mean_difference)
                    ),
                    "circular_sd_radians": circular_sd,
                    "circular_sd_degrees": (
                        np.degrees(circular_sd)
                    ),
                    "rayleigh_z": rayleigh_z,
                    "rayleigh_p": rayleigh_p,
                }
            )

    summary = pd.DataFrame(records)

    if not summary.empty:

        summary["rayleigh_q"] = (
            benjamini_hochberg(
                summary["rayleigh_p"].to_numpy()
            )
        )

        summary["rayleigh_significant_FDR"] = (
            summary["rayleigh_q"] < FDR_ALPHA
        )

    return summary


# ============================================================
# FIGURE 1: PHASE POSITION POLAR DISTRIBUTIONS
# ============================================================

def plot_phase_progression_polar(df, output_path):

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 15),
        subplot_kw={"projection": "polar"}
    )

    configurations = list(
        df[
            GROUP_COLUMNS
        ]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )

    for ax, group_values in zip(
        axes.flatten(),
        configurations
    ):

        mask = np.ones(
            len(df),
            dtype=bool
        )

        for column, value in zip(
            GROUP_COLUMNS,
            group_values
        ):

            mask &= (
                df[column].to_numpy() == value
            )

        subset = df.loc[mask]

        for position, column in PHASE_COLUMNS.items():

            phases = subset[column].to_numpy(
                dtype=float
            )

            counts, edges = np.histogram(
                phases,
                bins=N_PHASE_BINS,
                range=(-np.pi, np.pi)
            )

            centers = (
                edges[:-1] + edges[1:]
            ) / 2

            width = (
                2 * np.pi / N_PHASE_BINS
            )

            ax.plot(
                centers,
                counts,
                marker="o",
                linewidth=1.5,
                label=position
            )

        channel_id = group_values[0]
        percentile = group_values[-1]

        ax.set_title(
            f"Channel {channel_id} | "
            f"{percentile}% threshold"
        )

        ax.legend(
            loc="upper right",
            bbox_to_anchor=(1.25, 1.15)
        )

    fig.suptitle(
        "Event phase distributions: onset, peak and offset",
        fontsize=14
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# FIGURE 2: PHASE DIFFERENCE POLAR DISTRIBUTIONS
# ============================================================

def plot_phase_differences_polar(df, output_path):

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 15),
        subplot_kw={"projection": "polar"}
    )

    configurations = list(
        df[
            GROUP_COLUMNS
        ]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )

    difference_columns = {
        "onset_to_peak": (
            "phase_difference_onset_to_peak"
        ),
        "peak_to_offset": (
            "phase_difference_peak_to_offset"
        ),
        "onset_to_offset": (
            "phase_difference_onset_to_offset"
        ),
    }

    for ax, group_values in zip(
        axes.flatten(),
        configurations
    ):

        mask = np.ones(
            len(df),
            dtype=bool
        )

        for column, value in zip(
            GROUP_COLUMNS,
            group_values
        ):

            mask &= (
                df[column].to_numpy() == value
            )

        subset = df.loc[mask]

        for difference_name, column in (
            difference_columns.items()
        ):

            differences = subset[column].to_numpy(
                dtype=float
            )

            counts, edges = np.histogram(
                differences,
                bins=N_PHASE_BINS,
                range=(-np.pi, np.pi)
            )

            centers = (
                edges[:-1] + edges[1:]
            ) / 2

            ax.plot(
                centers,
                counts,
                marker="o",
                linewidth=1.5,
                label=difference_name
            )

        channel_id = group_values[0]
        percentile = group_values[-1]

        ax.set_title(
            f"Channel {channel_id} | "
            f"{percentile}% threshold"
        )

        ax.legend(
            loc="upper right",
            bbox_to_anchor=(1.35, 1.15)
        )

    fig.suptitle(
        "Circular phase difference distributions",
        fontsize=14
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# FIGURE 3: MRL COMPARISON
# ============================================================

def plot_mrl_comparison(
    phase_summary,
    difference_summary,
    output_path
):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 7)
    )

    phase_labels = (
        phase_summary["channel_id"].astype(str)
        + " | "
        + phase_summary["threshold_percentile"].astype(str)
        + "% | "
        + phase_summary["phase_position"]
    )

    axes[0].bar(
        np.arange(len(phase_summary)),
        phase_summary["mean_resultant_length"]
    )

    axes[0].set_xticks(
        np.arange(len(phase_summary))
    )

    axes[0].set_xticklabels(
        phase_labels,
        rotation=75,
        ha="right"
    )

    axes[0].set_ylabel("Mean resultant length")
    axes[0].set_title("Phase position concentration")
    axes[0].grid(axis="y", alpha=0.25)

    difference_labels = (
        difference_summary["channel_id"].astype(str)
        + " | "
        + difference_summary["threshold_percentile"].astype(str)
        + "% | "
        + difference_summary["phase_difference"]
    )

    axes[1].bar(
        np.arange(len(difference_summary)),
        difference_summary["mean_resultant_length"]
    )

    axes[1].set_xticks(
        np.arange(len(difference_summary))
    )

    axes[1].set_xticklabels(
        difference_labels,
        rotation=75,
        ha="right"
    )

    axes[1].set_ylabel("Mean resultant length")
    axes[1].set_title("Phase difference concentration")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    print_section(
        "PAC EVENT PHASE PROGRESSION ANALYSIS"
    )

    print("FDR alpha:", FDR_ALPHA)
    print("Number of phase bins:", N_PHASE_BINS)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    df = load_event_data()

    # --------------------------------------------------------
    # CALCULATE PHASE PROGRESSION
    # --------------------------------------------------------

    progression_df = calculate_phase_progression(df)

    # --------------------------------------------------------
    # PHASE POSITION SUMMARY
    # --------------------------------------------------------

    phase_summary = summarize_phase_positions(
        progression_df
    )

    # --------------------------------------------------------
    # PHASE DIFFERENCE SUMMARY
    # --------------------------------------------------------

    difference_summary = summarize_phase_differences(
        progression_df
    )

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    progression_path = (
        RESULTS_DIR
        / "pac_event_phase_progression.csv"
    )

    phase_summary_path = (
        RESULTS_DIR
        / "pac_event_phase_progression_summary.csv"
    )

    difference_summary_path = (
        RESULTS_DIR
        / "pac_event_phase_difference_summary.csv"
    )

    progression_df.to_csv(
        progression_path,
        index=False
    )

    phase_summary.to_csv(
        phase_summary_path,
        index=False
    )

    difference_summary.to_csv(
        difference_summary_path,
        index=False
    )

    # --------------------------------------------------------
    # SAVE NPZ
    # --------------------------------------------------------

    np.savez_compressed(
        RESULTS_DIR
        / "pac_event_phase_progression_results.npz",

        event_channel_id=(
            progression_df["channel_id"].to_numpy()
        ),

        event_threshold=(
            progression_df[
                "threshold_percentile"
            ].to_numpy()
        ),

        phase_at_onset=(
            progression_df[
                "phase_at_onset"
            ].to_numpy()
        ),

        phase_at_peak=(
            progression_df[
                "phase_at_peak"
            ].to_numpy()
        ),

        phase_at_offset=(
            progression_df[
                "phase_at_offset"
            ].to_numpy()
        ),

        phase_difference_onset_to_peak=(
            progression_df[
                "phase_difference_onset_to_peak"
            ].to_numpy()
        ),

        phase_difference_peak_to_offset=(
            progression_df[
                "phase_difference_peak_to_offset"
            ].to_numpy()
        ),

        phase_difference_onset_to_offset=(
            progression_df[
                "phase_difference_onset_to_offset"
            ].to_numpy()
        ),
    )

    # --------------------------------------------------------
    # FIGURES
    # --------------------------------------------------------

    plot_phase_progression_polar(
        progression_df,
        FIGURES_DIR
        / "pac_event_phase_progression_polar.png"
    )

    plot_phase_differences_polar(
        progression_df,
        FIGURES_DIR
        / "pac_event_phase_differences_polar.png"
    )

    plot_mrl_comparison(
        phase_summary,
        difference_summary,
        FIGURES_DIR
        / "pac_event_phase_progression_mrl.png"
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print_section(
        "PHASE POSITION SUMMARY"
    )

    phase_columns = [
        "channel_id",
        "threshold_percentile",
        "phase_position",
        "n_events",
        "mean_resultant_length",
        "preferred_phase_degrees",
        "rayleigh_p",
        "rayleigh_q",
        "rayleigh_significant_FDR",
    ]

    print(
        phase_summary[phase_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print_section(
        "PHASE DIFFERENCE SUMMARY"
    )

    difference_columns = [
        "channel_id",
        "threshold_percentile",
        "phase_difference",
        "n_events",
        "mean_resultant_length",
        "mean_phase_difference_degrees",
        "rayleigh_p",
        "rayleigh_q",
        "rayleigh_significant_FDR",
    ]

    print(
        difference_summary[
            difference_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print_section(
        "OUTPUT FILES"
    )

    print(progression_path)
    print(phase_summary_path)
    print(difference_summary_path)

    print(
        RESULTS_DIR
        / "pac_event_phase_progression_results.npz"
    )

    print("\nFIGURES:")

    print(
        FIGURES_DIR
        / "pac_event_phase_progression_polar.png"
    )

    print(
        FIGURES_DIR
        / "pac_event_phase_differences_polar.png"
    )

    print(
        FIGURES_DIR
        / "pac_event_phase_progression_mrl.png"
    )

    print("\nTotal events:", len(progression_df))

    print(
        "Phase position tests:",
        len(phase_summary)
    )

    print(
        "Phase difference tests:",
        len(difference_summary)
    )

    print(
        "Elapsed time:",
        round(time.time() - start_time, 2),
        "seconds"
    )


if __name__ == "__main__":

    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning
    )

    main()
