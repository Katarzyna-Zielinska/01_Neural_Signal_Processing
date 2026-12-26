
#!/usr/bin/env python3
"""
34_pac_robustness_waveform_validation.py

PAC robustness and waveform-shape validation.

Objectives:
    1. Reproduce PAC MI at full sampling resolution.
    2. Reproduce PAC MI after downsampling by factor 5.
    3. Evaluate amplitude-threshold sensitivity.
    4. Compare results with existing surrogate analyses.
    5. Integrate waveform and harmonic results from script 33.
    6. Generate summary tables and diagnostic figures.

No new surrogate simulations are performed.

Input:
    data/raw/DANDI_000253/dandi000253_excerpt.nwb

Optional previous results:
    results/pac_surrogate_pairwise.csv
    results/pac_sensitivity_results.csv
    results/pac_waveform_harmonic_summary.csv
    results/pac_waveform_harmonics.csv

Outputs:
    results/pac_robustness_summary.csv
    results/pac_robustness_sampling_comparison.csv
    results/pac_robustness_threshold_sensitivity.csv
    results/pac_robustness_surrogate_validation.csv
    results/pac_robustness_waveform_validation.csv
    results/pac_robustness_results.npz

Figures:
    results/figures/pac_robustness_sampling_comparison.png
    results/figures/pac_robustness_threshold_sensitivity.png
    results/figures/pac_robustness_harmonic_comparison.png
    results/figures/pac_robustness_summary.png
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert
from pynwb import NWBHDF5IO


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

NWB_PATH = (
    PROJECT_DIR
    / "data/raw/DANDI_000253/dandi000253_excerpt.nwb"
)

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FS = 1249.9986642329602

DOWNSAMPLE_FACTOR = 5

EFFECTIVE_FS = FS / DOWNSAMPLE_FACTOR

FILTER_ORDER = 4

PHASE_BANDWIDTH = 2.0
AMPLITUDE_BANDWIDTH = 10.0

N_PHASE_BINS = 18

EDGE_TRIM_SECONDS = 4.0

AMPLITUDE_PERCENTILES = [
    0,
    10,
    20,
    30,
]

FDR_ALPHA = 0.05

CANDIDATES = [
    {
        "channel_id": 1242,
        "location": "VISpm6a",
        "phase_frequency": 6.0,
        "amplitude_frequency": 130.0,
        "status": "reproducible",
    },
    {
        "channel_id": 1250,
        "location": "VISpm5",
        "phase_frequency": 6.0,
        "amplitude_frequency": 60.0,
        "status": "reproducible",
    },
    {
        "channel_id": 1290,
        "location": "VISpm2/3",
        "phase_frequency": 8.0,
        "amplitude_frequency": 80.0,
        "status": "reproducible",
    },
    {
        "channel_id": 1242,
        "location": "VISpm6a",
        "phase_frequency": 8.0,
        "amplitude_frequency": 130.0,
        "status": "exploratory",
    },
    {
        "channel_id": 1250,
        "location": "VISpm5",
        "phase_frequency": 8.0,
        "amplitude_frequency": 50.0,
        "status": "exploratory",
    },
]


# ============================================================
# 2. INPUT FILES
# ============================================================

SURROGATE_31_PATH = (
    RESULTS_DIR / "pac_surrogate_pairwise.csv"
)

SURROGATE_32_PATH = (
    RESULTS_DIR / "pac_sensitivity_results.csv"
)

WAVEFORM_SUMMARY_PATH = (
    RESULTS_DIR / "pac_waveform_harmonic_summary.csv"
)

WAVEFORM_HARMONICS_PATH = (
    RESULTS_DIR / "pac_waveform_harmonics.csv"
)


# ============================================================
# 3. LOAD NWB DATA
# ============================================================

def load_lfp_data():

    print("\nLoading NWB file...")

    if not NWB_PATH.exists():

        raise FileNotFoundError(
            f"NWB file not found: {NWB_PATH}"
        )

    with NWBHDF5IO(
        str(NWB_PATH),
        "r",
    ) as io:

        nwb = io.read()

        series = nwb.acquisition[
            "probe_1_lfp"
        ].electrical_series[
            "probe_1_lfp_window"
        ]

        raw = np.asarray(
            series.data[:],
            dtype=np.float64,
        )

        conversion = float(
            getattr(series, "conversion", 1.0)
        )

        offset = float(
            getattr(series, "offset", 0.0)
        )

        data = (
            raw * conversion + offset
        ) * 1e6

        electrode_table = series.electrodes.table

        region_indices = np.asarray(
            series.electrodes.data[:],
            dtype=int,
        )

        electrode_ids = np.asarray(
            electrode_table.id[:],
            dtype=int,
        )

        channel_ids = electrode_ids[
            region_indices
        ]

        electrode_df = electrode_table.to_dataframe()

        locations = []

        for row_index in region_indices:

            row = electrode_df.iloc[
                int(row_index)
            ]

            if "location" in electrode_df.columns:
                locations.append(
                    str(row["location"])
                )
            else:
                locations.append("unknown")

    if data.ndim != 2:

        raise ValueError(
            "Expected LFP data with shape (samples, channels)."
        )

    if data.shape[1] != len(channel_ids):

        raise ValueError(
            "Mismatch between LFP channels and electrode IDs."
        )

    if not np.all(np.isfinite(data)):

        raise ValueError(
            "Input contains NaN or infinite values."
        )

    print("Data shape:", data.shape)
    print("Channel IDs:", channel_ids.tolist())
    print("Locations:", locations)
    print("Sampling frequency:", FS, "Hz")
    print("Effective sampling frequency:", EFFECTIVE_FS, "Hz")
    print("Duration:", data.shape[0] / FS, "seconds")

    return data, channel_ids, locations


# ============================================================
# 4. FILTERING
# ============================================================

def bandpass_filter(
    data,
    low,
    high,
    fs,
    order=4,
):

    nyquist = fs / 2.0

    if low <= 0 or high >= nyquist or low >= high:

        raise ValueError(
            f"Invalid frequency band: {low}-{high} Hz"
        )

    sos = butter(
        order,
        [low, high],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    return sosfiltfilt(
        sos,
        data,
    )


# ============================================================
# 5. PHASE BINNING
# ============================================================

def phase_to_bins(phase):

    bins = np.floor(
        (phase + np.pi)
        / (2.0 * np.pi)
        * N_PHASE_BINS
    ).astype(np.int32)

    return np.clip(
        bins,
        0,
        N_PHASE_BINS - 1,
    )


# ============================================================
# 6. TORT MODULATION INDEX
# ============================================================

def calculate_tort_mi(
    phase_bins,
    amplitude,
):

    phase_bins = np.asarray(
        phase_bins,
        dtype=np.int32,
    )

    amplitude = np.asarray(
        amplitude,
        dtype=np.float64,
    )

    if len(phase_bins) != len(amplitude):

        raise ValueError(
            "Phase and amplitude arrays have different lengths."
        )

    valid = (
        np.isfinite(phase_bins)
        & np.isfinite(amplitude)
    )

    bins = phase_bins[valid]
    amp = amplitude[valid]

    if len(bins) < 100:
        return np.nan

    amplitude_sum = np.bincount(
        bins,
        weights=amp,
        minlength=N_PHASE_BINS,
    )

    sample_count = np.bincount(
        bins,
        minlength=N_PHASE_BINS,
    )

    mean_amplitude = np.divide(
        amplitude_sum,
        sample_count,
        out=np.zeros(
            N_PHASE_BINS,
            dtype=float,
        ),
        where=sample_count > 0,
    )

    nonempty = sample_count > 0

    if not nonempty.any():
        return np.nan

    # Same empty-bin handling as scripts 30, 31 and 32.
    if nonempty.sum() < N_PHASE_BINS:

        mean_amplitude[~nonempty] = np.mean(
            mean_amplitude[nonempty]
        )

    total = np.sum(mean_amplitude)

    if not np.isfinite(total) or total <= 0:
        return np.nan

    probability = (
        mean_amplitude / total
    )

    positive = probability > 0

    kl_divergence = np.sum(
        probability[positive]
        * np.log(
            probability[positive] * N_PHASE_BINS
        )
    )

    return float(
        kl_divergence / np.log(N_PHASE_BINS)
    )


# ============================================================
# 7. AMPLITUDE THRESHOLD ANALYSIS
# ============================================================

def calculate_threshold_mi(
    phase_bins,
    amplitude,
    percentiles,
):

    rows = []

    for percentile in percentiles:

        threshold = np.percentile(
            amplitude,
            percentile,
        )

        mask = amplitude >= threshold

        retained_fraction = (
            np.sum(mask) / len(mask)
        )

        mi = calculate_tort_mi(
            phase_bins[mask],
            amplitude[mask],
        )

        rows.append({
            "percentile": percentile,
            "threshold": threshold,
            "retained_samples": int(np.sum(mask)),
            "total_samples": len(mask),
            "retained_fraction": retained_fraction,
            "MI": mi,
        })

    return rows


# ============================================================
# 8. PREPARE SIGNALS FOR ONE CANDIDATE
# ============================================================

def prepare_candidate_signals(
    signal,
    phase_frequency,
    amplitude_frequency,
):

    edge_samples = int(
        EDGE_TRIM_SECONDS * FS
    )

    phase_low = (
        phase_frequency - PHASE_BANDWIDTH / 2.0
    )

    phase_high = (
        phase_frequency + PHASE_BANDWIDTH / 2.0
    )

    amplitude_low = (
        amplitude_frequency - AMPLITUDE_BANDWIDTH / 2.0
    )

    amplitude_high = (
        amplitude_frequency + AMPLITUDE_BANDWIDTH / 2.0
    )

    # Phase signal.
    phase_filtered = bandpass_filter(
        signal,
        phase_low,
        phase_high,
        FS,
        FILTER_ORDER,
    )

    phase = np.angle(
        hilbert(phase_filtered)
    )

    # Amplitude signal.
    amplitude_filtered = bandpass_filter(
        signal,
        amplitude_low,
        amplitude_high,
        FS,
        FILTER_ORDER,
    )

    amplitude = np.abs(
        hilbert(amplitude_filtered)
    )

    # Edge trimming occurs after filtering and Hilbert transform.
    phase = phase[
        edge_samples:-edge_samples
    ]

    amplitude = amplitude[
        edge_samples:-edge_samples
    ]

    phase_filtered = phase_filtered[
        edge_samples:-edge_samples
    ]

    # Full-rate phase bins.
    full_phase_bins = phase_to_bins(
        phase
    )

    # Downsampling occurs after filtering and Hilbert transform,
    # matching scripts 31 and 32.
    decimated_phase = phase[
        ::DOWNSAMPLE_FACTOR
    ]

    decimated_amplitude = amplitude[
        ::DOWNSAMPLE_FACTOR
    ]

    decimated_phase_bins = phase_to_bins(
        decimated_phase
    )

    if len(full_phase_bins) != len(amplitude):

        raise RuntimeError(
            "Full-rate phase/amplitude length mismatch."
        )

    if len(decimated_phase_bins) != len(decimated_amplitude):

        raise RuntimeError(
            "Decimated phase/amplitude length mismatch."
        )

    return {
        "phase": phase,
        "amplitude": amplitude,
        "phase_filtered": phase_filtered,
        "full_phase_bins": full_phase_bins,
        "decimated_phase_bins": decimated_phase_bins,
        "decimated_amplitude": decimated_amplitude,
    }


# ============================================================
# 9. SAMPLING RESOLUTION COMPARISON
# ============================================================

def analyze_sampling_resolution(
    candidate,
    prepared,
):

    full_mi = calculate_tort_mi(
        prepared["full_phase_bins"],
        prepared["amplitude"],
    )

    decimated_mi = calculate_tort_mi(
        prepared["decimated_phase_bins"],
        prepared["decimated_amplitude"],
    )

    difference = (
        decimated_mi - full_mi
    )

    relative_difference = (
        100.0 * difference / full_mi
        if full_mi != 0
        else np.nan
    )

    return {
        "channel_id": candidate["channel_id"],
        "location": candidate["location"],
        "status": candidate["status"],
        "phase_frequency": candidate["phase_frequency"],
        "amplitude_frequency": candidate["amplitude_frequency"],
        "full_rate_MI": full_mi,
        "decimated_MI": decimated_mi,
        "absolute_difference": difference,
        "relative_difference_percent": relative_difference,
        "full_rate_samples": len(prepared["phase"]),
        "decimated_samples": len(
            prepared["decimated_phase_bins"]
        ),
        "full_rate_fs": FS,
        "decimated_fs": EFFECTIVE_FS,
    }


# ============================================================
# 10. THRESHOLD SENSITIVITY
# ============================================================

def analyze_threshold_sensitivity(
    candidate,
    prepared,
):

    full_results = calculate_threshold_mi(
        prepared["full_phase_bins"],
        prepared["amplitude"],
        AMPLITUDE_PERCENTILES,
    )

    decimated_results = calculate_threshold_mi(
        prepared["decimated_phase_bins"],
        prepared["decimated_amplitude"],
        AMPLITUDE_PERCENTILES,
    )

    rows = []

    for result in full_results:

        rows.append({
            "channel_id": candidate["channel_id"],
            "location": candidate["location"],
            "status": candidate["status"],
            "phase_frequency": candidate["phase_frequency"],
            "amplitude_frequency": candidate["amplitude_frequency"],
            "sampling": "full_rate",
            "sampling_frequency": FS,
            **result,
        })

    for result in decimated_results:

        rows.append({
            "channel_id": candidate["channel_id"],
            "location": candidate["location"],
            "status": candidate["status"],
            "phase_frequency": candidate["phase_frequency"],
            "amplitude_frequency": candidate["amplitude_frequency"],
            "sampling": "decimated",
            "sampling_frequency": EFFECTIVE_FS,
            **result,
        })

    return rows


# ============================================================
# 11. LOAD EXISTING SURROGATE RESULTS
# ============================================================

def load_surrogate_validation():

    rows = []

    # --------------------------------------------------------
    # Script 31
    # --------------------------------------------------------

    if SURROGATE_31_PATH.exists():

        print(
            "\nLoading script 31 surrogate results..."
        )

        df31 = pd.read_csv(
            SURROGATE_31_PATH
        )

        for candidate in CANDIDATES:

            selected = df31[
                (df31["channel_id"] == candidate["channel_id"])
                & (
                    df31["phase_frequency"]
                    == candidate["phase_frequency"]
                )
                & (
                    df31["amplitude_frequency"]
                    == candidate["amplitude_frequency"]
                )
            ]

            for _, row in selected.iterrows():

                rows.append({
                    "source_script": 31,
                    "channel_id": candidate["channel_id"],
                    "location": candidate["location"],
                    "status": candidate["status"],
                    "phase_frequency": candidate["phase_frequency"],
                    "amplitude_frequency": candidate["amplitude_frequency"],
                    "minimum_shift_seconds": 1.0,
                    "n_surrogates": 500,
                    "observed_MI": row["observed_MI"],
                    "surrogate_mean_MI": row["surrogate_mean_MI"],
                    "empirical_p": row["empirical_p"],
                    "FDR_q": row["FDR_q"],
                    "significant_FDR": row["significant_FDR"],
                })

    else:

        print(
            "WARNING: Script 31 results not found."
        )

    # --------------------------------------------------------
    # Script 32
    # --------------------------------------------------------

    if SURROGATE_32_PATH.exists():

        print(
            "\nLoading script 32 sensitivity results..."
        )

        df32 = pd.read_csv(
            SURROGATE_32_PATH
        )

        required_columns = {
            "minimum_shift_seconds",
            "n_surrogates",
            "channel_id",
            "phase_frequency",
            "amplitude_frequency",
            "observed_MI",
            "surrogate_mean_MI",
            "empirical_p",
            "FDR_q",
            "significant_FDR",
        }

        missing = (
            required_columns
            - set(df32.columns)
        )

        if missing:

            raise ValueError(
                "Missing columns in script 32 results: "
                f"{sorted(missing)}"
            )

        df32 = df32[
            df32["n_surrogates"] == 5000
        ]

        for candidate in CANDIDATES:

            selected = df32[
                (df32["channel_id"] == candidate["channel_id"])
                & (
                    df32["phase_frequency"]
                    == candidate["phase_frequency"]
                )
                & (
                    df32["amplitude_frequency"]
                    == candidate["amplitude_frequency"]
                )
            ]

            for _, row in selected.iterrows():

                rows.append({
                    "source_script": 32,
                    "channel_id": candidate["channel_id"],
                    "location": candidate["location"],
                    "status": candidate["status"],
                    "phase_frequency": candidate["phase_frequency"],
                    "amplitude_frequency": candidate["amplitude_frequency"],
                    "minimum_shift_seconds": row[
                        "minimum_shift_seconds"
                    ],
                    "n_surrogates": 5000,
                    "observed_MI": row["observed_MI"],
                    "surrogate_mean_MI": row["surrogate_mean_MI"],
                    "empirical_p": row["empirical_p"],
                    "FDR_q": row["FDR_q"],
                    "significant_FDR": row["significant_FDR"],
                })

    else:

        print(
            "WARNING: Script 32 results not found."
        )

    return pd.DataFrame(rows)


# ============================================================
# 12. LOAD WAVEFORM AND HARMONIC RESULTS
# ============================================================

def load_waveform_validation():

    summary_df = None
    harmonics_df = None

    if WAVEFORM_SUMMARY_PATH.exists():

        summary_df = pd.read_csv(
            WAVEFORM_SUMMARY_PATH
        )

    else:

        print(
            "WARNING: Script 33 waveform summary not found."
        )

    if WAVEFORM_HARMONICS_PATH.exists():

        harmonics_df = pd.read_csv(
            WAVEFORM_HARMONICS_PATH
        )

    else:

        print(
            "WARNING: Script 33 harmonic results not found."
        )

    rows = []

    for candidate in CANDIDATES:

        row = {
            "channel_id": candidate["channel_id"],
            "location": candidate["location"],
            "status": candidate["status"],
            "phase_frequency": candidate["phase_frequency"],
            "amplitude_frequency": candidate["amplitude_frequency"],
        }

        if summary_df is not None:

            selected = summary_df[
                (summary_df["channel_id"] == candidate["channel_id"])
                & (
                    summary_df["phase_frequency"]
                    == candidate["phase_frequency"]
                )
                & (
                    summary_df["amplitude_frequency"]
                    == candidate["amplitude_frequency"]
                )
            ]

            if len(selected) == 1:

                source = selected.iloc[0]

                for column in [
                    "pac_MI_recomputed",
                    "accepted_cycles",
                    "rejected_cycles",
                    "acceptance_percentage",
                    "mean_cycle_duration",
                    "cv_cycle_duration",
                    "mean_cycle_frequency",
                    "target_harmonic_number",
                    "target_harmonic_frequency",
                    "target_harmonic_ratio",
                    "amplitude_asymmetry",
                    "rise_decay_asymmetry",
                ]:

                    if column in selected.columns:

                        row[f"script33_{column}"] = source[column]

        if harmonics_df is not None:

            selected_harmonics = harmonics_df[
                (harmonics_df["channel_id"] == candidate["channel_id"])
                & (
                    harmonics_df["phase_frequency"]
                    == candidate["phase_frequency"]
                )
                & (
                    harmonics_df["amplitude_frequency"]
                    == candidate["amplitude_frequency"]
                )
            ]

            if len(selected_harmonics) > 0:

                nearest_index = (
                    selected_harmonics["frequency_Hz"]
                    - candidate["amplitude_frequency"]
                ).abs().idxmin()

                nearest = selected_harmonics.loc[
                    nearest_index
                ]

                row["nearest_harmonic_number"] = nearest[
                    "harmonic_number"
                ]

                row["nearest_harmonic_frequency"] = nearest[
                    "frequency_Hz"
                ]

                row["nearest_harmonic_ratio"] = nearest[
                    "amplitude_ratio_to_fundamental"
                ]

                row["distance_to_amplitude_center_Hz"] = abs(
                    nearest["frequency_Hz"]
                    - candidate["amplitude_frequency"]
                )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 13. BUILD ROBUSTNESS SUMMARY
# ============================================================

def build_robustness_summary(
    sampling_df,
    threshold_df,
    surrogate_df,
    waveform_df,
):

    rows = []

    for candidate in CANDIDATES:

        key = (
            sampling_df["channel_id"]
            == candidate["channel_id"]
        ) & (
            sampling_df["phase_frequency"]
            == candidate["phase_frequency"]
        ) & (
            sampling_df["amplitude_frequency"]
            == candidate["amplitude_frequency"]
        )

        sampling = sampling_df.loc[
            key
        ].iloc[0]

        threshold_selected = threshold_df[
            (threshold_df["channel_id"] == candidate["channel_id"])
            & (
                threshold_df["phase_frequency"]
                == candidate["phase_frequency"]
            )
            & (
                threshold_df["amplitude_frequency"]
                == candidate["amplitude_frequency"]
            )
            & (
                threshold_df["percentile"] == 20
            )
        ]

        full20 = threshold_selected[
            threshold_selected["sampling"] == "full_rate"
        ]

        decimated20 = threshold_selected[
            threshold_selected["sampling"] == "decimated"
        ]

        waveform = waveform_df[
            (waveform_df["channel_id"] == candidate["channel_id"])
            & (
                waveform_df["phase_frequency"]
                == candidate["phase_frequency"]
            )
            & (
                waveform_df["amplitude_frequency"]
                == candidate["amplitude_frequency"]
            )
        ]

        surrogate_selected = surrogate_df[
            (surrogate_df["channel_id"] == candidate["channel_id"])
            & (
                surrogate_df["phase_frequency"]
                == candidate["phase_frequency"]
            )
            & (
                surrogate_df["amplitude_frequency"]
                == candidate["amplitude_frequency"]
            )
            & (
                surrogate_df["source_script"] == 32
            )
            & (
                surrogate_df["n_surrogates"] == 5000
            )
        ]

        row = {
            "channel_id": candidate["channel_id"],
            "location": candidate["location"],
            "status": candidate["status"],
            "phase_frequency": candidate["phase_frequency"],
            "amplitude_frequency": candidate["amplitude_frequency"],
            "full_rate_MI": sampling["full_rate_MI"],
            "decimated_MI": sampling["decimated_MI"],
            "sampling_relative_difference_percent": sampling[
                "relative_difference_percent"
            ],
            "full_rate_MI_threshold20": (
                full20["MI"].iloc[0]
                if len(full20) == 1
                else np.nan
            ),
            "decimated_MI_threshold20": (
                decimated20["MI"].iloc[0]
                if len(decimated20) == 1
                else np.nan
            ),
            "surrogate32_significant_shifts": int(
                surrogate_selected["significant_FDR"].sum()
            ),
            "surrogate32_tested_shifts": len(
                surrogate_selected
            ),
        }

        if len(waveform) == 1:

            waveform_row = waveform.iloc[0]

            row["script33_MI"] = waveform_row.get(
                "script33_pac_MI_recomputed",
                np.nan,
            )

            row["script33_harmonic_ratio"] = waveform_row.get(
                "script33_target_harmonic_ratio",
                np.nan,
            )

            row["script33_amplitude_asymmetry"] = waveform_row.get(
                "script33_amplitude_asymmetry",
                np.nan,
            )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 14. FIGURE: SAMPLING COMPARISON
# ============================================================

def plot_sampling_comparison(sampling_df):

    labels = [
        (
            f"{int(row.channel_id)}\n"
            f"{int(row.phase_frequency)}–"
            f"{int(row.amplitude_frequency)} Hz"
        )
        for row in sampling_df.itertuples()
    ]

    x = np.arange(
        len(sampling_df)
    )

    width = 0.36

    fig, ax = plt.subplots(
        figsize=(11, 6),
    )

    ax.bar(
        x - width / 2,
        sampling_df["full_rate_MI"],
        width,
        label="Full sampling rate",
    )

    ax.bar(
        x + width / 2,
        sampling_df["decimated_MI"],
        width,
        label="Downsampled ×5",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_xlabel(
        "Channel and frequency combination"
    )

    ax.set_ylabel(
        "Tort Modulation Index"
    )

    ax.set_title(
        "PAC MI: full sampling rate versus downsampling ×5"
    )

    ax.legend()
    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    path = (
        FIGURES_DIR
        / "pac_robustness_sampling_comparison.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path)


# ============================================================
# 15. FIGURE: THRESHOLD SENSITIVITY
# ============================================================

def plot_threshold_sensitivity(threshold_df):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
        sharey=True,
    )

    for sampling, ax in zip(
        ["full_rate", "decimated"],
        axes,
    ):

        selected = threshold_df[
            threshold_df["sampling"] == sampling
        ]

        for candidate in CANDIDATES:

            subset = selected[
                (selected["channel_id"] == candidate["channel_id"])
                & (
                    selected["phase_frequency"]
                    == candidate["phase_frequency"]
                )
                & (
                    selected["amplitude_frequency"]
                    == candidate["amplitude_frequency"]
                )
            ]

            ax.plot(
                subset["percentile"],
                subset["MI"],
                marker="o",
                label=(
                    f"{candidate['channel_id']} | "
                    f"{int(candidate['phase_frequency'])}–"
                    f"{int(candidate['amplitude_frequency'])} Hz"
                ),
            )

        ax.set_title(
            "Full sampling rate"
            if sampling == "full_rate"
            else "Downsampled ×5"
        )

        ax.set_xlabel(
            "Amplitude threshold percentile"
        )

        ax.set_xticks(
            AMPLITUDE_PERCENTILES
        )

        ax.grid(
            alpha=0.25
        )

    axes[0].set_ylabel(
        "Tort Modulation Index"
    )

    axes[1].legend(
        fontsize=8,
        loc="best",
    )

    fig.suptitle(
        "PAC sensitivity to amplitude threshold"
    )

    fig.tight_layout()

    path = (
        FIGURES_DIR
        / "pac_robustness_threshold_sensitivity.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path)


# ============================================================
# 16. FIGURE: HARMONIC COMPARISON
# ============================================================

def plot_harmonic_comparison(waveform_df):

    if "nearest_harmonic_ratio" not in waveform_df.columns:

        print(
            "Skipping harmonic figure: no harmonic data available."
        )

        return

    if waveform_df["nearest_harmonic_ratio"].isna().all():

        print(
            "Skipping harmonic figure: harmonic ratios unavailable."
        )

        return

    labels = [
        (
            f"{int(row.channel_id)}\n"
            f"{int(row.phase_frequency)}–"
            f"{int(row.amplitude_frequency)} Hz"
        )
        for row in waveform_df.itertuples()
    ]

    x = np.arange(
        len(waveform_df)
    )

    fig, ax = plt.subplots(
        figsize=(11, 5),
    )

    ax.bar(
        x,
        waveform_df["nearest_harmonic_ratio"],
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_xlabel(
        "Channel and frequency combination"
    )

    ax.set_ylabel(
        "Harmonic amplitude / fundamental amplitude"
    )

    ax.set_title(
        "Nearest harmonic amplitude ratio"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    path = (
        FIGURES_DIR
        / "pac_robustness_harmonic_comparison.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path)


# ============================================================
# 17. FIGURE: ROBUSTNESS SUMMARY
# ============================================================

def plot_robustness_summary(summary_df):

    labels = [
        (
            f"{int(row.channel_id)} | "
            f"{int(row.phase_frequency)}–"
            f"{int(row.amplitude_frequency)} Hz"
        )
        for row in summary_df.itertuples()
    ]

    x = np.arange(
        len(summary_df)
    )

    fig, ax = plt.subplots(
        figsize=(12, 6),
    )

    ax.bar(
        x,
        summary_df["sampling_relative_difference_percent"],
    )

    ax.axhline(
        0,
        linewidth=1,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=20,
        ha="right",
    )

    ax.set_xlabel(
        "PAC candidate"
    )

    ax.set_ylabel(
        "Relative MI difference (%)"
    )

    ax.set_title(
        "Effect of downsampling on PAC MI"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    path = (
        FIGURES_DIR
        / "pac_robustness_summary.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path)


# ============================================================
# 18. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("PAC ROBUSTNESS AND WAVEFORM-SHAPE VALIDATION")
    print("=" * 75)

    print("\nConfiguration:")
    print("Sampling frequency:", FS)
    print("Downsampling factor:", DOWNSAMPLE_FACTOR)
    print("Effective sampling frequency:", EFFECTIVE_FS)
    print("Phase bandwidth:", PHASE_BANDWIDTH)
    print("Amplitude bandwidth:", AMPLITUDE_BANDWIDTH)
    print("Phase bins:", N_PHASE_BINS)
    print("Edge trimming:", EDGE_TRIM_SECONDS)
    print("Amplitude percentiles:", AMPLITUDE_PERCENTILES)

    data, channel_ids, locations = load_lfp_data()

    sampling_rows = []
    threshold_rows = []

    # --------------------------------------------------------
    # Analyze candidates
    # --------------------------------------------------------

    for candidate in CANDIDATES:

        print("\n" + "=" * 75)

        print(
            f"Channel {candidate['channel_id']} | "
            f"{candidate['location']} | "
            f"{candidate['phase_frequency']} Hz / "
            f"{candidate['amplitude_frequency']} Hz"
        )

        print("=" * 75)

        matches = np.where(
            channel_ids == candidate["channel_id"]
        )[0]

        if len(matches) != 1:

            raise ValueError(
                f"Channel {candidate['channel_id']} "
                "not found uniquely in NWB electrode table."
            )

        channel_index = int(
            matches[0]
        )

        signal = data[:, channel_index]

        prepared = prepare_candidate_signals(
            signal,
            candidate["phase_frequency"],
            candidate["amplitude_frequency"],
        )

        # Sampling comparison.
        sampling_result = analyze_sampling_resolution(
            candidate,
            prepared,
        )

        sampling_rows.append(
            sampling_result
        )

        print(
            "Full-rate MI:",
            sampling_result["full_rate_MI"],
        )

        print(
            "Decimated MI:",
            sampling_result["decimated_MI"],
        )

        print(
            "Relative difference (%):",
            sampling_result["relative_difference_percent"],
        )

        # Amplitude threshold sensitivity.
        candidate_threshold_rows = analyze_threshold_sensitivity(
            candidate,
            prepared,
        )

        threshold_rows.extend(
            candidate_threshold_rows
        )

        for row in candidate_threshold_rows:

            print(
                f"Threshold {row['percentile']}% | "
                f"{row['sampling']} | "
                f"MI={row['MI']:.8f} | "
                f"retained={row['retained_fraction']:.3f}"
            )

    # --------------------------------------------------------
    # Convert to dataframes
    # --------------------------------------------------------

    sampling_df = pd.DataFrame(
        sampling_rows
    )

    threshold_df = pd.DataFrame(
        threshold_rows
    )

    # --------------------------------------------------------
    # Existing surrogate results
    # --------------------------------------------------------

    surrogate_df = load_surrogate_validation()

    # --------------------------------------------------------
    # Existing waveform/harmonic results
    # --------------------------------------------------------

    waveform_df = load_waveform_validation()

    # --------------------------------------------------------
    # Integrated summary
    # --------------------------------------------------------

    summary_df = build_robustness_summary(
        sampling_df,
        threshold_df,
        surrogate_df,
        waveform_df,
    )

    # --------------------------------------------------------
    # Save CSV files
    # --------------------------------------------------------

    sampling_path = (
        RESULTS_DIR
        / "pac_robustness_sampling_comparison.csv"
    )

    threshold_path = (
        RESULTS_DIR
        / "pac_robustness_threshold_sensitivity.csv"
    )

    surrogate_path = (
        RESULTS_DIR
        / "pac_robustness_surrogate_validation.csv"
    )

    waveform_path = (
        RESULTS_DIR
        / "pac_robustness_waveform_validation.csv"
    )

    summary_path = (
        RESULTS_DIR
        / "pac_robustness_summary.csv"
    )

    sampling_df.to_csv(
        sampling_path,
        index=False,
    )

    threshold_df.to_csv(
        threshold_path,
        index=False,
    )

    surrogate_df.to_csv(
        surrogate_path,
        index=False,
    )

    waveform_df.to_csv(
        waveform_path,
        index=False,
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------------------------
    # Save numerical NPZ
    # --------------------------------------------------------

    npz_path = (
        RESULTS_DIR
        / "pac_robustness_results.npz"
    )

    np.savez_compressed(
        npz_path,
        channel_ids=np.array([
            candidate["channel_id"]
            for candidate in CANDIDATES
        ]),
        phase_frequencies=np.array([
            candidate["phase_frequency"]
            for candidate in CANDIDATES
        ]),
        amplitude_frequencies=np.array([
            candidate["amplitude_frequency"]
            for candidate in CANDIDATES
        ]),
        full_rate_MI=sampling_df[
            "full_rate_MI"
        ].to_numpy(),
        decimated_MI=sampling_df[
            "decimated_MI"
        ].to_numpy(),
        relative_difference_percent=sampling_df[
            "relative_difference_percent"
        ].to_numpy(),
        amplitude_percentiles=np.array(
            AMPLITUDE_PERCENTILES
        ),
        threshold_MI=threshold_df[
            "MI"
        ].to_numpy(),
        threshold_sampling=threshold_df[
            "sampling"
        ].to_numpy(dtype=str),
        threshold_percentiles=threshold_df[
            "percentile"
        ].to_numpy(),
        fs=FS,
        effective_fs=EFFECTIVE_FS,
        downsample_factor=DOWNSAMPLE_FACTOR,
        edge_trim_seconds=EDGE_TRIM_SECONDS,
        n_phase_bins=N_PHASE_BINS,
    )

    # --------------------------------------------------------
    # Generate figures
    # --------------------------------------------------------

    plot_sampling_comparison(
        sampling_df
    )

    plot_threshold_sensitivity(
        threshold_df
    )

    plot_harmonic_comparison(
        waveform_df
    )

    plot_robustness_summary(
        summary_df
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("PAC ROBUSTNESS ANALYSIS COMPLETED")
    print("=" * 75)

    print("\nSAMPLING COMPARISON:")

    print(
        sampling_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}",
        )
    )

    print("\nINTEGRATED ROBUSTNESS SUMMARY:")

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}",
        )
    )

    print("\nOUTPUT FILES:")

    for path in [
        sampling_path,
        threshold_path,
        surrogate_path,
        waveform_path,
        summary_path,
        npz_path,
    ]:

        print(path)

    print("\nFIGURES:")

    print(
        FIGURES_DIR
        / "pac_robustness_sampling_comparison.png"
    )

    print(
        FIGURES_DIR
        / "pac_robustness_threshold_sensitivity.png"
    )

    print(
        FIGURES_DIR
        / "pac_robustness_harmonic_comparison.png"
    )

    print(
        FIGURES_DIR
        / "pac_robustness_summary.png"
    )


if __name__ == "__main__":

    warnings.filterwarnings(
        "default",
        category=RuntimeWarning,
    )

    main()
