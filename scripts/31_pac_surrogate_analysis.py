
#!/usr/bin/env python3
"""
31_pac_surrogate_analysis.py

Surrogate-based statistical validation of Phase-Amplitude Coupling (PAC).

Method:
    Tort Modulation Index
    Circular time-shift surrogates
    Empirical one-sided p-values
    Benjamini-Hochberg FDR correction

Input:
    data/raw/DANDI_000253/dandi000253_excerpt.nwb

Outputs:
    results/pac_surrogate_results.npz
    results/pac_surrogate_pairwise.csv
    results/pac_surrogate_channel_summary.csv
    results/pac_surrogate_frequency_summary.csv

Figures:
    results/figures/pac_observed_mi_surrogate.png
    results/figures/pac_surrogate_pvalues.png
    results/figures/pac_surrogate_fdr.png
    results/figures/pac_surrogate_channel_significance.png
"""

from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert
from pynwb import NWBHDF5IO


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

NWB_PATH = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "DANDI_000253"
    / "dandi000253_excerpt.nwb"
)

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

FS = 1249.9986642329602

CHANNEL_IDS = np.array([
    1234, 1242, 1250, 1258, 1266,
    1274, 1282, 1290, 1298, 1306
])

CHANNEL_LOCATIONS = np.array([
    "VISpm6b",
    "VISpm6a",
    "VISpm5",
    "VISpm5",
    "VISpm5",
    "VISpm4",
    "VISpm2/3",
    "VISpm2/3",
    "VISpm2/3",
    "VISpm1"
])

PHASE_FREQUENCIES = np.array(
    [4, 6, 8, 10, 12],
    dtype=float
)

AMPLITUDE_FREQUENCIES = np.arange(
    30, 151, 10, dtype=float
)

PHASE_BANDWIDTH = 2.0
AMPLITUDE_BANDWIDTH = 10.0

FILTER_ORDER = 4
N_PHASE_BINS = 18
EDGE_TRIM_SECONDS = 4.0

# Surrogate configuration.
N_SURROGATES = 500
MIN_SHIFT_SECONDS = 1.0

# After filtering and Hilbert transformation,
# retain every fifth sample (approximately 250 Hz).
DOWNSAMPLE_FACTOR = 5

RANDOM_SEED = 42
FDR_ALPHA = 0.05

# Progress reporting.
PROGRESS_INTERVAL = 25


# ============================================================
# FILTERING
# ============================================================

def bandpass_filter(data, low, high, fs, order=4):
    """Zero-phase Butterworth bandpass filtering."""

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
        output="sos"
    )

    return sosfiltfilt(
        sos,
        data,
        axis=0
    )


# ============================================================
# TORT MODULATION INDEX
# ============================================================

def calculate_tort_mi_from_bins(
    phase_bins,
    amplitude,
    n_bins=18
):
    """Calculate Tort MI using precomputed phase-bin indices."""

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
        minlength=n_bins
    )

    sample_count = np.bincount(
        bins,
        minlength=n_bins
    )

    mean_amplitude = np.divide(
        amplitude_sum,
        sample_count,
        out=np.zeros(n_bins, dtype=float),
        where=sample_count > 0
    )

    nonempty = sample_count > 0

    if nonempty.sum() == 0:
        return np.nan

    if nonempty.sum() < n_bins:
        mean_amplitude[~nonempty] = np.mean(
            mean_amplitude[nonempty]
        )

    total = np.sum(mean_amplitude)

    if not np.isfinite(total) or total <= 0:
        return np.nan

    probability = mean_amplitude / total

    positive = probability > 0

    kl_divergence = np.sum(
        probability[positive]
        * np.log(
            probability[positive] * n_bins
        )
    )

    return float(
        kl_divergence / np.log(n_bins)
    )


def phase_to_bins(phase, n_bins=18):
    """Convert phase values to integer bin indices."""

    bins = np.floor(
        (phase + np.pi)
        / (2.0 * np.pi)
        * n_bins
    ).astype(np.int32)

    return np.clip(
        bins,
        0,
        n_bins - 1
    )


# ============================================================
# BENJAMINI-HOCHBERG FDR
# ============================================================

def benjamini_hochberg(p_values):
    """
    Benjamini-Hochberg FDR correction.

    NaN values are excluded from correction.
    Returns adjusted q-values with original shape.
    """

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    flat = p_values.ravel()

    valid_indices = np.where(
        np.isfinite(flat)
    )[0]

    q_flat = np.full(
        flat.shape,
        np.nan,
        dtype=float
    )

    if len(valid_indices) == 0:
        return q_flat.reshape(p_values.shape)

    valid_p = flat[valid_indices]

    order = np.argsort(valid_p)

    sorted_p = valid_p[order]

    n_tests = len(sorted_p)

    ranks = np.arange(
        1,
        n_tests + 1
    )

    adjusted = (
        sorted_p * n_tests / ranks
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(
        adjusted,
        0.0,
        1.0
    )

    q_valid = np.empty_like(adjusted)

    q_valid[order] = adjusted

    q_flat[valid_indices] = q_valid

    return q_flat.reshape(p_values.shape)


# ============================================================
# LOAD NWB DATA
# ============================================================

def load_lfp_data():

    print("\nLoading NWB file...")

    if not NWB_PATH.exists():
        raise FileNotFoundError(
            f"NWB file not found: {NWB_PATH}"
        )

    with NWBHDF5IO(
        str(NWB_PATH),
        "r"
    ) as io:

        nwb = io.read()

        lfp = nwb.acquisition["probe_1_lfp"]

        series = lfp.electrical_series[
            "probe_1_lfp_window"
        ]

        raw = np.asarray(
            series.data[:],
            dtype=np.float64
        )

        conversion = float(
            getattr(series, "conversion", 1.0)
        )

        offset = float(
            getattr(series, "offset", 0.0)
        )

        data_volts = (
            raw * conversion + offset
        )

        data_uv = data_volts * 1e6

    if data_uv.ndim != 2:
        raise ValueError(
            "Expected LFP data with shape (samples, channels)."
        )

    if data_uv.shape[1] != len(CHANNEL_IDS):
        raise ValueError(
            f"Expected {len(CHANNEL_IDS)} channels, "
            f"received {data_uv.shape[1]}."
        )

    if not np.all(np.isfinite(data_uv)):
        raise ValueError(
            "Input contains NaN or infinite values."
        )

    print("Data loaded successfully.")
    print("Shape:", data_uv.shape)
    print("Sampling frequency:", FS, "Hz")
    print("Duration:", data_uv.shape[0] / FS, "seconds")
    print("Channels:", len(CHANNEL_IDS))

    return data_uv


# ============================================================
# PRECOMPUTE PHASE AND AMPLITUDE
# ============================================================

def prepare_channel_signals(signal):

    edge_samples = int(
        EDGE_TRIM_SECONDS * FS
    )

    phase_bins = []
    amplitude_envelopes = []

    for frequency in PHASE_FREQUENCIES:

        low = frequency - PHASE_BANDWIDTH / 2.0
        high = frequency + PHASE_BANDWIDTH / 2.0

        filtered = bandpass_filter(
            signal,
            low,
            high,
            FS,
            FILTER_ORDER
        )

        analytic = hilbert(filtered)

        phase = np.angle(analytic)

        phase = phase[
            edge_samples:-edge_samples
        ]

        phase = phase[::DOWNSAMPLE_FACTOR]

        phase_bins.append(
            phase_to_bins(
                phase,
                N_PHASE_BINS
            )
        )

    for frequency in AMPLITUDE_FREQUENCIES:

        low = frequency - AMPLITUDE_BANDWIDTH / 2.0
        high = frequency + AMPLITUDE_BANDWIDTH / 2.0

        filtered = bandpass_filter(
            signal,
            low,
            high,
            FS,
            FILTER_ORDER
        )

        analytic = hilbert(filtered)

        amplitude = np.abs(analytic)

        amplitude = amplitude[
            edge_samples:-edge_samples
        ]

        amplitude = amplitude[::DOWNSAMPLE_FACTOR]

        amplitude_envelopes.append(
            amplitude
        )

    phase_lengths = {
        len(x) for x in phase_bins
    }

    amplitude_lengths = {
        len(x) for x in amplitude_envelopes
    }

    if len(phase_lengths) != 1 or len(amplitude_lengths) != 1:
        raise RuntimeError(
            "Inconsistent signal lengths after processing."
        )

    if phase_lengths != amplitude_lengths:
        raise RuntimeError(
            "Phase and amplitude arrays have different lengths."
        )

    return (
        np.asarray(phase_bins, dtype=np.int32),
        np.asarray(amplitude_envelopes, dtype=np.float64)
    )


# ============================================================
# PAC SURROGATE ANALYSIS
# ============================================================

def calculate_observed_and_surrogates(data):

    n_channels = data.shape[1]
    n_phase = len(PHASE_FREQUENCIES)
    n_amplitude = len(AMPLITUDE_FREQUENCIES)

    observed = np.full(
        (n_channels, n_phase, n_amplitude),
        np.nan,
        dtype=float
    )

    surrogate_values = np.full(
        (
            n_channels,
            N_SURROGATES,
            n_phase,
            n_amplitude
        ),
        np.nan,
        dtype=np.float32
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    min_shift = int(
        MIN_SHIFT_SECONDS
        * FS
        / DOWNSAMPLE_FACTOR
    )

    print("\nStarting surrogate PAC analysis...")
    print("Number of surrogates:", N_SURROGATES)
    print("Minimum circular shift:", MIN_SHIFT_SECONDS, "seconds")
    print("Effective sampling frequency:",
          FS / DOWNSAMPLE_FACTOR, "Hz")

    for channel_index in range(n_channels):

        channel_id = CHANNEL_IDS[channel_index]

        print(
            f"\nPreparing channel {channel_id} "
            f"({channel_index + 1}/{n_channels})"
        )

        signal = data[:, channel_index]

        phase_bins, amplitudes = prepare_channel_signals(
            signal
        )

        n_samples = amplitudes.shape[1]

        if n_samples <= 2 * min_shift:
            raise ValueError(
                "Signal too short for selected surrogate shifts."
            )

        # ----------------------------------------------------
        # Observed PAC
        # ----------------------------------------------------

        for phase_index in range(n_phase):

            bins = phase_bins[phase_index]

            for amplitude_index in range(n_amplitude):

                envelope = amplitudes[amplitude_index]

                observed[
                    channel_index,
                    phase_index,
                    amplitude_index
                ] = calculate_tort_mi_from_bins(
                    bins,
                    envelope,
                    N_PHASE_BINS
                )

        # ----------------------------------------------------
        # Surrogate PAC
        # ----------------------------------------------------

        print("Observed PAC calculated.")
        print("Generating surrogate distributions...")

        for surrogate_index in range(N_SURROGATES):

            shift = int(
                rng.integers(
                    min_shift,
                    n_samples - min_shift
                )
            )

            # One common shift is applied to all amplitude
            # envelopes in this channel and surrogate.
            shifted_amplitudes = np.roll(
                amplitudes,
                shift,
                axis=1
            )

            for phase_index in range(n_phase):

                bins = phase_bins[phase_index]

                for amplitude_index in range(n_amplitude):

                    envelope = shifted_amplitudes[
                        amplitude_index
                    ]

                    surrogate_values[
                        channel_index,
                        surrogate_index,
                        phase_index,
                        amplitude_index
                    ] = calculate_tort_mi_from_bins(
                        bins,
                        envelope,
                        N_PHASE_BINS
                    )

            if (
                (surrogate_index + 1) % PROGRESS_INTERVAL == 0
                or surrogate_index + 1 == N_SURROGATES
            ):
                print(
                    f"Channel {channel_id}: "
                    f"{surrogate_index + 1}/{N_SURROGATES} "
                    "surrogates completed"
                )

        print(
            f"Channel {channel_id}: analysis completed."
        )

    return observed, surrogate_values


# ============================================================
# STATISTICAL TESTING
# ============================================================

def calculate_empirical_statistics(
    observed,
    surrogate_values
):

    print("\nCalculating empirical p-values...")

    valid = (
        np.isfinite(observed)
        & np.all(
            np.isfinite(surrogate_values),
            axis=1
        )
    )

    exceedances = np.sum(
        surrogate_values >= observed[:, None, :, :],
        axis=1
    )

    p_values = (
        1.0 + exceedances
    ) / (
        1.0 + N_SURROGATES
    )

    p_values[~valid] = np.nan

    q_values = benjamini_hochberg(
        p_values
    )

    significant = (
        np.isfinite(q_values)
        & (q_values < FDR_ALPHA)
    )

    surrogate_mean = np.nanmean(
        surrogate_values,
        axis=1
    )

    surrogate_std = np.nanstd(
        surrogate_values,
        axis=1,
        ddof=1
    )

    surrogate_percentile = np.nanmean(
        surrogate_values <= observed[:, None, :, :],
        axis=1
    )

    return {
        "p_values": p_values,
        "q_values": q_values,
        "significant": significant,
        "surrogate_mean": surrogate_mean,
        "surrogate_std": surrogate_std,
        "surrogate_percentile": surrogate_percentile
    }


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    observed,
    surrogate_values,
    statistics
):

    output_path = (
        RESULTS_DIR / "pac_surrogate_results.npz"
    )

    np.savez_compressed(
        output_path,
        observed_PAC=observed,
        surrogate_PAC=surrogate_values,
        p_values=statistics["p_values"],
        q_values=statistics["q_values"],
        significant=statistics["significant"],
        surrogate_mean=statistics["surrogate_mean"],
        surrogate_std=statistics["surrogate_std"],
        surrogate_percentile=statistics["surrogate_percentile"],
        phase_frequencies=PHASE_FREQUENCIES,
        amplitude_frequencies=AMPLITUDE_FREQUENCIES,
        channel_ids=CHANNEL_IDS,
        channel_locations=CHANNEL_LOCATIONS,
        fs=FS,
        effective_fs=FS / DOWNSAMPLE_FACTOR,
        phase_bandwidth=PHASE_BANDWIDTH,
        amplitude_bandwidth=AMPLITUDE_BANDWIDTH,
        n_phase_bins=N_PHASE_BINS,
        edge_trim_seconds=EDGE_TRIM_SECONDS,
        n_surrogates=N_SURROGATES,
        min_shift_seconds=MIN_SHIFT_SECONDS,
        downsample_factor=DOWNSAMPLE_FACTOR,
        random_seed=RANDOM_SEED,
        fdr_alpha=FDR_ALPHA,
        method="Tort MI with circular time-shift surrogates"
    )

    print("\nNPZ saved:", output_path)

    rows = []

    for channel_index, channel_id in enumerate(CHANNEL_IDS):

        for phase_index, phase_frequency in enumerate(
            PHASE_FREQUENCIES
        ):

            for amplitude_index, amplitude_frequency in enumerate(
                AMPLITUDE_FREQUENCIES
            ):

                rows.append({
                    "channel_id": channel_id,
                    "channel_location": CHANNEL_LOCATIONS[
                        channel_index
                    ],
                    "phase_frequency": phase_frequency,
                    "amplitude_frequency": amplitude_frequency,
                    "observed_MI": observed[
                        channel_index,
                        phase_index,
                        amplitude_index
                    ],
                    "surrogate_mean_MI": statistics[
                        "surrogate_mean"
                    ][
                        channel_index,
                        phase_index,
                        amplitude_index
                    ],
                    "surrogate_std_MI": statistics[
                        "surrogate_std"
                    ][
                        channel_index,
                        phase_index,
                        amplitude_index
                    ],
                    "empirical_p": statistics[
                        "p_values"
                    ][
                        channel_index,
                        phase_index,
                        amplitude_index
                    ],
                    "FDR_q": statistics[
                        "q_values"
                    ][
                        channel_index,
                        phase_index,
                        amplitude_index
                    ],
                    "surrogate_percentile": statistics[
                        "surrogate_percentile"
                    ][
                        channel_index,
                        phase_index,
                        amplitude_index
                    ],
                    "significant_FDR": statistics[
                        "significant"
                    ][
                        channel_index,
                        phase_index,
                        amplitude_index
                    ]
                })

    pairwise_df = pd.DataFrame(rows)

    pairwise_path = (
        RESULTS_DIR / "pac_surrogate_pairwise.csv"
    )

    pairwise_df.to_csv(
        pairwise_path,
        index=False
    )

    print("Pairwise results saved:", pairwise_path)

    # --------------------------------------------------------
    # Channel summary
    # --------------------------------------------------------

    channel_rows = []

    for channel_id in CHANNEL_IDS:

        subset = pairwise_df[
            pairwise_df["channel_id"] == channel_id
        ]

        channel_rows.append({
            "channel_id": channel_id,
            "mean_observed_MI": subset[
                "observed_MI"
            ].mean(),
            "mean_surrogate_MI": subset[
                "surrogate_mean_MI"
            ].mean(),
            "significant_pairs": int(
                subset["significant_FDR"].sum()
            ),
            "tested_pairs": int(
                subset["FDR_q"].notna().sum()
            )
        })

    channel_df = pd.DataFrame(
        channel_rows
    )

    channel_path = (
        RESULTS_DIR / "pac_surrogate_channel_summary.csv"
    )

    channel_df.to_csv(
        channel_path,
        index=False
    )

    print("Channel summary saved:", channel_path)

    # --------------------------------------------------------
    # Frequency-pair summary across channels
    # --------------------------------------------------------

    frequency_df = (
        pairwise_df
        .groupby(
            [
                "phase_frequency",
                "amplitude_frequency"
            ],
            as_index=False
        )
        .agg(
            mean_observed_MI=("observed_MI", "mean"),
            median_observed_MI=("observed_MI", "median"),
            mean_surrogate_MI=("surrogate_mean_MI", "mean"),
            mean_empirical_p=("empirical_p", "mean"),
            mean_FDR_q=("FDR_q", "mean"),
            significant_channels=("significant_FDR", "sum"),
            n_channels=("channel_id", "nunique")
        )
    )

    frequency_path = (
        RESULTS_DIR / "pac_surrogate_frequency_summary.csv"
    )

    frequency_df.to_csv(
        frequency_path,
        index=False
    )

    print("Frequency summary saved:", frequency_path)

    return pairwise_df, channel_df, frequency_df


# ============================================================
# FIGURES
# ============================================================

def plot_heatmap(
    matrix,
    title,
    colorbar_label,
    output_path,
    cmap="viridis",
    vmin=None,
    vmax=None
):

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    image = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax
    )

    ax.set_xticks(
        np.arange(len(AMPLITUDE_FREQUENCIES))
    )

    ax.set_xticklabels(
        AMPLITUDE_FREQUENCIES.astype(int)
    )

    ax.set_yticks(
        np.arange(len(PHASE_FREQUENCIES))
    )

    ax.set_yticklabels(
        PHASE_FREQUENCIES.astype(int)
    )

    ax.set_xlabel(
        "Amplitude frequency (Hz)"
    )

    ax.set_ylabel(
        "Phase frequency (Hz)"
    )

    ax.set_title(title)

    colorbar = fig.colorbar(
        image,
        ax=ax
    )

    colorbar.set_label(
        colorbar_label
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved figure:", output_path)


def generate_figures(
    observed,
    statistics,
    channel_df
):

    mean_observed = np.nanmean(
        observed,
        axis=0
    )

    mean_surrogate = np.nanmean(
        statistics["surrogate_mean"],
        axis=0
    )

    mean_p = np.nanmean(
        statistics["p_values"],
        axis=0
    )

    mean_q = np.nanmean(
        statistics["q_values"],
        axis=0
    )

    # --------------------------------------------------------
    # Observed MI versus surrogate mean
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 2,
        figsize=(16, 6)
    )

    for ax, matrix, title in [
        (
            axes[0],
            mean_observed,
            "Observed PAC"
        ),
        (
            axes[1],
            mean_surrogate,
            "Mean surrogate PAC"
        )
    ]:

        image = ax.imshow(
            matrix,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="viridis"
        )

        ax.set_xticks(
            np.arange(len(AMPLITUDE_FREQUENCIES))
        )

        ax.set_xticklabels(
            AMPLITUDE_FREQUENCIES.astype(int)
        )

        ax.set_yticks(
            np.arange(len(PHASE_FREQUENCIES))
        )

        ax.set_yticklabels(
            PHASE_FREQUENCIES.astype(int)
        )

        ax.set_xlabel("Amplitude frequency (Hz)")
        ax.set_ylabel("Phase frequency (Hz)")
        ax.set_title(title)

        fig.colorbar(
            image,
            ax=ax,
            label="Tort Modulation Index"
        )

    fig.suptitle(
        "Observed and surrogate PAC across 10 channels"
    )

    fig.tight_layout()

    path = (
        FIGURES_DIR
        / "pac_observed_mi_surrogate.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved figure:", path)

    # --------------------------------------------------------
    # Empirical p-values
    # --------------------------------------------------------

    plot_heatmap(
        mean_p,
        "Mean empirical PAC p-values across channels",
        "Mean empirical p-value",
        FIGURES_DIR / "pac_surrogate_pvalues.png",
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    # --------------------------------------------------------
    # FDR q-values
    # --------------------------------------------------------

    plot_heatmap(
        mean_q,
        "Mean FDR-adjusted PAC q-values across channels",
        "Mean FDR q-value",
        FIGURES_DIR / "pac_surrogate_fdr.png",
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    # --------------------------------------------------------
    # Number of significant channels
    # --------------------------------------------------------

    significant_count = np.sum(
        statistics["significant"],
        axis=0
    )

    plot_heatmap(
        significant_count,
        "Number of channels with significant PAC",
        "Number of significant channels",
        FIGURES_DIR / "pac_surrogate_channel_significance.png",
        cmap="magma",
        vmin=0,
        vmax=len(CHANNEL_IDS)
    )

    # --------------------------------------------------------
    # Channel-level comparison
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    x = np.arange(
        len(channel_df)
    )

    ax.bar(
        x,
        channel_df["significant_pairs"]
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        channel_df["channel_id"].astype(str)
    )

    ax.set_xlabel("Channel ID")
    ax.set_ylabel("Number of significant PAC pairs")

    ax.set_title(
        "Significant PAC frequency pairs by channel"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    path = (
        FIGURES_DIR
        / "pac_surrogate_channel_significance_bar.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved figure:", path)


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    print("=" * 75)
    print("PAC SURROGATE STATISTICAL ANALYSIS")
    print("=" * 75)

    print("\nConfiguration:")
    print("Sampling frequency:", FS)
    print("Effective sampling frequency:",
          FS / DOWNSAMPLE_FACTOR)
    print("Phase frequencies:", PHASE_FREQUENCIES)
    print("Amplitude frequencies:", AMPLITUDE_FREQUENCIES)
    print("Phase bandwidth:", PHASE_BANDWIDTH)
    print("Amplitude bandwidth:", AMPLITUDE_BANDWIDTH)
    print("Phase bins:", N_PHASE_BINS)
    print("Edge trimming:", EDGE_TRIM_SECONDS)
    print("Surrogates:", N_SURROGATES)
    print("Minimum shift:", MIN_SHIFT_SECONDS)
    print("FDR alpha:", FDR_ALPHA)
    print("Random seed:", RANDOM_SEED)

    data = load_lfp_data()

    observed, surrogate_values = (
        calculate_observed_and_surrogates(data)
    )

    statistics = calculate_empirical_statistics(
        observed,
        surrogate_values
    )

    pairwise_df, channel_df, frequency_df = save_results(
        observed,
        surrogate_values,
        statistics
    )

    generate_figures(
        observed,
        statistics,
        channel_df
    )

    elapsed = time.time() - start_time

    n_significant = int(
        statistics["significant"].sum()
    )

    n_tests = int(
        np.isfinite(statistics["q_values"]).sum()
    )

    print("\n" + "=" * 75)
    print("PAC SURROGATE ANALYSIS COMPLETED")
    print("=" * 75)

    print("\nSTATISTICAL SUMMARY:")
    print("Number of tested channel-frequency combinations:", n_tests)
    print("Number of FDR-significant combinations:", n_significant)

    if n_tests > 0:
        print(
            "Percentage significant:",
            f"{100 * n_significant / n_tests:.2f}%"
        )

    print("\nCHANNEL SUMMARY:")
    print(
        channel_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nTOP 15 RESULTS BY FDR q-VALUE:")
    print(
        pairwise_df.sort_values(
            "FDR_q",
            ascending=True
        ).head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}"
        )
    )

    print("\nTOP 10 OBSERVED MI VALUES:")
    print(
        frequency_df.sort_values(
            "mean_observed_MI",
            ascending=False
        ).head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}"
        )
    )

    print("\nElapsed time:", round(elapsed / 60, 2), "minutes")

    print("\nOUTPUT FILES:")
    print("results/pac_surrogate_results.npz")
    print("results/pac_surrogate_pairwise.csv")
    print("results/pac_surrogate_channel_summary.csv")
    print("results/pac_surrogate_frequency_summary.csv")
    print("results/figures/pac_surrogate_*.png")


if __name__ == "__main__":

    warnings.filterwarnings(
        "default",
        category=RuntimeWarning
    )

    main()
