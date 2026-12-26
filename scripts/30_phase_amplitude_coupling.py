
#!/usr/bin/env python3
"""
30_phase_amplitude_coupling.py

Cross-Frequency Coupling (CFC):
Phase-Amplitude Coupling (PAC) using Tort Modulation Index.

Input:
    data/raw/DANDI_000253/dandi000253_excerpt.nwb

Outputs:
    results/pac_results.npz
    results/pac_channel_summary.csv
    results/pac_frequency_summary.csv
    results/figures/pac_comodulogram_channel_*.png
    results/figures/pac_comodulogram_mean.png
    results/figures/pac_comodulogram_median.png
    results/figures/pac_mi_channel_comparison.png
"""

from pathlib import Path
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

CHANNEL_IDS = np.array(
    [1234, 1242, 1250, 1258, 1266,
     1274, 1282, 1290, 1298, 1306]
)

CHANNEL_LOCATIONS = np.array(
    [
        "VISpm6b",
        "VISpm6a",
        "VISpm5",
        "VISpm5",
        "VISpm5",
        "VISpm4",
        "VISpm2/3",
        "VISpm2/3",
        "VISpm2/3",
        "VISpm1",
    ]
)

# Phase-frequency centers in Hz.
PHASE_FREQUENCIES = np.array(
    [4, 6, 8, 10, 12],
    dtype=float
)

# Amplitude-frequency centers in Hz.
AMPLITUDE_FREQUENCIES = np.arange(
    30,
    151,
    10,
    dtype=float
)

PHASE_BANDWIDTH = 2.0
AMPLITUDE_BANDWIDTH = 10.0

FILTER_ORDER = 4
N_PHASE_BINS = 18

# Exclude samples near filtering boundaries.
EDGE_TRIM_SECONDS = 4.0

# ============================================================
# FILTERING
# ============================================================

def bandpass_filter(data, low, high, fs, order=4):
    """
    Zero-phase Butterworth bandpass filtering.
    """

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

def calculate_tort_mi(phase, amplitude, n_bins=18):
    """
    Calculate Tort Modulation Index.

    MI = KL(P || U) / log(N)

    where:
        P = normalized mean-amplitude distribution
        U = uniform distribution
        N = number of phase bins
    """

    phase = np.asarray(phase)
    amplitude = np.asarray(amplitude)

    valid = (
        np.isfinite(phase)
        & np.isfinite(amplitude)
    )

    phase = phase[valid]
    amplitude = amplitude[valid]

    if len(phase) < 100:
        return np.nan

    phase_bin = np.floor(
        (phase + np.pi)
        / (2.0 * np.pi)
        * n_bins
    ).astype(int)

    phase_bin = np.clip(
        phase_bin,
        0,
        n_bins - 1
    )

    amplitude_sum = np.bincount(
        phase_bin,
        weights=amplitude,
        minlength=n_bins
    )

    sample_count = np.bincount(
        phase_bin,
        minlength=n_bins
    )

    mean_amplitude = np.divide(
        amplitude_sum,
        sample_count,
        out=np.zeros(n_bins, dtype=float),
        where=sample_count > 0
    )

    # Avoid empty phase bins distorting the calculation.
    nonempty = sample_count > 0

    if nonempty.sum() < n_bins:
        if nonempty.sum() == 0:
            return np.nan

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

    mi = kl_divergence / np.log(n_bins)

    return float(mi)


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
# PAC ANALYSIS
# ============================================================

def calculate_pac(data):

    n_samples, n_channels = data.shape

    n_phase = len(PHASE_FREQUENCIES)
    n_amplitude = len(AMPLITUDE_FREQUENCIES)

    edge_samples = int(
        EDGE_TRIM_SECONDS * FS
    )

    if n_samples <= 2 * edge_samples:
        raise ValueError(
            "Signal is too short for the selected edge trimming."
        )

    pac = np.full(
        (
            n_channels,
            n_phase,
            n_amplitude
        ),
        np.nan,
        dtype=np.float64
    )

    print("\nStarting PAC calculations...")
    print("Phase frequencies:", PHASE_FREQUENCIES)
    print("Amplitude frequencies:", AMPLITUDE_FREQUENCIES)
    print("Phase bins:", N_PHASE_BINS)

    for channel_index in range(n_channels):

        channel_id = CHANNEL_IDS[channel_index]

        print(
            f"\nChannel {channel_id} "
            f"({channel_index + 1}/{n_channels})"
        )

        signal = data[:, channel_index]

        # ----------------------------------------------------
        # Phase signals
        # ----------------------------------------------------

        phase_signals = {}

        for phase_frequency in PHASE_FREQUENCIES:

            low = (
                phase_frequency
                - PHASE_BANDWIDTH / 2.0
            )

            high = (
                phase_frequency
                + PHASE_BANDWIDTH / 2.0
            )

            filtered = bandpass_filter(
                signal,
                low,
                high,
                FS,
                FILTER_ORDER
            )

            analytic = hilbert(filtered)

            phase = np.angle(analytic)

            phase = phase[edge_samples:-edge_samples]

            phase_signals[phase_frequency] = phase

        # ----------------------------------------------------
        # Amplitude signals
        # ----------------------------------------------------

        amplitude_signals = {}

        for amplitude_frequency in AMPLITUDE_FREQUENCIES:

            low = (
                amplitude_frequency
                - AMPLITUDE_BANDWIDTH / 2.0
            )

            high = (
                amplitude_frequency
                + AMPLITUDE_BANDWIDTH / 2.0
            )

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

            amplitude_signals[
                amplitude_frequency
            ] = amplitude

        # ----------------------------------------------------
        # Tort Modulation Index
        # ----------------------------------------------------

        for phase_index, phase_frequency in enumerate(
            PHASE_FREQUENCIES
        ):

            phase = phase_signals[
                phase_frequency
            ]

            for amplitude_index, amplitude_frequency in enumerate(
                AMPLITUDE_FREQUENCIES
            ):

                amplitude = amplitude_signals[
                    amplitude_frequency
                ]

                pac[channel_index, phase_index, amplitude_index] = (
                    calculate_tort_mi(
                        phase,
                        amplitude,
                        N_PHASE_BINS
                    )
                )

        print(
            "PAC completed for channel:",
            channel_id
        )

    return pac


# ============================================================
# SAVE NUMERICAL RESULTS
# ============================================================

def save_results(pac):

    output_path = RESULTS_DIR / "pac_results.npz"

    np.savez_compressed(
        output_path,
        PAC=pac,
        phase_frequencies=PHASE_FREQUENCIES,
        amplitude_frequencies=AMPLITUDE_FREQUENCIES,
        channel_ids=CHANNEL_IDS,
        channel_locations=CHANNEL_LOCATIONS,
        fs=FS,
        phase_bandwidth=PHASE_BANDWIDTH,
        amplitude_bandwidth=AMPLITUDE_BANDWIDTH,
        n_phase_bins=N_PHASE_BINS,
        edge_trim_seconds=EDGE_TRIM_SECONDS,
        method="Tort Modulation Index"
    )

    print("\nNPZ saved:", output_path)

    # --------------------------------------------------------
    # Channel-level summary
    # --------------------------------------------------------

    channel_rows = []

    for channel_index, channel_id in enumerate(CHANNEL_IDS):

        values = pac[channel_index]

        channel_rows.append(
            {
                "channel_id": channel_id,
                "channel_location": CHANNEL_LOCATIONS[
                    channel_index
                ],
                "mean_MI": np.nanmean(values),
                "median_MI": np.nanmedian(values),
                "max_MI": np.nanmax(values),
                "min_MI": np.nanmin(values),
                "std_MI": np.nanstd(values),
            }
        )

    channel_df = pd.DataFrame(channel_rows)

    channel_path = (
        RESULTS_DIR / "pac_channel_summary.csv"
    )

    channel_df.to_csv(
        channel_path,
        index=False
    )

    print("Channel summary saved:", channel_path)

    # --------------------------------------------------------
    # Frequency-level summary
    # --------------------------------------------------------

    frequency_rows = []

    for phase_index, phase_frequency in enumerate(
        PHASE_FREQUENCIES
    ):

        for amplitude_index, amplitude_frequency in enumerate(
            AMPLITUDE_FREQUENCIES
        ):

            values = pac[
                :,
                phase_index,
                amplitude_index
            ]

            frequency_rows.append(
                {
                    "phase_frequency": phase_frequency,
                    "amplitude_frequency": amplitude_frequency,
                    "mean_MI": np.nanmean(values),
                    "median_MI": np.nanmedian(values),
                    "std_MI": np.nanstd(values),
                    "n_channels": np.isfinite(values).sum(),
                }
            )

    frequency_df = pd.DataFrame(
        frequency_rows
    )

    frequency_path = (
        RESULTS_DIR / "pac_frequency_summary.csv"
    )

    frequency_df.to_csv(
        frequency_path,
        index=False
    )

    print("Frequency summary saved:", frequency_path)

    return channel_df, frequency_df


# ============================================================
# COMODULOGRAMS
# ============================================================

def plot_comodulogram(
    matrix,
    title,
    output_path
):

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    image = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=[
            AMPLITUDE_FREQUENCIES[0] - 5,
            AMPLITUDE_FREQUENCIES[-1] + 5,
            PHASE_FREQUENCIES[0] - 1,
            PHASE_FREQUENCIES[-1] + 1,
        ],
        cmap="viridis"
    )

    ax.set_xlabel(
        "Amplitude frequency (Hz)"
    )

    ax.set_ylabel(
        "Phase frequency (Hz)"
    )

    ax.set_title(title)

    ax.set_xticks(
        AMPLITUDE_FREQUENCIES
    )

    ax.set_yticks(
        PHASE_FREQUENCIES
    )

    colorbar = fig.colorbar(
        image,
        ax=ax
    )

    colorbar.set_label(
        "Tort Modulation Index"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved figure:", output_path)


def generate_comodulograms(pac):

    print("\nGenerating comodulograms...")

    # --------------------------------------------------------
    # Individual channel comodulograms
    # --------------------------------------------------------

    for channel_index, channel_id in enumerate(CHANNEL_IDS):

        matrix = pac[channel_index]

        output_path = (
            FIGURES_DIR
            / f"pac_comodulogram_channel_{channel_id}.png"
        )

        plot_comodulogram(
            matrix,
            (
                f"PAC comodulogram | Channel {channel_id} "
                f"| {CHANNEL_LOCATIONS[channel_index]}"
            ),
            output_path
        )

    # --------------------------------------------------------
    # Mean across channels
    # --------------------------------------------------------

    mean_matrix = np.nanmean(
        pac,
        axis=0
    )

    plot_comodulogram(
        mean_matrix,
        "Mean PAC comodulogram across 10 channels",
        FIGURES_DIR / "pac_comodulogram_mean.png"
    )

    # --------------------------------------------------------
    # Median across channels
    # --------------------------------------------------------

    median_matrix = np.nanmedian(
        pac,
        axis=0
    )

    plot_comodulogram(
        median_matrix,
        "Median PAC comodulogram across 10 channels",
        FIGURES_DIR / "pac_comodulogram_median.png"
    )


# ============================================================
# CHANNEL COMPARISON
# ============================================================

def plot_channel_comparison(channel_df):

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    x = np.arange(
        len(channel_df)
    )

    ax.bar(
        x,
        channel_df["mean_MI"]
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        channel_df["channel_id"].astype(str)
    )

    ax.set_xlabel("Channel ID")
    ax.set_ylabel("Mean Tort Modulation Index")

    ax.set_title(
        "Mean PAC Modulation Index by channel"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    output_path = (
        FIGURES_DIR / "pac_mi_channel_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved figure:", output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("PHASE-AMPLITUDE COUPLING ANALYSIS")
    print("=" * 75)

    print("\nConfiguration:")
    print("Sampling frequency:", FS)
    print("Phase frequencies:", PHASE_FREQUENCIES)
    print("Amplitude frequencies:", AMPLITUDE_FREQUENCIES)
    print("Phase bandwidth:", PHASE_BANDWIDTH)
    print("Amplitude bandwidth:", AMPLITUDE_BANDWIDTH)
    print("Number of phase bins:", N_PHASE_BINS)
    print("Edge trimming:", EDGE_TRIM_SECONDS, "seconds")

    data = load_lfp_data()

    pac = calculate_pac(data)

    channel_df, frequency_df = save_results(
        pac
    )

    generate_comodulograms(
        pac
    )

    plot_channel_comparison(
        channel_df
    )

    print("\n" + "=" * 75)
    print("PAC ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print("\nCHANNEL SUMMARY:")
    print(
        channel_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nTOP 10 PHASE-AMPLITUDE COMBINATIONS:")
    print(
        frequency_df.sort_values(
            "mean_MI",
            ascending=False
        ).head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nOUTPUT FILES:")
    print("results/pac_results.npz")
    print("results/pac_channel_summary.csv")
    print("results/pac_frequency_summary.csv")
    print("results/figures/pac_comodulogram_*.png")
    print("results/figures/pac_mi_channel_comparison.png")


if __name__ == "__main__":
    warnings.filterwarnings(
        "default",
        category=RuntimeWarning
    )

    main()
