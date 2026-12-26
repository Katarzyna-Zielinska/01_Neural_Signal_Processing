#!/usr/bin/env python3
"""
PAC EVENT-TRIGGERED ANALYSIS

Analysis of high-frequency amplitude events relative to the phase
of low-frequency LFP oscillations.

Main configurations:
    Channel 1242: 6 Hz phase / 130 Hz amplitude
    Channel 1250: 6 Hz phase / 60 Hz amplitude
    Channel 1290: 8 Hz phase / 80 Hz amplitude

Methods:
    - Butterworth bandpass filtering (SOS)
    - Hilbert phase and amplitude extraction
    - Amplitude-envelope event detection
    - Event duration and amplitude measurements
    - Circular phase statistics
    - Rayleigh test
    - Circular-shift surrogate analysis
    - Benjamini-Hochberg FDR correction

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

from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import circmean, circstd
from scipy.ndimage import binary_closing


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    "/mnt/e/Neuroinformatics/P1_Neural_Signal_Processing"
)

NWB_PATH = (
    BASE_DIR
    / "data/raw/DANDI_000253/dandi000253_excerpt.nwb"
)

RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# RECORDING PARAMETERS
# ============================================================

FS = 1249.9986642329602
EDGE_TRIM_SECONDS = 4.0
V_TO_UV = 1e6


# ============================================================
# PAC CONFIGURATIONS
# ============================================================

CONFIGURATIONS = [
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
]


# ============================================================
# EVENT DETECTION PARAMETERS
# ============================================================

AMPLITUDE_PERCENTILES = [75, 90]
MIN_EVENT_DURATION_MS = 20.0
MAX_INTER_EVENT_GAP_MS = 20.0
MIN_EVENTS_FOR_STATISTICS = 10


# ============================================================
# SURROGATE PARAMETERS
# ============================================================

N_SURROGATES = 5000
MINIMUM_SHIFTS_SECONDS = [1, 2, 5, 10]
RANDOM_SEED = 20261226
FDR_ALPHA = 0.05


# ============================================================
# FILTER PARAMETERS
# ============================================================

FILTER_ORDER = 4
PHASE_BANDWIDTH = 1.0
AMPLITUDE_BANDWIDTH = 5.0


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
    if len(phases) == 0:
        return np.nan

    return float(
        np.abs(np.mean(np.exp(1j * phases)))
    )


def circular_mean_angle(phases):
    if len(phases) == 0:
        return np.nan

    return float(
        circmean(
            phases,
            high=np.pi,
            low=-np.pi
        )
    )


# ============================================================
# BENJAMINI-HOCHBERG FDR
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(p_values, dtype=float)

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

    adjusted = np.clip(adjusted, 0, 1)

    sorted_q = np.empty(n)
    sorted_q[order] = adjusted
    q_values[valid] = sorted_q

    return q_values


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

    return float(z), float(np.clip(p, 0, 1))


# ============================================================
# NWB LOADING
# ============================================================

def load_lfp_data():

    print("Loading NWB file...")

    if not NWB_PATH.is_file():
        raise FileNotFoundError(NWB_PATH)

    from pynwb import NWBHDF5IO

    with NWBHDF5IO(str(NWB_PATH), "r") as io:

        nwb = io.read()

        # IMPORTANT:
        # probe_1_lfp is an LFP container, not an ElectricalSeries.
        # The actual data are stored in probe_1_lfp_window.

        lfp_container = nwb.acquisition["probe_1_lfp"]

        if not hasattr(lfp_container, "electrical_series"):
            raise TypeError(
                "The 'probe_1_lfp' acquisition does not expose "
                "an electrical_series collection."
            )

        available_series = list(
            lfp_container.electrical_series.keys()
        )

        if "probe_1_lfp_window" not in available_series:
            raise KeyError(
                "Expected ElectricalSeries 'probe_1_lfp_window' "
                f"not found. Available series: {available_series}"
            )

        series = lfp_container.electrical_series[
            "probe_1_lfp_window"
        ]

        data = np.asarray(
            series.data[:],
            dtype=np.float64
        )

        electrode_table = nwb.electrodes

        all_electrode_ids = np.asarray(
            electrode_table.id[:],
            dtype=int
        )

        all_locations = np.asarray(
            electrode_table["location"].data[:],
            dtype=str
        )

        region_indices = np.asarray(
            series.electrodes.data[:],
            dtype=int
        )

        channel_ids = (
            all_electrode_ids[region_indices].tolist()
        )

        channel_locations = (
            all_locations[region_indices].tolist()
        )

    if data.ndim != 2:
        raise ValueError(
            f"Expected 2D LFP data, got shape {data.shape}"
        )

    if data.shape[1] != len(channel_ids):
        raise ValueError(
            "Mismatch between LFP columns and electrode metadata."
        )

    if not np.all(np.isfinite(data)):
        raise ValueError(
            "LFP data contain NaN or Inf values."
        )

    data *= V_TO_UV

    print("Data shape:", data.shape)
    print("Channel IDs:", channel_ids)
    print("Locations:", channel_locations)
    print("Sampling frequency:", FS)
    print("Duration:", len(data) / FS, "seconds")

    return data, channel_ids, channel_locations


# ============================================================
# FILTERING
# ============================================================

def bandpass_filter(signal, center_frequency, bandwidth):

    low = center_frequency - bandwidth
    high = center_frequency + bandwidth
    nyquist = FS / 2

    if low <= 0 or high >= nyquist:
        raise ValueError(
            f"Invalid bandpass limits: {low}-{high} Hz"
        )

    sos = butter(
        FILTER_ORDER,
        [low, high],
        btype="bandpass",
        fs=FS,
        output="sos"
    )

    return sosfiltfilt(sos, signal)


def extract_phase_and_amplitude(
    signal,
    phase_frequency,
    amplitude_frequency
):

    phase_signal = bandpass_filter(
        signal,
        phase_frequency,
        PHASE_BANDWIDTH
    )

    amplitude_signal = bandpass_filter(
        signal,
        amplitude_frequency,
        AMPLITUDE_BANDWIDTH
    )

    phase = np.angle(hilbert(phase_signal))
    amplitude = np.abs(hilbert(amplitude_signal))

    return phase, amplitude


# ============================================================
# EVENT DETECTION
# ============================================================

def detect_events(amplitude, threshold_percentile):

    threshold = np.percentile(
        amplitude,
        threshold_percentile
    )

    above_threshold = amplitude >= threshold

    min_duration_samples = max(
        1,
        int(round(MIN_EVENT_DURATION_MS * FS / 1000))
    )

    max_gap_samples = max(
        0,
        int(round(MAX_INTER_EVENT_GAP_MS * FS / 1000))
    )

    if max_gap_samples > 0:

        structure = np.ones(
            max_gap_samples + 1,
            dtype=bool
        )

        above_threshold = binary_closing(
            above_threshold,
            structure=structure
        )

    transitions = np.diff(
        np.concatenate(
            (
                [False],
                above_threshold,
                [False]
            )
        ).astype(int)
    )

    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0]

    events = []

    for start, end in zip(starts, ends):

        duration_samples = end - start

        if duration_samples < min_duration_samples:
            continue

        segment = amplitude[start:end]

        peak_relative = int(np.argmax(segment))
        peak_index = start + peak_relative

        events.append(
            {
                "start": int(start),
                "end": int(end),
                "peak": int(peak_index),
                "duration_samples": int(duration_samples),
                "duration_seconds": duration_samples / FS,
                "peak_amplitude": float(np.max(segment)),
                "mean_amplitude": float(np.mean(segment)),
                "median_amplitude": float(np.median(segment)),
                "threshold": float(threshold),
            }
        )

    return events, threshold


# ============================================================
# EVENT PHASE ASSIGNMENT
# ============================================================

def assign_event_phases(
    events,
    phase,
    amplitude,
    segment_start_sample
):

    output = []

    for event_index, event in enumerate(events):

        start = event["start"]
        end = event["end"]
        peak = event["peak"]

        phase_onset = float(wrap_phase(phase[start]))
        phase_peak = float(wrap_phase(phase[peak]))
        phase_offset = float(wrap_phase(phase[end - 1]))

        record = {
            "event_index": event_index,
            "event_start_sample": segment_start_sample + start,
            "event_end_sample": segment_start_sample + end,
            "event_peak_sample": segment_start_sample + peak,
            "event_start_seconds": (
                (segment_start_sample + start) / FS
            ),
            "event_end_seconds": (
                (segment_start_sample + end) / FS
            ),
            "event_peak_seconds": (
                (segment_start_sample + peak) / FS
            ),
            "duration_seconds": event["duration_seconds"],
            "peak_amplitude": event["peak_amplitude"],
            "mean_amplitude": event["mean_amplitude"],
            "median_amplitude": event["median_amplitude"],
            "threshold": event["threshold"],
            "phase_at_onset": phase_onset,
            "phase_at_peak": phase_peak,
            "phase_at_offset": phase_offset,
            "amplitude_at_peak": float(amplitude[peak]),
        }

        output.append(record)

    return output


# ============================================================
# SURROGATE ANALYSIS
# ============================================================

def surrogate_phase_test(
    event_peak_indices,
    phase,
    minimum_shift_seconds,
    rng
):

    n_samples = len(phase)

    min_shift = int(minimum_shift_seconds * FS)

    if n_samples <= 2 * min_shift:
        raise ValueError(
            "Signal is too short for selected surrogate shift."
        )

    observed_phases = phase[event_peak_indices]

    observed_R = circular_resultant_length(
        observed_phases
    )

    surrogate_R = np.empty(
        N_SURROGATES,
        dtype=float
    )

    for i in range(N_SURROGATES):

        shift = int(
            rng.integers(
                min_shift,
                n_samples - min_shift
            )
        )

        shifted_indices = (
            event_peak_indices + shift
        ) % n_samples

        shifted_phases = phase[shifted_indices]

        surrogate_R[i] = circular_resultant_length(
            shifted_phases
        )

    p_value = (
        1 + np.sum(surrogate_R >= observed_R)
    ) / (
        1 + N_SURROGATES
    )

    return (
        float(observed_R),
        float(p_value),
        surrogate_R
    )


# ============================================================
# FIGURE 1: EVENT DETECTION EXAMPLES
# ============================================================

def plot_event_detection_examples(examples, output_path):

    fig, axes = plt.subplots(
        len(examples),
        1,
        figsize=(15, 11),
        sharex=False
    )

    if len(examples) == 1:
        axes = [axes]

    for ax, item in zip(axes, examples):

        t = item["time"]
        amplitude = item["amplitude"]
        threshold = item["threshold"]

        ax.plot(
            t,
            amplitude,
            linewidth=0.8,
            label="HF amplitude envelope"
        )

        ax.axhline(
            threshold,
            linestyle="--",
            linewidth=1.2,
            label="Detection threshold"
        )

        for event in item["events"]:
            ax.axvspan(
                event["start"] + t[0],
                event["end"] + t[0],
                alpha=0.15
            )

        ax.set_title(
            f"Channel {item['channel_id']} | "
            f"{item['phase_frequency']} Hz / "
            f"{item['amplitude_frequency']} Hz | "
            f"{item['percentile']}th percentile"
        )

        ax.set_ylabel("Amplitude (µV)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time (s)")

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================
# FIGURE 2: EVENT RASTER
# ============================================================

def plot_event_raster(event_dataframe, output_path):

    fig, ax = plt.subplots(figsize=(14, 7))

    configurations = list(
        event_dataframe[
            ["channel_id", "threshold_percentile"]
        ]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )

    for y, (channel_id, percentile) in enumerate(configurations):

        subset = event_dataframe[
            (event_dataframe["channel_id"] == channel_id)
            &
            (
                event_dataframe["threshold_percentile"]
                == percentile
            )
        ]

        ax.scatter(
            subset["event_peak_seconds"],
            np.full(len(subset), y),
            marker="|",
            s=65,
            label=f"{channel_id}, {percentile}%"
        )

    ax.set_yticks(np.arange(len(configurations)))

    ax.set_yticklabels(
        [
            f"{channel} | {percentile}%"
            for channel, percentile in configurations
        ]
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Channel and threshold")
    ax.set_title("High-frequency event raster")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================
# FIGURE 3: PHASE HISTOGRAMS
# ============================================================

def plot_phase_histograms(event_dataframe, output_path):

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(13, 12),
        subplot_kw={"projection": "polar"}
    )

    configurations = list(
        event_dataframe[
            [
                "channel_id",
                "phase_frequency",
                "amplitude_frequency",
                "threshold_percentile"
            ]
        ]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )

    for ax, config in zip(
        axes.flatten(),
        configurations
    ):

        channel_id, phase_freq, amp_freq, percentile = config

        subset = event_dataframe[
            (event_dataframe["channel_id"] == channel_id)
            &
            (
                event_dataframe["threshold_percentile"]
                == percentile
            )
        ]

        phases = subset["phase_at_peak"].to_numpy()

        if len(phases) > 0:

            ax.hist(
                phases,
                bins=18,
                range=(-np.pi, np.pi)
            )

            mean_phase = circular_mean_angle(phases)

            ax.plot(
                [mean_phase, mean_phase],
                [0, max(1, len(phases))],
                linewidth=2
            )

        ax.set_title(
            f"{channel_id} | {phase_freq:g} Hz / "
            f"{amp_freq:g} Hz | {percentile}%"
        )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================
# FIGURE 4: POLAR PLOTS
# ============================================================

def plot_polar_distributions(event_dataframe, output_path):

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(13, 12),
        subplot_kw={"projection": "polar"}
    )

    configurations = list(
        event_dataframe[
            [
                "channel_id",
                "phase_frequency",
                "amplitude_frequency",
                "threshold_percentile"
            ]
        ]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )

    for ax, config in zip(axes.flatten(), configurations):

        channel_id, phase_freq, amp_freq, percentile = config

        subset = event_dataframe[
            (event_dataframe["channel_id"] == channel_id)
            &
            (
                event_dataframe["threshold_percentile"]
                == percentile
            )
        ]

        phases = subset["phase_at_peak"].to_numpy()
        phases = phases[np.isfinite(phases)]

        if len(phases) == 0:
            continue

        R = circular_resultant_length(phases)
        mean_phase = circular_mean_angle(phases)

        ax.scatter(
            phases,
            np.ones(len(phases)),
            s=12,
            alpha=0.5,
            label="Event peak phases"
        )

        ax.annotate(
            "",
            xy=(mean_phase, R),
            xytext=(mean_phase, 0),
            arrowprops={
                "arrowstyle": "->",
                "linewidth": 2
            }
        )

        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)

        ax.set_title(
            f"{channel_id} | {phase_freq:g}/{amp_freq:g} Hz\n"
            f"N={len(phases)}, MRL={R:.3f}"
        )

        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================
# FIGURE 5: SURROGATE DISTRIBUTIONS
# ============================================================

def plot_surrogate_distributions(surrogate_storage, output_path):

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(13, 12)
    )

    configurations = list(surrogate_storage.keys())

    for ax, key in zip(
        axes.flatten(),
        configurations
    ):

        item = surrogate_storage[key]

        surrogate = item["surrogate_R"]
        observed = item["observed_R"]

        ax.hist(
            surrogate,
            bins=40,
            density=True,
            alpha=0.7
        )

        ax.axvline(
            observed,
            linestyle="--",
            linewidth=2,
            label="Observed R"
        )

        ax.set_title(key)
        ax.set_xlabel("Mean resultant length")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================
# FIGURE 6: SUMMARY COMPARISON
# ============================================================

def plot_summary_comparison(summary_dataframe, output_path):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6)
    )

    labels = (
        summary_dataframe["channel_id"].astype(str)
        + " | "
        + summary_dataframe["threshold_percentile"].astype(str)
        + "%"
    )

    axes[0].bar(
        np.arange(len(summary_dataframe)),
        summary_dataframe["mean_resultant_length"]
    )

    axes[0].set_xticks(
        np.arange(len(summary_dataframe))
    )

    axes[0].set_xticklabels(
        labels,
        rotation=45,
        ha="right"
    )

    axes[0].set_ylabel("Mean resultant length")
    axes[0].set_title("Event phase concentration")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(
        np.arange(len(summary_dataframe)),
        summary_dataframe["n_events"]
    )

    axes[1].set_xticks(
        np.arange(len(summary_dataframe))
    )

    axes[1].set_xticklabels(
        labels,
        rotation=45,
        ha="right"
    )

    axes[1].set_ylabel("Number of events")
    axes[1].set_title("Detected event counts")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    start_time = time.time()

    print_section("PAC EVENT-TRIGGERED ANALYSIS")

    print("Sampling frequency:", FS)
    print("Edge trimming:", EDGE_TRIM_SECONDS)
    print("Amplitude percentiles:", AMPLITUDE_PERCENTILES)
    print("Minimum event duration:", MIN_EVENT_DURATION_MS, "ms")
    print("Maximum merge gap:", MAX_INTER_EVENT_GAP_MS, "ms")
    print("Surrogates per shift:", N_SURROGATES)
    print("Minimum shifts:", MINIMUM_SHIFTS_SECONDS)
    print("Random seed:", RANDOM_SEED)

    data, channel_ids, channel_locations = load_lfp_data()

    trim_samples = int(EDGE_TRIM_SECONDS * FS)

    if len(data) <= 2 * trim_samples:
        raise ValueError(
            "Recording is too short after edge trimming."
        )

    segment_start_sample = trim_samples
    segment_end_sample = len(data) - trim_samples

    all_event_records = []
    summary_records = []
    surrogate_records = []

    surrogate_storage = {}
    detection_examples = []

    rng = np.random.default_rng(RANDOM_SEED)

    # --------------------------------------------------------
    # CONFIGURATION LOOP
    # --------------------------------------------------------

    for config in CONFIGURATIONS:

        channel_id = config["channel_id"]

        if channel_id not in channel_ids:
            raise ValueError(
                f"Channel {channel_id} not found in NWB."
            )

        channel_index = channel_ids.index(channel_id)
        signal = data[:, channel_index]

        phase, amplitude = extract_phase_and_amplitude(
            signal,
            config["phase_frequency"],
            config["amplitude_frequency"]
        )

        phase = phase[
            segment_start_sample:segment_end_sample
        ]

        amplitude = amplitude[
            segment_start_sample:segment_end_sample
        ]

        time_axis = (
            np.arange(len(phase)) + segment_start_sample
        ) / FS

        print_section(
            f"CHANNEL {channel_id} | "
            f"{config['phase_frequency']} Hz / "
            f"{config['amplitude_frequency']} Hz"
        )

        for percentile in AMPLITUDE_PERCENTILES:

            print(f"\nThreshold percentile: {percentile}")

            events, threshold = detect_events(
                amplitude,
                percentile
            )

            event_records = assign_event_phases(
                events,
                phase,
                amplitude,
                segment_start_sample
            )

            n_events = len(event_records)

            print("Threshold:", threshold, "µV")
            print("Detected events:", n_events)

            if n_events == 0:
                print(
                    "No events detected for this configuration."
                )
                continue

            for record in event_records:

                record.update(
                    {
                        "channel_id": channel_id,
                        "location": config["location"],
                        "phase_frequency": config["phase_frequency"],
                        "amplitude_frequency": config["amplitude_frequency"],
                        "threshold_percentile": percentile,
                        "configuration_status": config["status"],
                    }
                )

                all_event_records.append(record)

            phases_at_peak = np.asarray(
                [
                    event["phase_at_peak"]
                    for event in event_records
                ]
            )

            phases_at_onset = np.asarray(
                [
                    event["phase_at_onset"]
                    for event in event_records
                ]
            )

            R = circular_resultant_length(phases_at_peak)
            mean_phase = circular_mean_angle(phases_at_peak)

            phase_std = float(
                circstd(
                    phases_at_peak,
                    high=np.pi,
                    low=-np.pi
                )
            )

            rayleigh_z, rayleigh_p = rayleigh_test(
                phases_at_peak
            )

            mean_duration = float(
                np.mean(
                    [
                        event["duration_seconds"]
                        for event in event_records
                    ]
                )
            )

            mean_peak_amplitude = float(
                np.mean(
                    [
                        event["peak_amplitude"]
                        for event in event_records
                    ]
                )
            )

            mean_amplitude = float(
                np.mean(
                    [
                        event["mean_amplitude"]
                        for event in event_records
                    ]
                )
            )

            # ------------------------------------------------
            # SURROGATE TESTS
            # ------------------------------------------------

            peak_indices = np.asarray(
                [
                    event["event_peak_sample"]
                    - segment_start_sample
                    for event in event_records
                ],
                dtype=int
            )

            surrogate_results = {}

            for min_shift in MINIMUM_SHIFTS_SECONDS:

                print(
                    f"Surrogate test: min shift = {min_shift}s"
                )

                (
                    observed_R,
                    surrogate_p,
                    surrogate_R
                ) = surrogate_phase_test(
                    peak_indices,
                    phase,
                    min_shift,
                    rng
                )

                surrogate_results[min_shift] = {
                    "observed_R": observed_R,
                    "p_value": surrogate_p,
                    "surrogate_R": surrogate_R,
                }

                key = (
                    f"ch{channel_id}_"
                    f"{percentile}pct_"
                    f"{min_shift}s"
                )

                surrogate_storage[key] = {
                    "observed_R": observed_R,
                    "surrogate_R": surrogate_R,
                }

                surrogate_records.append(
                    {
                        "channel_id": channel_id,
                        "location": config["location"],
                        "phase_frequency": config["phase_frequency"],
                        "amplitude_frequency": config["amplitude_frequency"],
                        "threshold_percentile": percentile,
                        "minimum_shift_seconds": min_shift,
                        "n_events": n_events,
                        "observed_R": observed_R,
                        "empirical_p": surrogate_p,
                    }
                )

            # ------------------------------------------------
            # SUMMARY
            # ------------------------------------------------

            shift_p_values = [
                surrogate_results[s]["p_value"]
                for s in MINIMUM_SHIFTS_SECONDS
            ]

            # Conservative summary: largest p-value across
            # the tested shift constraints.
            conservative_p = float(np.max(shift_p_values))

            summary_records.append(
                {
                    "channel_id": channel_id,
                    "location": config["location"],
                    "configuration_status": config["status"],
                    "phase_frequency": config["phase_frequency"],
                    "amplitude_frequency": config["amplitude_frequency"],
                    "threshold_percentile": percentile,
                    "threshold_amplitude": threshold,
                    "n_events": n_events,
                    "sufficient_events": (
                        n_events >= MIN_EVENTS_FOR_STATISTICS
                    ),
                    "mean_event_duration_seconds": mean_duration,
                    "mean_peak_amplitude": mean_peak_amplitude,
                    "mean_event_amplitude": mean_amplitude,
                    "mean_resultant_length": R,
                    "preferred_phase_radians": mean_phase,
                    "preferred_phase_degrees": np.degrees(mean_phase),
                    "circular_phase_sd": phase_std,
                    "rayleigh_z": rayleigh_z,
                    "rayleigh_p": rayleigh_p,
                    "surrogate_p_min": float(np.min(shift_p_values)),
                    "surrogate_p_max": conservative_p,
                }
            )

            print("Mean resultant length:", R)
            print("Preferred phase:", mean_phase)
            print("Rayleigh p-value:", rayleigh_p)
            print("Conservative surrogate p:", conservative_p)

            # ------------------------------------------------
            # EXAMPLE PLOT DATA
            # ------------------------------------------------

            if percentile == 75:

                max_samples = min(
                    len(amplitude),
                    int(15 * FS)
                )

                example_events = []

                for event in events:

                    if event["start"] < max_samples:

                        example_events.append(
                            {
                                "start": event["start"] / FS,
                                "end": event["end"] / FS,
                            }
                        )

                detection_examples.append(
                    {
                        "channel_id": channel_id,
                        "phase_frequency": config["phase_frequency"],
                        "amplitude_frequency": config["amplitude_frequency"],
                        "percentile": percentile,
                        "time": time_axis[:max_samples],
                        "amplitude": amplitude[:max_samples],
                        "threshold": threshold,
                        "events": example_events,
                    }
                )

    # ========================================================
    # DATAFRAME CREATION
    # ========================================================

    event_df = pd.DataFrame(all_event_records)
    summary_df = pd.DataFrame(summary_records)
    surrogate_df = pd.DataFrame(surrogate_records)

    if summary_df.empty:
        raise RuntimeError(
            "No valid event summaries were generated."
        )

    # ========================================================
    # FDR CORRECTION
    # ========================================================

    summary_df["surrogate_q"] = np.nan

    valid = (
        summary_df["sufficient_events"]
        &
        np.isfinite(summary_df["surrogate_p_max"])
    )

    if valid.any():

        summary_df.loc[
            valid,
            "surrogate_q"
        ] = benjamini_hochberg(
            summary_df.loc[
                valid,
                "surrogate_p_max"
            ].to_numpy()
        )

    summary_df["surrogate_significant_FDR"] = (
        summary_df["surrogate_q"] < FDR_ALPHA
    )

    summary_df["rayleigh_q"] = np.nan

    valid_rayleigh = (
        summary_df["sufficient_events"]
        &
        np.isfinite(summary_df["rayleigh_p"])
    )

    if valid_rayleigh.any():

        summary_df.loc[
            valid_rayleigh,
            "rayleigh_q"
        ] = benjamini_hochberg(
            summary_df.loc[
                valid_rayleigh,
                "rayleigh_p"
            ].to_numpy()
        )

    if not surrogate_df.empty:

        surrogate_df["FDR_q_all_tests"] = (
            benjamini_hochberg(
                surrogate_df["empirical_p"].to_numpy()
            )
        )

    # ========================================================
    # SAVE CSV FILES
    # ========================================================

    event_path = RESULTS_DIR / "pac_event_detection.csv"
    summary_path = RESULTS_DIR / "pac_event_summary.csv"
    phase_path = RESULTS_DIR / "pac_event_phase_distribution.csv"
    surrogate_path = RESULTS_DIR / "pac_event_surrogate_results.csv"
    statistics_path = RESULTS_DIR / "pac_event_statistical_summary.csv"

    event_df.to_csv(event_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    surrogate_df.to_csv(surrogate_path, index=False)

    # Phase distribution: 18 bins per configuration.
    phase_distribution = []

    for _, row in summary_df.iterrows():

        subset = event_df[
            (event_df["channel_id"] == row["channel_id"])
            &
            (
                event_df["threshold_percentile"]
                == row["threshold_percentile"]
            )
        ]

        phases = subset["phase_at_peak"].to_numpy()

        counts, edges = np.histogram(
            phases,
            bins=18,
            range=(-np.pi, np.pi)
        )

        for i in range(len(counts)):

            phase_distribution.append(
                {
                    "channel_id": row["channel_id"],
                    "threshold_percentile": row["threshold_percentile"],
                    "bin_index": i,
                    "phase_bin_start": edges[i],
                    "phase_bin_end": edges[i + 1],
                    "phase_bin_center": (
                        edges[i] + edges[i + 1]
                    ) / 2,
                    "event_count": counts[i],
                    "event_fraction": (
                        counts[i] / len(phases)
                        if len(phases) > 0
                        else np.nan
                    ),
                }
            )

    phase_df = pd.DataFrame(phase_distribution)
    phase_df.to_csv(phase_path, index=False)
    summary_df.to_csv(statistics_path, index=False)

    # ========================================================
    # SAVE NPZ
    # ========================================================

    np.savez_compressed(
        RESULTS_DIR / "pac_event_results.npz",

        event_start_seconds=(
            event_df["event_start_seconds"].to_numpy()
            if not event_df.empty
            else np.array([])
        ),

        event_peak_seconds=(
            event_df["event_peak_seconds"].to_numpy()
            if not event_df.empty
            else np.array([])
        ),

        event_end_seconds=(
            event_df["event_end_seconds"].to_numpy()
            if not event_df.empty
            else np.array([])
        ),

        phase_at_onset=(
            event_df["phase_at_onset"].to_numpy()
            if not event_df.empty
            else np.array([])
        ),

        phase_at_peak=(
            event_df["phase_at_peak"].to_numpy()
            if not event_df.empty
            else np.array([])
        ),

        event_duration=(
            event_df["duration_seconds"].to_numpy()
            if not event_df.empty
            else np.array([])
        ),

        peak_amplitude=(
            event_df["peak_amplitude"].to_numpy()
            if not event_df.empty
            else np.array([])
        ),

        summary_channel_id=summary_df["channel_id"].to_numpy(),

        summary_threshold=summary_df[
            "threshold_percentile"
        ].to_numpy(),

        summary_MRL=summary_df[
            "mean_resultant_length"
        ].to_numpy(),

        summary_preferred_phase=summary_df[
            "preferred_phase_radians"
        ].to_numpy(),

        summary_surrogate_p=summary_df[
            "surrogate_p_max"
        ].to_numpy(),

        summary_surrogate_q=summary_df[
            "surrogate_q"
        ].to_numpy(),
    )

    # ========================================================
    # FIGURES
    # ========================================================

    if not event_df.empty:

        plot_event_raster(
            event_df,
            FIGURES_DIR / "pac_event_raster.png"
        )

        plot_phase_histograms(
            event_df,
            FIGURES_DIR / "pac_event_phase_histograms.png"
        )

        plot_polar_distributions(
            event_df,
            FIGURES_DIR / "pac_event_polar_plots.png"
        )

    if detection_examples:

        plot_event_detection_examples(
            detection_examples,
            FIGURES_DIR / "pac_event_detection_examples.png"
        )

    if surrogate_storage:

        plot_surrogate_distributions(
            surrogate_storage,
            FIGURES_DIR / "pac_event_surrogate_distributions.png"
        )

    plot_summary_comparison(
        summary_df,
        FIGURES_DIR / "pac_event_summary_comparison.png"
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print_section(
        "PAC EVENT-TRIGGERED ANALYSIS COMPLETED"
    )

    print("\nEVENT SUMMARY:")

    display_columns = [
        "channel_id",
        "phase_frequency",
        "amplitude_frequency",
        "threshold_percentile",
        "n_events",
        "mean_resultant_length",
        "preferred_phase_degrees",
        "rayleigh_p",
        "surrogate_p_max",
        "surrogate_q",
        "surrogate_significant_FDR",
    ]

    print(
        summary_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nOUTPUT FILES:")
    print(event_path)
    print(summary_path)
    print(phase_path)
    print(surrogate_path)
    print(statistics_path)
    print(RESULTS_DIR / "pac_event_results.npz")

    print("\nFIGURES:")
    print(FIGURES_DIR)

    print(
        "\nTotal events:",
        len(event_df)
    )

    print(
        "Total configurations:",
        len(summary_df)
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



