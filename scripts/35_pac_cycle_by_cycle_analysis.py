
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import spearmanr
from pynwb import NWBHDF5IO


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    "/mnt/e/Neuroinformatics/P1_Neural_Signal_Processing"
)

NWB_PATH = (
    PROJECT_DIR
    / "data/raw/DANDI_000253/dandi000253_excerpt.nwb"
)

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

FS = 1249.9986642329602

FILTER_ORDER = 4
EDGE_TRIM_SECONDS = 4.0

N_PHASE_BINS = 18
N_CYCLE_POINTS = 256

PERIOD_MIN_FACTOR = 0.5
PERIOD_MAX_FACTOR = 1.5

MAX_HARMONIC = 5

CANDIDATES = [
    {
        "channel_id": 1242,
        "phase_frequency": 6.0,
        "amplitude_frequency": 130.0,
        "status": "reproducible",
    },
    {
        "channel_id": 1250,
        "phase_frequency": 6.0,
        "amplitude_frequency": 60.0,
        "status": "reproducible",
    },
    {
        "channel_id": 1290,
        "phase_frequency": 8.0,
        "amplitude_frequency": 80.0,
        "status": "reproducible",
    },
    {
        "channel_id": 1242,
        "phase_frequency": 8.0,
        "amplitude_frequency": 130.0,
        "status": "exploratory",
    },
    {
        "channel_id": 1250,
        "phase_frequency": 8.0,
        "amplitude_frequency": 50.0,
        "status": "exploratory",
    },
]

EXPECTED_CHANNEL_IDS = [
    1234, 1242, 1250, 1258, 1266,
    1274, 1282, 1290, 1298, 1306
]

EXPECTED_LOCATIONS = [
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


# ============================================================
# FILTERING
# ============================================================

def bandpass_filter(data, low, high, fs, order=4):

    nyquist = fs / 2.0

    if low <= 0 or high >= nyquist or low >= high:
        raise ValueError(
            f"Invalid bandpass limits: {low}-{high} Hz"
        )

    sos = butter(
        order,
        [low, high],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    return sosfiltfilt(sos, data)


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

        data_volts = raw * conversion + offset
        data_uv = data_volts * 1e6

        # ----------------------------------------------------
        # Correct electrode metadata mapping
        # ----------------------------------------------------

        electrode_table = series.electrodes.table

        # IDs are stored in the DynamicTable ID vector.
        all_electrode_ids = np.asarray(
            electrode_table.id[:],
            dtype=int
        )

        # Location is stored in a separate DynamicTable column.
        all_locations = np.asarray(
            electrode_table["location"].data[:],
            dtype=str
        )

        # These are row indices into the electrode table.
        region_indices = np.asarray(
            series.electrodes.data[:],
            dtype=int
        )

        channel_ids = all_electrode_ids[
            region_indices
        ].tolist()

        channel_locations = all_locations[
            region_indices
        ].tolist()

    if data_uv.ndim != 2:
        raise ValueError(
            "Expected LFP data with shape (samples, channels)."
        )

    if data_uv.shape[1] != len(channel_ids):
        raise ValueError(
            "Electrode metadata and LFP channel count differ."
        )

    if not np.all(np.isfinite(data_uv)):
        raise ValueError(
            "LFP data contain NaN or infinite values."
        )

    if channel_ids != EXPECTED_CHANNEL_IDS:
        raise ValueError(
            "Unexpected channel ID order.\n"
            f"Expected: {EXPECTED_CHANNEL_IDS}\n"
            f"Received: {channel_ids}"
        )

    if channel_locations != EXPECTED_LOCATIONS:
        raise ValueError(
            "Unexpected electrode location order.\n"
            f"Expected: {EXPECTED_LOCATIONS}\n"
            f"Received: {channel_locations}"
        )

    print("Data shape:", data_uv.shape)
    print("Channel IDs:", channel_ids)
    print("Locations:", channel_locations)
    print("Sampling frequency:", FS, "Hz")
    print(
        "Duration:",
        data_uv.shape[0] / FS,
        "seconds"
    )

    return data_uv, channel_ids, channel_locations


# ============================================================
# POSITIVE-GOING ZERO CROSSINGS
# ============================================================

def detect_positive_zero_crossings(signal, fs):

    indices = np.where(
        (signal[:-1] <= 0)
        & (signal[1:] > 0)
    )[0]

    crossing_times = []

    for index in indices:

        y0 = signal[index]
        y1 = signal[index + 1]

        denominator = y1 - y0

        if denominator == 0:
            continue

        fraction = -y0 / denominator

        crossing_sample = index + fraction

        crossing_times.append(
            crossing_sample / fs
        )

    return np.asarray(
        crossing_times,
        dtype=np.float64
    )


# ============================================================
# CYCLE SEGMENTATION
# ============================================================

def segment_cycles(
    filtered_signal,
    fs,
    nominal_frequency
):

    crossing_times = detect_positive_zero_crossings(
        filtered_signal,
        fs
    )

    if len(crossing_times) < 3:
        raise ValueError(
            "Insufficient zero crossings for cycle analysis."
        )

    durations = np.diff(crossing_times)

    nominal_period = 1.0 / nominal_frequency

    minimum_period = (
        PERIOD_MIN_FACTOR * nominal_period
    )

    maximum_period = (
        PERIOD_MAX_FACTOR * nominal_period
    )

    accepted = []
    rejected = []

    for i, duration in enumerate(durations):

        record = {
            "cycle_index": i,
            "start_time": crossing_times[i],
            "end_time": crossing_times[i + 1],
            "duration": duration,
        }

        if minimum_period <= duration <= maximum_period:
            accepted.append(record)
        else:
            rejected.append(record)

    return crossing_times, accepted, rejected


# ============================================================
# RESAMPLE INDIVIDUAL CYCLE
# ============================================================

def resample_cycle(
    signal,
    start_time,
    end_time,
    fs,
    n_points=256
):

    start_sample = start_time * fs
    end_sample = end_time * fs

    sample_positions = np.arange(
        len(signal),
        dtype=np.float64
    )

    original_positions = np.linspace(
        start_sample,
        end_sample,
        n_points,
        endpoint=False
    )

    return np.interp(
        original_positions,
        sample_positions,
        signal
    )


# ============================================================
# CYCLE MORPHOLOGY
# ============================================================

def calculate_waveform_metrics(waveform):

    waveform = np.asarray(
        waveform,
        dtype=np.float64
    )

    n = len(waveform)

    phase = np.arange(n) / n

    peak_index = int(np.argmax(waveform))
    trough_index = int(np.argmin(waveform))

    peak = float(waveform[peak_index])
    trough = float(waveform[trough_index])

    peak_to_peak = peak - trough

    absolute_peak = abs(peak)
    absolute_trough = abs(trough)

    denominator = absolute_peak + absolute_trough

    if denominator > 0:
        amplitude_asymmetry = (
            absolute_peak - absolute_trough
        ) / denominator
    else:
        amplitude_asymmetry = np.nan

    peak_phase = peak_index / n
    trough_phase = trough_index / n

    rise_fraction = peak_phase
    decay_fraction = 1.0 - peak_phase

    rise_decay_asymmetry = (
        rise_fraction - decay_fraction
    )

    # --------------------------------------------------------
    # Sinusoidal fit
    # --------------------------------------------------------

    design = np.column_stack([
        np.sin(2 * np.pi * phase),
        np.cos(2 * np.pi * phase),
        np.ones(n)
    ])

    coefficients, _, _, _ = np.linalg.lstsq(
        design,
        waveform,
        rcond=None
    )

    fitted = design @ coefficients
    residual = waveform - fitted

    ss_res = np.sum(residual ** 2)

    ss_total = np.sum(
        (waveform - np.mean(waveform)) ** 2
    )

    if ss_total > 0:
        sinusoidal_r2 = 1.0 - ss_res / ss_total
    else:
        sinusoidal_r2 = np.nan

    waveform_rms = np.sqrt(
        np.mean(waveform ** 2)
    )

    residual_rms = np.sqrt(
        np.mean(residual ** 2)
    )

    if waveform_rms > 0:
        normalized_sinusoidal_error = (
            residual_rms / waveform_rms
        )
    else:
        normalized_sinusoidal_error = np.nan

    # --------------------------------------------------------
    # Harmonic distortion
    # --------------------------------------------------------

    centered = waveform - np.mean(waveform)

    spectrum = np.fft.rfft(centered)
    amplitudes = np.abs(spectrum)

    fundamental = amplitudes[1]

    if fundamental > 0:

        upper_harmonic = min(
            MAX_HARMONIC + 1,
            len(amplitudes)
        )

        harmonic_energy = np.sqrt(
            np.sum(
                amplitudes[2:upper_harmonic] ** 2
            )
        )

        harmonic_distortion = (
            harmonic_energy / fundamental
        )

    else:
        harmonic_distortion = np.nan

    return {
        "peak": peak,
        "trough": trough,
        "peak_to_peak": peak_to_peak,
        "amplitude_asymmetry": amplitude_asymmetry,
        "peak_phase": peak_phase,
        "trough_phase": trough_phase,
        "rise_fraction": rise_fraction,
        "decay_fraction": decay_fraction,
        "rise_decay_asymmetry": rise_decay_asymmetry,
        "sinusoidal_r2": sinusoidal_r2,
        "normalized_sinusoidal_error": normalized_sinusoidal_error,
        "harmonic_distortion_ratio": harmonic_distortion,
    }


# ============================================================
# TORT MODULATION INDEX
# ============================================================

def calculate_tort_mi(phase, amplitude, n_bins=18):

    phase = np.asarray(phase)
    amplitude = np.asarray(amplitude)

    if len(phase) != len(amplitude):
        raise ValueError(
            "Phase and amplitude arrays must have equal length."
        )

    if len(phase) == 0:
        return np.nan

    phase_bins = (
        (phase + np.pi)
        / (2 * np.pi)
        * n_bins
    ).astype(int)

    phase_bins = np.clip(
        phase_bins,
        0,
        n_bins - 1
    )

    mean_amplitude = np.zeros(
        n_bins,
        dtype=np.float64
    )

    for i in range(n_bins):

        selected = amplitude[
            phase_bins == i
        ]

        if len(selected) > 0:
            mean_amplitude[i] = np.mean(selected)

    nonempty = mean_amplitude > 0

    if not np.any(nonempty):
        return np.nan

    overall_mean = np.mean(
        mean_amplitude[nonempty]
    )

    mean_amplitude[~nonempty] = overall_mean

    probability = (
        mean_amplitude
        / np.sum(mean_amplitude)
    )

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


# ============================================================
# CYCLE-BALANCED PAC
# ============================================================

def calculate_cycle_balanced_mi(
    amplitude_cycles,
    n_bins=18
):

    if len(amplitude_cycles) == 0:
        return np.nan, np.full(n_bins, np.nan)

    phase_bins = np.floor(
        np.arange(N_CYCLE_POINTS)
        / N_CYCLE_POINTS
        * n_bins
    ).astype(int)

    phase_bin_means = np.zeros(
        n_bins,
        dtype=np.float64
    )

    for bin_index in range(n_bins):

        values = []

        for cycle in amplitude_cycles:

            values.extend(
                cycle[
                    phase_bins == bin_index
                ]
            )

        if len(values) > 0:
            phase_bin_means[bin_index] = np.mean(values)

    if np.sum(phase_bin_means) <= 0:
        return np.nan, phase_bin_means

    probability = (
        phase_bin_means
        / np.sum(phase_bin_means)
    )

    positive = probability > 0

    kl = np.sum(
        probability[positive]
        * np.log(
            probability[positive] * n_bins
        )
    )

    mi = kl / np.log(n_bins)

    return float(mi), phase_bin_means


# ============================================================
# ANALYZE ONE CANDIDATE
# ============================================================

def analyze_candidate(
    data,
    channel_ids,
    channel_locations,
    candidate
):

    channel_id = candidate["channel_id"]
    phase_frequency = candidate["phase_frequency"]
    amplitude_frequency = candidate["amplitude_frequency"]

    channel_index = channel_ids.index(channel_id)
    location = channel_locations[channel_index]

    signal = data[:, channel_index]

    phase_low = phase_frequency - 1.0
    phase_high = phase_frequency + 1.0

    amplitude_low = amplitude_frequency - 5.0
    amplitude_high = amplitude_frequency + 5.0

    print("\n" + "=" * 70)
    print(
        f"Channel {channel_id} | {location} | "
        f"{phase_frequency} Hz / {amplitude_frequency} Hz"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Filter signals
    # --------------------------------------------------------

    phase_filtered = bandpass_filter(
        signal,
        phase_low,
        phase_high,
        FS,
        FILTER_ORDER
    )

    amplitude_filtered = bandpass_filter(
        signal,
        amplitude_low,
        amplitude_high,
        FS,
        FILTER_ORDER
    )

    amplitude_envelope = np.abs(
        hilbert(amplitude_filtered)
    )

    phase_analytic = hilbert(
        phase_filtered
    )

    phase_angle = np.angle(
        phase_analytic
    )

    # --------------------------------------------------------
    # Edge trimming
    # --------------------------------------------------------

    edge_samples = int(
        EDGE_TRIM_SECONDS * FS
    )

    phase_filtered = phase_filtered[
        edge_samples:-edge_samples
    ]

    amplitude_envelope = amplitude_envelope[
        edge_samples:-edge_samples
    ]

    phase_angle = phase_angle[
        edge_samples:-edge_samples
    ]

    # --------------------------------------------------------
    # Segment cycles
    # --------------------------------------------------------

    crossing_times, accepted, rejected = segment_cycles(
        phase_filtered,
        FS,
        phase_frequency
    )

    print("Detected crossings:", len(crossing_times))
    print("Accepted cycles:", len(accepted))
    print("Rejected intervals:", len(rejected))

    if len(accepted) < 20:
        raise ValueError(
            f"Too few accepted cycles for channel {channel_id}."
        )

    cycle_rows = []
    waveform_cycles = []
    amplitude_cycles = []

    # --------------------------------------------------------
    # Analyze each accepted cycle
    # --------------------------------------------------------

    for cycle_number, cycle in enumerate(accepted):

        start = cycle["start_time"]
        end = cycle["end_time"]
        duration = end - start

        waveform = resample_cycle(
            phase_filtered,
            start,
            end,
            FS,
            N_CYCLE_POINTS
        )

        envelope = resample_cycle(
            amplitude_envelope,
            start,
            end,
            FS,
            N_CYCLE_POINTS
        )

        morphology = calculate_waveform_metrics(
            waveform
        )

        mean_hf_amplitude = float(
            np.mean(envelope)
        )

        median_hf_amplitude = float(
            np.median(envelope)
        )

        std_hf_amplitude = float(
            np.std(envelope)
        )

        if mean_hf_amplitude > 0:
            hf_amplitude_cv = (
                std_hf_amplitude / mean_hf_amplitude
            )
        else:
            hf_amplitude_cv = np.nan

        row = {
            "channel_id": channel_id,
            "location": location,
            "status": candidate["status"],
            "phase_frequency": phase_frequency,
            "amplitude_frequency": amplitude_frequency,
            "cycle_index": cycle_number,
            "start_time": start + EDGE_TRIM_SECONDS,
            "end_time": end + EDGE_TRIM_SECONDS,
            "duration": duration,
            "instantaneous_cycle_frequency": 1.0 / duration,
            "mean_hf_amplitude": mean_hf_amplitude,
            "median_hf_amplitude": median_hf_amplitude,
            "std_hf_amplitude": std_hf_amplitude,
            "hf_amplitude_cv": hf_amplitude_cv,
        }

        row.update(morphology)

        cycle_rows.append(row)

        waveform_cycles.append(waveform)
        amplitude_cycles.append(envelope)

    cycle_df = pd.DataFrame(cycle_rows)

    # --------------------------------------------------------
    # Sample-based Tort MI
    # --------------------------------------------------------

    sample_based_mi = calculate_tort_mi(
        phase_angle,
        amplitude_envelope,
        N_PHASE_BINS
    )

    # --------------------------------------------------------
    # Cycle-balanced Tort MI
    # --------------------------------------------------------

    cycle_balanced_mi, phase_profile = (
        calculate_cycle_balanced_mi(
            amplitude_cycles,
            N_PHASE_BINS
        )
    )

    # --------------------------------------------------------
    # Correlation between morphology and HF amplitude
    # --------------------------------------------------------

    correlation_metrics = [
        "duration",
        "instantaneous_cycle_frequency",
        "peak_to_peak",
        "amplitude_asymmetry",
        "rise_decay_asymmetry",
        "sinusoidal_r2",
        "normalized_sinusoidal_error",
        "harmonic_distortion_ratio",
        "hf_amplitude_cv",
    ]

    correlation_rows = []

    for metric in correlation_metrics:

        x = cycle_df[metric].to_numpy(
            dtype=np.float64
        )

        y = cycle_df["mean_hf_amplitude"].to_numpy(
            dtype=np.float64
        )

        valid = np.isfinite(x) & np.isfinite(y)

        if np.sum(valid) < 10:
            rho = np.nan
            p_value = np.nan
        else:
            rho, p_value = spearmanr(
                x[valid],
                y[valid]
            )

        correlation_rows.append({
            "channel_id": channel_id,
            "phase_frequency": phase_frequency,
            "amplitude_frequency": amplitude_frequency,
            "morphology_metric": metric,
            "spearman_rho": rho,
            "p_value_exploratory": p_value,
            "n_cycles": int(np.sum(valid)),
        })

    correlation_df = pd.DataFrame(
        correlation_rows
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    duration_values = cycle_df["duration"]

    summary = {
        "channel_id": channel_id,
        "location": location,
        "status": candidate["status"],
        "phase_frequency": phase_frequency,
        "amplitude_frequency": amplitude_frequency,
        "detected_crossings": len(crossing_times),
        "accepted_cycles": len(accepted),
        "rejected_intervals": len(rejected),
        "acceptance_percentage": (
            100.0 * len(accepted)
            / max(len(accepted) + len(rejected), 1)
        ),
        "mean_cycle_duration": duration_values.mean(),
        "median_cycle_duration": duration_values.median(),
        "cv_cycle_duration": (
            duration_values.std(ddof=1)
            / duration_values.mean()
        ),
        "mean_cycle_frequency": (
            1.0 / duration_values.mean()
        ),
        "sample_based_Tort_MI": sample_based_mi,
        "cycle_balanced_Tort_MI": cycle_balanced_mi,
        "mean_hf_amplitude": cycle_df[
            "mean_hf_amplitude"
        ].mean(),
        "mean_peak_to_peak": cycle_df[
            "peak_to_peak"
        ].mean(),
        "mean_amplitude_asymmetry": cycle_df[
            "amplitude_asymmetry"
        ].mean(),
        "mean_rise_decay_asymmetry": cycle_df[
            "rise_decay_asymmetry"
        ].mean(),
        "mean_sinusoidal_R2": cycle_df[
            "sinusoidal_r2"
        ].mean(),
        "mean_normalized_sinusoidal_error": cycle_df[
            "normalized_sinusoidal_error"
        ].mean(),
        "mean_harmonic_distortion_ratio": cycle_df[
            "harmonic_distortion_ratio"
        ].mean(),
    }

    summary_df = pd.DataFrame([summary])

    print("\nCycle-level summary:")

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.7f}"
        )
    )

    print("\nMorphology-amplitude correlations:")

    print(
        correlation_df[
            [
                "morphology_metric",
                "spearman_rho",
                "p_value_exploratory",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}"
        )
    )

    # --------------------------------------------------------
    # Save individual cycle data
    # --------------------------------------------------------

    candidate_suffix = (
        f"channel_{channel_id}_"
        f"{int(phase_frequency)}Hz_"
        f"{int(amplitude_frequency)}Hz"
    )

    cycle_path = (
        RESULTS_DIR
        / f"pac_cycle_data_{candidate_suffix}.csv"
    )

    cycle_df.to_csv(
        cycle_path,
        index=False
    )

    print("\nSaved:", cycle_path)

    correlation_path = (
        RESULTS_DIR
        / f"pac_cycle_correlations_{candidate_suffix}.csv"
    )

    correlation_df.to_csv(
        correlation_path,
        index=False
    )

    # --------------------------------------------------------
    # Save mean cycle profiles
    # --------------------------------------------------------

    mean_waveform = np.mean(
        np.vstack(waveform_cycles),
        axis=0
    )

    mean_envelope = np.mean(
        np.vstack(amplitude_cycles),
        axis=0
    )

    phase_axis = (
        np.arange(N_CYCLE_POINTS)
        / N_CYCLE_POINTS
    )

    np.savez_compressed(
        RESULTS_DIR
        / f"pac_cycle_profiles_{candidate_suffix}.npz",
        mean_waveform=mean_waveform,
        mean_hf_envelope=mean_envelope,
        phase_profile=phase_profile,
        phase_axis=phase_axis,
        cycle_count=len(accepted),
        sample_based_MI=sample_based_mi,
        cycle_balanced_MI=cycle_balanced_mi,
    )

    # --------------------------------------------------------
    # FIGURE 1: Mean waveform and HF envelope
    # --------------------------------------------------------

    fig, ax1 = plt.subplots(figsize=(11, 5))

    ax1.plot(
        phase_axis,
        mean_waveform,
        label="Mean phase-filtered waveform"
    )

    ax1.set_xlabel("Normalized cycle phase")
    ax1.set_ylabel("LFP amplitude (µV)")

    ax1.set_title(
        f"Mean cycle waveform | Channel {channel_id}"
    )

    ax2 = ax1.twinx()

    ax2.plot(
        phase_axis,
        mean_envelope,
        linestyle="--",
        label="Mean high-frequency envelope"
    )

    ax2.set_ylabel("High-frequency amplitude (µV)")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / f"pac_cycle_mean_waveform_{candidate_suffix}.png",
        dpi=300
    )

    plt.close(fig)

    # --------------------------------------------------------
    # FIGURE 2: Cycle duration distribution
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        cycle_df["duration"],
        bins=35
    )

    ax.axvline(
        cycle_df["duration"].median(),
        linestyle="--",
        label="Median duration"
    )

    ax.set_xlabel("Cycle duration (s)")
    ax.set_ylabel("Number of cycles")

    ax.set_title(
        f"Cycle duration distribution | Channel {channel_id}"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / f"pac_cycle_duration_distribution_{candidate_suffix}.png",
        dpi=300
    )

    plt.close(fig)

    # --------------------------------------------------------
    # FIGURE 3: Sinusoidal fit quality
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        cycle_df["sinusoidal_r2"],
        cycle_df["mean_hf_amplitude"],
        alpha=0.5
    )

    ax.set_xlabel("Sinusoidal fit R²")
    ax.set_ylabel("Mean high-frequency amplitude (µV)")

    ax.set_title(
        f"Waveform sinusoidality vs HF amplitude | "
        f"Channel {channel_id}"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / f"pac_cycle_sinusoidality_{candidate_suffix}.png",
        dpi=300
    )

    plt.close(fig)

    # --------------------------------------------------------
    # FIGURE 4: Phase-resolved HF amplitude
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        np.arange(N_PHASE_BINS),
        phase_profile,
        marker="o"
    )

    ax.set_xlabel("Phase bin")
    ax.set_ylabel("Mean high-frequency amplitude (µV)")

    ax.set_title(
        f"Cycle-balanced phase-amplitude profile | "
        f"Channel {channel_id}"
    )

    ax.set_xticks(
        np.arange(N_PHASE_BINS)
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / f"pac_cycle_phase_amplitude_profile_{candidate_suffix}.png",
        dpi=300
    )

    plt.close(fig)

    print("Figures saved.")

    return cycle_df, summary_df, correlation_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("PAC CYCLE-BY-CYCLE MORPHOLOGY ANALYSIS")
    print("=" * 75)

    print("\nConfiguration:")
    print("Sampling frequency:", FS)
    print("Edge trimming:", EDGE_TRIM_SECONDS)
    print("Phase bins:", N_PHASE_BINS)
    print("Cycle points:", N_CYCLE_POINTS)

    print(
        "Cycle duration acceptance:",
        PERIOD_MIN_FACTOR,
        "to",
        PERIOD_MAX_FACTOR,
        "of nominal period"
    )

    data, channel_ids, channel_locations = load_lfp_data()

    all_cycle_data = []
    all_summaries = []
    all_correlations = []

    for candidate in CANDIDATES:

        (
            cycle_df,
            summary_df,
            correlation_df
        ) = analyze_candidate(
            data,
            channel_ids,
            channel_locations,
            candidate
        )

        all_cycle_data.append(cycle_df)
        all_summaries.append(summary_df)
        all_correlations.append(correlation_df)

    # --------------------------------------------------------
    # Combine results
    # --------------------------------------------------------

    combined_cycles = pd.concat(
        all_cycle_data,
        ignore_index=True
    )

    combined_summary = pd.concat(
        all_summaries,
        ignore_index=True
    )

    combined_correlations = pd.concat(
        all_correlations,
        ignore_index=True
    )

    # --------------------------------------------------------
    # Save combined CSV files
    # --------------------------------------------------------

    combined_cycles.to_csv(
        RESULTS_DIR / "pac_cycle_by_cycle_all.csv",
        index=False
    )

    combined_summary.to_csv(
        RESULTS_DIR / "pac_cycle_by_cycle_summary.csv",
        index=False
    )

    combined_correlations.to_csv(
        RESULTS_DIR / "pac_cycle_morphology_correlations.csv",
        index=False
    )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("PAC CYCLE-BY-CYCLE ANALYSIS COMPLETED")
    print("=" * 75)

    print("\nFINAL SUMMARY:")

    print(
        combined_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.7f}"
        )
    )

    print("\nOUTPUT FILES:")
    print(
        RESULTS_DIR
        / "pac_cycle_by_cycle_all.csv"
    )
    print(
        RESULTS_DIR
        / "pac_cycle_by_cycle_summary.csv"
    )
    print(
        RESULTS_DIR
        / "pac_cycle_morphology_correlations.csv"
    )

    print("\nFIGURES:")
    print(FIGURES_DIR)


if __name__ == "__main__":

    warnings.filterwarnings(
        "default",
        category=RuntimeWarning
    )

    main()
