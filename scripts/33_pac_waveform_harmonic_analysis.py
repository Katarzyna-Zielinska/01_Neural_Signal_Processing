
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert
from pynwb import NWBHDF5IO


# ============================================================
# 1. CONFIGURATION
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

FS = 1249.9986642329602

FILTER_ORDER = 4

PHASE_BANDWIDTH = 2.0
AMPLITUDE_BANDWIDTH = 10.0

N_PHASE_BINS = 18
N_CYCLE_POINTS = 256

EDGE_TRIM_SECONDS = 4.0
AMPLITUDE_THRESHOLD_PERCENTILE = 20

MIN_CYCLE_PERIOD_FACTOR = 0.50
MAX_CYCLE_PERIOD_FACTOR = 1.50

MIN_CYCLES_FOR_INTERPRETATION = 100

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
# 2. LOAD NWB DATA
# ============================================================

def load_lfp():

    print("Loading NWB file...")

    with NWBHDF5IO(str(NWB_PATH), "r") as io:

        nwb = io.read()

        lfp = nwb.acquisition["probe_1_lfp"]

        series = lfp.electrical_series[
            "probe_1_lfp_window"
        ]

        data = np.asarray(
            series.data[:],
            dtype=np.float64,
        )

        electrode_table = series.electrodes.table

        region_indices = np.asarray(
            series.electrodes.data[:],
            dtype=int,
        )

        all_electrode_ids = np.asarray(
            electrode_table.id[:],
            dtype=int,
        )

        channel_ids = all_electrode_ids[
            region_indices
        ]

        electrode_df = electrode_table.to_dataframe()

        electrode_locations = []

        for row_index in region_indices:

            row = electrode_df.iloc[int(row_index)]

            if "location" in electrode_df.columns:
                location = str(row["location"])
            else:
                location = "unknown"

            electrode_locations.append(location)

    # Convert volts to microvolts.
    data *= 1e6

    if data.ndim != 2:
        raise ValueError(
            f"Expected 2D LFP data, got {data.shape}"
        )

    if data.shape[1] != len(channel_ids):
        raise ValueError(
            "Signal/electrode mapping mismatch."
        )

    if len(np.unique(channel_ids)) != len(channel_ids):
        raise ValueError(
            "Duplicate electrode IDs detected."
        )

    if not np.all(np.isfinite(data)):
        raise ValueError(
            "LFP data contain NaN or Inf values."
        )

    print("Data shape:", data.shape)
    print("Channel IDs:", channel_ids.tolist())
    print("Locations:", electrode_locations)

    return data, channel_ids, electrode_locations


# ============================================================
# 3. BANDPASS FILTER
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
# 4. TORT MODULATION INDEX
# ============================================================

def calculate_tort_mi(
    phase,
    amplitude,
    n_bins=18,
):

    phase_mod = np.mod(
        phase,
        2.0 * np.pi,
    )

    bin_indices = np.floor(
        phase_mod
        / (2.0 * np.pi)
        * n_bins
    ).astype(int)

    bin_indices = np.clip(
        bin_indices,
        0,
        n_bins - 1,
    )

    mean_amplitude = np.zeros(
        n_bins,
        dtype=float,
    )

    for bin_id in range(n_bins):

        selected = amplitude[
            bin_indices == bin_id
        ]

        if len(selected) > 0:

            mean_amplitude[bin_id] = np.mean(
                selected
            )

    total = np.sum(mean_amplitude)

    if total <= 0:
        return np.nan, mean_amplitude

    probabilities = (
        mean_amplitude / total
    )

    positive = probabilities > 0

    entropy = -np.sum(
        probabilities[positive]
        * np.log(probabilities[positive])
    )

    mi = (
        np.log(n_bins) - entropy
    ) / np.log(n_bins)

    return float(mi), mean_amplitude


# ============================================================
# 5. POSITIVE-GOING ZERO CROSSINGS
# ============================================================

def detect_positive_zero_crossings(signal):

    """
    Detect positive-going zero crossings.

    A crossing occurs when:

        signal[i] <= 0
        signal[i + 1] > 0

    The crossing position is estimated by linear
    interpolation between adjacent samples.
    """

    indices = np.where(
        (signal[:-1] <= 0)
        & (signal[1:] > 0)
    )[0]

    if len(indices) == 0:

        return np.array(
            [],
            dtype=float,
        )

    left_values = signal[indices]
    right_values = signal[indices + 1]

    denominator = (
        right_values - left_values
    )

    valid = denominator > 0

    indices = indices[valid]
    left_values = left_values[valid]
    denominator = denominator[valid]

    fractions = (
        -left_values / denominator
    )

    positions = (
        indices + fractions
    )

    return positions.astype(float)


# ============================================================
# 6. VALID CYCLE DETECTION
# ============================================================

def detect_valid_cycles(
    phase_signal,
    expected_frequency,
    fs,
):

    crossings = detect_positive_zero_crossings(
        phase_signal
    )

    if len(crossings) < 2:

        return {
            "crossings": crossings,
            "all_periods": np.array([]),
            "valid_periods": np.array([]),
            "valid_mask": np.array([], dtype=bool),
            "valid_crossings": np.array([]),
            "accepted": 0,
            "rejected": 0,
        }

    # Duration of each consecutive cycle.
    all_periods = (
        np.diff(crossings) / fs
    )

    expected_period = (
        1.0 / expected_frequency
    )

    min_period = (
        MIN_CYCLE_PERIOD_FACTOR
        * expected_period
    )

    max_period = (
        MAX_CYCLE_PERIOD_FACTOR
        * expected_period
    )

    # One consistent acceptance mask is used
    # throughout the remaining analysis.
    valid_mask = (
        (all_periods >= min_period)
        & (all_periods <= max_period)
    )

    valid_periods = all_periods[
        valid_mask
    ]

    valid_crossings = []

    for i, is_valid in enumerate(valid_mask):

        if is_valid:

            valid_crossings.append(
                crossings[i]
            )

            valid_crossings.append(
                crossings[i + 1]
            )

    valid_crossings = np.unique(
        np.asarray(
            valid_crossings,
            dtype=float,
        )
    )

    return {
        "crossings": crossings,
        "all_periods": all_periods,
        "valid_periods": valid_periods,
        "valid_mask": valid_mask,
        "valid_crossings": valid_crossings,
        "accepted": int(np.sum(valid_mask)),
        "rejected": int(np.sum(~valid_mask)),
    }


# ============================================================
# 7. RESAMPLE ACCEPTED CYCLES
# ============================================================

def resample_valid_cycles(
    data,
    crossing_data,
    fs,
):

    """
    Resample accepted cycles to a common phase axis.

    The exact valid_mask produced by detect_valid_cycles()
    is reused here. No second period test is performed.
    """

    cycles = []

    sample_axis = np.arange(
        len(data),
        dtype=float,
    )

    crossings = crossing_data["crossings"]

    valid_mask = crossing_data["valid_mask"]

    if len(valid_mask) != len(crossings) - 1:

        raise ValueError(
            "Mismatch between crossings and valid cycle mask."
        )

    for i, is_valid in enumerate(valid_mask):

        if not is_valid:
            continue

        start = crossings[i]
        end = crossings[i + 1]

        if end <= start:
            continue

        positions = np.linspace(
            start,
            end,
            N_CYCLE_POINTS,
            endpoint=False,
        )

        cycle = np.interp(
            positions,
            sample_axis,
            data,
        )

        cycles.append(cycle)

    if not cycles:

        return np.empty(
            (0, N_CYCLE_POINTS),
            dtype=float,
        )

    return np.asarray(
        cycles,
        dtype=float,
    )


# ============================================================
# 8. WAVEFORM METRICS
# ============================================================

def calculate_waveform_metrics(waveform):

    if not np.all(np.isfinite(waveform)):
        return {}

    peak_index = int(
        np.argmax(waveform)
    )

    trough_index = int(
        np.argmin(waveform)
    )

    peak = float(
        np.max(waveform)
    )

    trough = float(
        np.min(waveform)
    )

    peak_to_peak = (
        peak - trough
    )

    if peak_to_peak <= 0:
        return {}

    amplitude_asymmetry = (
        peak - abs(trough)
    ) / peak_to_peak

    peak_phase = (
        peak_index / N_CYCLE_POINTS
    )

    trough_phase = (
        trough_index / N_CYCLE_POINTS
    )

    rise_fraction = (
        (peak_index - trough_index)
        % N_CYCLE_POINTS
    ) / N_CYCLE_POINTS

    decay_fraction = (
        1.0 - rise_fraction
    )

    return {
        "peak_to_peak": peak_to_peak,
        "peak_value": peak,
        "trough_value": trough,
        "amplitude_asymmetry": amplitude_asymmetry,
        "peak_phase": peak_phase,
        "trough_phase": trough_phase,
        "rise_fraction": rise_fraction,
        "decay_fraction": decay_fraction,
        "rise_decay_asymmetry": (
            rise_fraction - decay_fraction
        ),
    }


# ============================================================
# 9. CYCLE DURATION STATISTICS
# ============================================================

def calculate_cycle_statistics(
    cycle_data,
):

    periods = cycle_data["valid_periods"]

    if len(periods) == 0:

        return {
            "mean_cycle_duration": np.nan,
            "median_cycle_duration": np.nan,
            "std_cycle_duration": np.nan,
            "cv_cycle_duration": np.nan,
            "mean_cycle_frequency": np.nan,
            "min_cycle_duration": np.nan,
            "max_cycle_duration": np.nan,
        }

    mean_period = float(
        np.mean(periods)
    )

    median_period = float(
        np.median(periods)
    )

    std_period = (
        float(np.std(periods, ddof=1))
        if len(periods) > 1
        else np.nan
    )

    cv = (
        std_period / mean_period
        if mean_period > 0 and np.isfinite(std_period)
        else np.nan
    )

    return {
        "mean_cycle_duration": mean_period,
        "median_cycle_duration": median_period,
        "std_cycle_duration": std_period,
        "cv_cycle_duration": cv,
        "mean_cycle_frequency": (
            1.0 / mean_period
        ),
        "min_cycle_duration": float(
            np.min(periods)
        ),
        "max_cycle_duration": float(
            np.max(periods)
        ),
    }


# ============================================================
# 10. HARMONIC ANALYSIS
# ============================================================

def calculate_harmonics(
    waveform,
    phase_frequency,
):

    centered = (
        waveform - np.mean(waveform)
    )

    spectrum = np.fft.rfft(
        centered
    )

    amplitudes = (
        2.0 * np.abs(spectrum)
        / len(centered)
    )

    fundamental = amplitudes[1]

    if fundamental <= 0:
        fundamental = np.nan

    rows = []

    max_harmonic = min(
        31,
        len(amplitudes),
    )

    for harmonic in range(
        1,
        max_harmonic,
    ):

        ratio = (
            amplitudes[harmonic] / fundamental
            if np.isfinite(fundamental)
            else np.nan
        )

        rows.append({
            "harmonic_number": harmonic,
            "frequency_Hz": (
                harmonic * phase_frequency
            ),
            "harmonic_amplitude": float(
                amplitudes[harmonic]
            ),
            "amplitude_ratio_to_fundamental": float(
                ratio
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 11. WAVEFORM PLOT
# ============================================================

def save_waveform_plot(
    candidate,
    phase_waveform,
    raw_waveform,
):

    phase_axis = np.linspace(
        0,
        1,
        N_CYCLE_POINTS,
        endpoint=False,
    )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 8),
    )

    axes[0].plot(
        phase_axis,
        phase_waveform,
    )

    axes[0].set_title(
        "Phase-filtered cycle average"
    )

    axes[0].set_xlabel(
        "Normalized cycle"
    )

    axes[0].set_ylabel(
        "Amplitude (µV)"
    )

    axes[0].grid(
        alpha=0.3
    )

    axes[1].plot(
        phase_axis,
        raw_waveform,
    )

    axes[1].set_title(
        "Raw LFP cycle average"
    )

    axes[1].set_xlabel(
        "Normalized cycle"
    )

    axes[1].set_ylabel(
        "Amplitude (µV)"
    )

    axes[1].grid(
        alpha=0.3
    )

    fig.suptitle(
        f"Channel {candidate['channel_id']} | "
        f"{candidate['phase_frequency']} Hz / "
        f"{candidate['amplitude_frequency']} Hz"
    )

    fig.tight_layout()

    path = (
        FIGURES_DIR
        / f"pac_waveform_channel_{candidate['channel_id']}_"
          f"{int(candidate['phase_frequency'])}Hz_"
          f"{int(candidate['amplitude_frequency'])}Hz.png"
    )

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path)


# ============================================================
# 12. HARMONIC PLOT
# ============================================================

def save_harmonic_plot(
    candidate,
    harmonic_df,
    target_harmonic,
):

    fig, ax = plt.subplots(
        figsize=(11, 5),
    )

    ax.stem(
        harmonic_df["harmonic_number"],
        harmonic_df["amplitude_ratio_to_fundamental"],
    )

    ax.axvline(
        target_harmonic,
        linestyle="--",
        label=f"Target harmonic: {target_harmonic}",
    )

    ax.set_title(
        f"Harmonic spectrum | Channel {candidate['channel_id']}"
    )

    ax.set_xlabel(
        "Harmonic number"
    )

    ax.set_ylabel(
        "Amplitude / fundamental"
    )

    ax.legend()

    ax.grid(
        alpha=0.3
    )

    fig.tight_layout()

    path = (
        FIGURES_DIR
        / f"pac_harmonics_channel_{candidate['channel_id']}_"
          f"{int(candidate['phase_frequency'])}Hz_"
          f"{int(candidate['amplitude_frequency'])}Hz.png"
    )

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path)


# ============================================================
# 13. PHASE PROFILE PLOT
# ============================================================

def save_phase_profile_plot(
    candidate,
    profile,
):

    centers = (
        np.arange(N_PHASE_BINS) + 0.5
    ) * 360.0 / N_PHASE_BINS

    fig, ax = plt.subplots(
        figsize=(9, 5),
    )

    ax.plot(
        centers,
        profile,
        marker="o",
    )

    ax.set_title(
        f"Amplitude across phase | Channel {candidate['channel_id']}"
    )

    ax.set_xlabel(
        "Phase (degrees)"
    )

    ax.set_ylabel(
        "Mean amplitude (µV)"
    )

    ax.set_xticks(
        np.arange(0, 361, 45)
    )

    ax.grid(
        alpha=0.3
    )

    fig.tight_layout()

    path = (
        FIGURES_DIR
        / f"pac_phase_profile_channel_{candidate['channel_id']}_"
          f"{int(candidate['phase_frequency'])}Hz_"
          f"{int(candidate['amplitude_frequency'])}Hz.png"
    )

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path)


# ============================================================
# 14. CYCLE DURATION PLOT
# ============================================================

def save_cycle_duration_plot(
    candidate,
    cycle_data,
):

    periods = (
        cycle_data["valid_periods"]
    )

    fig, ax = plt.subplots(
        figsize=(9, 5),
    )

    if len(periods) > 0:

        ax.hist(
            periods * 1000.0,
            bins=30,
        )

    ax.set_title(
        f"Cycle duration distribution | "
        f"Channel {candidate['channel_id']}"
    )

    ax.set_xlabel(
        "Cycle duration (ms)"
    )

    ax.set_ylabel(
        "Number of cycles"
    )

    ax.grid(
        alpha=0.3
    )

    fig.tight_layout()

    path = (
        FIGURES_DIR
        / f"pac_cycle_duration_channel_{candidate['channel_id']}_"
          f"{int(candidate['phase_frequency'])}Hz_"
          f"{int(candidate['amplitude_frequency'])}Hz.png"
    )

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path)


# ============================================================
# 15. MAIN ANALYSIS
# ============================================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data, channel_ids, locations = load_lfp()

    print("Sampling frequency:", FS)

    print(
        "Duration:",
        len(data) / FS,
        "seconds",
    )

    edge_samples = int(
        EDGE_TRIM_SECONDS * FS
    )

    if len(data) <= 2 * edge_samples:
        raise ValueError(
            "Signal is too short for the selected edge trimming."
        )

    summary_rows = []
    harmonic_rows = []
    profile_rows = []

    for candidate in CANDIDATES:

        channel_id = candidate["channel_id"]

        phase_frequency = candidate["phase_frequency"]

        amplitude_frequency = candidate["amplitude_frequency"]

        print("\n" + "=" * 75)

        print(
            f"Channel {channel_id} | "
            f"{candidate['location']} | "
            f"phase {phase_frequency} Hz | "
            f"amplitude {amplitude_frequency} Hz"
        )

        print("=" * 75)

        matches = np.where(
            channel_ids == channel_id
        )[0]

        if len(matches) != 1:

            raise ValueError(
                f"Channel {channel_id} not found uniquely. "
                f"Available IDs: {channel_ids.tolist()}"
            )

        channel_index = int(
            matches[0]
        )

        signal = data[:, channel_index]

        # ----------------------------------------------------
        # Phase and amplitude filtering
        # ----------------------------------------------------

        phase_signal = bandpass_filter(
            signal,
            phase_frequency - PHASE_BANDWIDTH / 2.0,
            phase_frequency + PHASE_BANDWIDTH / 2.0,
            FS,
            FILTER_ORDER,
        )

        amplitude_signal = bandpass_filter(
            signal,
            amplitude_frequency - AMPLITUDE_BANDWIDTH / 2.0,
            amplitude_frequency + AMPLITUDE_BANDWIDTH / 2.0,
            FS,
            FILTER_ORDER,
        )

        # ----------------------------------------------------
        # Hilbert transform
        # ----------------------------------------------------

        phase = np.angle(
            hilbert(phase_signal)
        )

        amplitude_envelope = np.abs(
            hilbert(amplitude_signal)
        )

        # ----------------------------------------------------
        # Edge trimming
        # ----------------------------------------------------

        phase = phase[
            edge_samples:-edge_samples
        ]

        amplitude_envelope = amplitude_envelope[
            edge_samples:-edge_samples
        ]

        phase_signal = phase_signal[
            edge_samples:-edge_samples
        ]

        raw_signal = signal[
            edge_samples:-edge_samples
        ]

        # ----------------------------------------------------
        # PAC calculation
        # ----------------------------------------------------

        threshold = np.percentile(
            amplitude_envelope,
            AMPLITUDE_THRESHOLD_PERCENTILE,
        )

        valid_amplitude = (
            amplitude_envelope >= threshold
        )

        pac_mi, phase_profile = calculate_tort_mi(
            phase[valid_amplitude],
            amplitude_envelope[valid_amplitude],
            N_PHASE_BINS,
        )

        # ----------------------------------------------------
        # Cycle detection
        # ----------------------------------------------------

        cycle_data = detect_valid_cycles(
            phase_signal,
            phase_frequency,
            FS,
        )

        accepted = cycle_data["accepted"]
        rejected = cycle_data["rejected"]

        total_detected = len(
            cycle_data["all_periods"]
        )

        print(
            "Detected crossings:",
            len(cycle_data["crossings"]),
        )

        print(
            "Candidate cycles:",
            total_detected,
        )

        print(
            "Accepted cycles:",
            accepted,
        )

        print(
            "Rejected cycles:",
            rejected,
        )

        # ----------------------------------------------------
        # Resample accepted cycles
        # ----------------------------------------------------

        raw_cycles = resample_valid_cycles(
            raw_signal,
            cycle_data,
            FS,
        )

        phase_cycles = resample_valid_cycles(
            phase_signal,
            cycle_data,
            FS,
        )

        if len(raw_cycles) == 0:

            print(
                "WARNING: No valid cycles after resampling. "
                "Skipping candidate."
            )

            continue

        if len(raw_cycles) != len(phase_cycles):

            raise RuntimeError(
                "Raw and phase-filtered cycle counts differ."
            )

        if len(raw_cycles) != accepted:

            raise RuntimeError(
                "Resampled cycle count differs from accepted cycle count."
            )

        # ----------------------------------------------------
        # Cycle duration statistics
        # ----------------------------------------------------

        cycle_statistics = calculate_cycle_statistics(
            cycle_data
        )

        print(
            "Mean cycle duration:",
            cycle_statistics["mean_cycle_duration"],
            "seconds",
        )

        print(
            "Median cycle duration:",
            cycle_statistics["median_cycle_duration"],
            "seconds",
        )

        print(
            "Cycle duration CV:",
            cycle_statistics["cv_cycle_duration"],
        )

        print(
            "Mean cycle frequency:",
            cycle_statistics["mean_cycle_frequency"],
            "Hz",
        )

        print(
            "Minimum cycle duration:",
            cycle_statistics["min_cycle_duration"],
            "seconds",
        )

        print(
            "Maximum cycle duration:",
            cycle_statistics["max_cycle_duration"],
            "seconds",
        )

        if len(raw_cycles) < MIN_CYCLES_FOR_INTERPRETATION:

            print(
                "WARNING: Fewer than "
                f"{MIN_CYCLES_FOR_INTERPRETATION} accepted cycles."
            )

        # ----------------------------------------------------
        # Average waveforms
        # ----------------------------------------------------

        mean_raw_waveform = np.mean(
            raw_cycles,
            axis=0,
        )

        mean_phase_waveform = np.mean(
            phase_cycles,
            axis=0,
        )

        # ----------------------------------------------------
        # Waveform metrics
        # ----------------------------------------------------

        waveform_metrics = calculate_waveform_metrics(
            mean_raw_waveform
        )

        # ----------------------------------------------------
        # Harmonic analysis
        # ----------------------------------------------------

        harmonic_df = calculate_harmonics(
            mean_raw_waveform,
            phase_frequency,
        )

        harmonic_df["channel_id"] = channel_id
        harmonic_df["location"] = locations[channel_index]
        harmonic_df["status"] = candidate["status"]
        harmonic_df["phase_frequency"] = phase_frequency
        harmonic_df["amplitude_frequency"] = amplitude_frequency

        target_harmonic = int(
            round(
                amplitude_frequency / phase_frequency
            )
        )

        target_harmonic_frequency = (
            target_harmonic * phase_frequency
        )

        target_row = harmonic_df[
            harmonic_df["harmonic_number"]
            == target_harmonic
        ]

        if len(target_row) == 1:

            target_ratio = float(
                target_row[
                    "amplitude_ratio_to_fundamental"
                ].iloc[0]
            )

        else:

            target_ratio = np.nan

        # ----------------------------------------------------
        # Phase profile table
        # ----------------------------------------------------

        for bin_id, mean_amp in enumerate(phase_profile):

            profile_rows.append({
                "channel_id": channel_id,
                "location": locations[channel_index],
                "status": candidate["status"],
                "phase_frequency": phase_frequency,
                "amplitude_frequency": amplitude_frequency,
                "phase_bin": bin_id,
                "phase_bin_center_degrees": (
                    bin_id + 0.5
                ) * 360.0 / N_PHASE_BINS,
                "mean_amplitude": mean_amp,
            })

        # ----------------------------------------------------
        # Summary table
        # ----------------------------------------------------

        summary = {
            "channel_id": channel_id,
            "location": locations[channel_index],
            "status": candidate["status"],
            "phase_frequency": phase_frequency,
            "amplitude_frequency": amplitude_frequency,
            "pac_MI_recomputed": pac_mi,
            "detected_crossings": len(
                cycle_data["crossings"]
            ),
            "candidate_cycles": total_detected,
            "accepted_cycles": accepted,
            "rejected_cycles": rejected,
            "acceptance_percentage": (
                100.0 * accepted / total_detected
                if total_detected > 0
                else np.nan
            ),
            "resampled_cycles": len(raw_cycles),
            "target_harmonic_number": target_harmonic,
            "target_harmonic_frequency": target_harmonic_frequency,
            "distance_to_target_frequency": abs(
                target_harmonic_frequency - amplitude_frequency
            ),
            "target_harmonic_ratio": target_ratio,
        }

        summary.update(
            cycle_statistics
        )

        summary.update(
            waveform_metrics
        )

        summary_rows.append(
            summary
        )

        harmonic_rows.append(
            harmonic_df
        )

        # ----------------------------------------------------
        # Figures
        # ----------------------------------------------------

        save_waveform_plot(
            candidate,
            mean_phase_waveform,
            mean_raw_waveform,
        )

        save_harmonic_plot(
            candidate,
            harmonic_df,
            target_harmonic,
        )

        save_phase_profile_plot(
            candidate,
            phase_profile,
        )

        save_cycle_duration_plot(
            candidate,
            cycle_data,
        )

        # ----------------------------------------------------
        # Console summary
        # ----------------------------------------------------

        print("PAC MI:", pac_mi)

        print(
            "Target harmonic:",
            target_harmonic,
        )

        print(
            "Target harmonic frequency:",
            target_harmonic_frequency,
            "Hz",
        )

        print(
            "Target harmonic ratio:",
            target_ratio,
        )

        print(
            "Waveform asymmetry:",
            waveform_metrics.get(
                "amplitude_asymmetry",
                np.nan,
            ),
        )

        print(
            "Accepted/resampled cycles:",
            len(raw_cycles),
        )

    # ========================================================
    # 16. SAVE RESULTS
    # ========================================================

    if not summary_rows:

        raise RuntimeError(
            "No candidate produced valid analysis results."
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    harmonics_df = pd.concat(
        harmonic_rows,
        ignore_index=True,
    )

    profiles_df = pd.DataFrame(
        profile_rows
    )

    summary_path = (
        RESULTS_DIR
        / "pac_waveform_harmonic_summary.csv"
    )

    harmonics_path = (
        RESULTS_DIR
        / "pac_waveform_harmonics.csv"
    )

    profiles_path = (
        RESULTS_DIR
        / "pac_waveform_phase_profiles.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    harmonics_df.to_csv(
        harmonics_path,
        index=False,
    )

    profiles_df.to_csv(
        profiles_path,
        index=False,
    )

    # ========================================================
    # 17. FINAL REPORT
    # ========================================================

    print("\n" + "=" * 75)

    print(
        "PAC WAVEFORM AND HARMONIC ANALYSIS COMPLETED"
    )

    print("=" * 75)

    print("\nSUMMARY:")

    print(
        summary_df.to_string(
            index=False
        )
    )

    print("\nFILES:")

    print(summary_path)
    print(harmonics_path)
    print(profiles_path)

    print("\nFIGURES:")

    print(FIGURES_DIR)


if __name__ == "__main__":

    main()
  
