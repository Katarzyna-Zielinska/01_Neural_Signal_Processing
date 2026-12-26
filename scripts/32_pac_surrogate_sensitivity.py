
#!/usr/bin/env python3
"""
32_pac_surrogate_sensitivity.py

Sensitivity analysis of PAC surrogate testing.

Configurations:
    Minimum circular shifts: 1, 2, 5, 10 seconds
    Nested surrogate counts: 500, 2000, 5000

Method:
    Tort Modulation Index
    Circular shifts of amplitude envelopes
    Empirical one-sided p-values
    Benjamini-Hochberg FDR correction

Outputs:
    results/pac_sensitivity_results.csv
    results/pac_sensitivity_summary.csv
    results/pac_sensitivity_observed.npz
    results/figures/pac_sensitivity_significance.png
    results/figures/pac_sensitivity_qvalues.png
    results/figures/pac_sensitivity_min_pvalues.png
"""

from pathlib import Path
import time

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
    / "data/raw/DANDI_000253/dandi000253_excerpt.nwb"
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
    "VISpm6b", "VISpm6a", "VISpm5", "VISpm5",
    "VISpm5", "VISpm4", "VISpm2/3", "VISpm2/3",
    "VISpm2/3", "VISpm1"
])

PHASE_FREQUENCIES = np.array(
    [4, 6, 8, 10, 12], dtype=float
)

AMPLITUDE_FREQUENCIES = np.arange(
    30, 151, 10, dtype=float
)

PHASE_BANDWIDTH = 2.0
AMPLITUDE_BANDWIDTH = 10.0

FILTER_ORDER = 4
N_PHASE_BINS = 18
EDGE_TRIM_SECONDS = 4.0
DOWNSAMPLE_FACTOR = 5

MIN_SHIFTS_SECONDS = [1, 2, 5, 10]
SURROGATE_COUNTS = [500, 2000, 5000]

MAX_SURROGATES = max(SURROGATE_COUNTS)

FDR_ALPHA = 0.05
RANDOM_SEED = 20261225

PROGRESS_INTERVAL = 500


# ============================================================
# FILTERING
# ============================================================

def bandpass_filter(data, low, high):

    sos = butter(
        FILTER_ORDER,
        [low, high],
        btype="bandpass",
        fs=FS,
        output="sos"
    )

    return sosfiltfilt(sos, data)


# ============================================================
# TORT MI
# ============================================================

def phase_to_bins(phase):

    bins = np.floor(
        (phase + np.pi)
        / (2 * np.pi)
        * N_PHASE_BINS
    ).astype(np.int32)

    return np.clip(
        bins, 0, N_PHASE_BINS - 1
    )


def calculate_mi(bins, amplitude):

    valid = (
        np.isfinite(amplitude)
        & np.isfinite(bins)
    )

    bins = bins[valid]
    amplitude = amplitude[valid]

    if len(bins) < 100:
        return np.nan

    amplitude_sum = np.bincount(
        bins,
        weights=amplitude,
        minlength=N_PHASE_BINS
    )

    counts = np.bincount(
        bins,
        minlength=N_PHASE_BINS
    )

    mean_amplitude = np.divide(
        amplitude_sum,
        counts,
        out=np.zeros(N_PHASE_BINS),
        where=counts > 0
    )

    nonempty = counts > 0

    if not nonempty.any():
        return np.nan

    if nonempty.sum() < N_PHASE_BINS:
        mean_amplitude[~nonempty] = np.mean(
            mean_amplitude[nonempty]
        )

    total = mean_amplitude.sum()

    if not np.isfinite(total) or total <= 0:
        return np.nan

    probability = mean_amplitude / total
    positive = probability > 0

    kl = np.sum(
        probability[positive]
        * np.log(
            probability[positive] * N_PHASE_BINS
        )
    )

    return float(kl / np.log(N_PHASE_BINS))


# ============================================================
# FDR
# ============================================================

def benjamini_hochberg(p_values):

    flat = np.asarray(
        p_values,
        dtype=float
    ).ravel()

    valid_indices = np.where(
        np.isfinite(flat)
    )[0]

    result = np.full(
        flat.shape,
        np.nan
    )

    if len(valid_indices) == 0:
        return result.reshape(p_values.shape)

    valid_p = flat[valid_indices]

    order = np.argsort(valid_p)
    sorted_p = valid_p[order]

    n = len(sorted_p)
    ranks = np.arange(1, n + 1)

    adjusted = sorted_p * n / ranks

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(adjusted, 0, 1)

    restored = np.empty_like(adjusted)
    restored[order] = adjusted

    result[valid_indices] = restored

    return result.reshape(p_values.shape)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLoading NWB data...")

    with NWBHDF5IO(
        str(NWB_PATH),
        "r"
    ) as io:

        nwb = io.read()

        series = nwb.acquisition[
            "probe_1_lfp"
        ].electrical_series[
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

        data = (
            raw * conversion + offset
        ) * 1e6

    if data.shape[1] != len(CHANNEL_IDS):
        raise ValueError("Unexpected number of channels.")

    if not np.all(np.isfinite(data)):
        raise ValueError("Input contains NaN or Inf.")

    print("Data shape:", data.shape)
    print("Duration:", data.shape[0] / FS, "seconds")

    return data


# ============================================================
# PREPARE PHASE AND AMPLITUDE
# ============================================================

def prepare_signals(signal):

    edge = int(EDGE_TRIM_SECONDS * FS)

    phases = []

    for frequency in PHASE_FREQUENCIES:

        low = frequency - PHASE_BANDWIDTH / 2
        high = frequency + PHASE_BANDWIDTH / 2

        filtered = bandpass_filter(
            signal, low, high
        )

        analytic = hilbert(filtered)

        phase = np.angle(analytic)
        phase = phase[edge:-edge]
        phase = phase[::DOWNSAMPLE_FACTOR]

        phases.append(phase_to_bins(phase))

    amplitudes = []

    for frequency in AMPLITUDE_FREQUENCIES:

        low = frequency - AMPLITUDE_BANDWIDTH / 2
        high = frequency + AMPLITUDE_BANDWIDTH / 2

        filtered = bandpass_filter(
            signal, low, high
        )

        analytic = hilbert(filtered)

        amplitude = np.abs(analytic)
        amplitude = amplitude[edge:-edge]
        amplitude = amplitude[::DOWNSAMPLE_FACTOR]

        amplitudes.append(amplitude)

    phases = np.asarray(
        phases,
        dtype=np.int32
    )

    amplitudes = np.asarray(
        amplitudes,
        dtype=np.float64
    )

    if phases.shape[1] != amplitudes.shape[1]:
        raise RuntimeError("Phase/amplitude length mismatch.")

    return phases, amplitudes


# ============================================================
# ANALYSIS
# ============================================================

def calculate_sensitivity(data):

    n_channels = len(CHANNEL_IDS)
    n_phase = len(PHASE_FREQUENCIES)
    n_amp = len(AMPLITUDE_FREQUENCIES)

    observed = np.full(
        (n_channels, n_phase, n_amp),
        np.nan
    )

    surrogate_data = {}

    rng = np.random.default_rng(RANDOM_SEED)

    for shift_seconds in MIN_SHIFTS_SECONDS:

        surrogate_data[shift_seconds] = np.full(
            (
                n_channels,
                MAX_SURROGATES,
                n_phase,
                n_amp
            ),
            np.nan,
            dtype=np.float32
        )

    for channel_index, channel_id in enumerate(CHANNEL_IDS):

        print(
            f"\nPreparing channel {channel_id} "
            f"({channel_index + 1}/{n_channels})"
        )

        phases, amplitudes = prepare_signals(
            data[:, channel_index]
        )

        n_samples = amplitudes.shape[1]

        # Observed PAC.
        for pi in range(n_phase):
            for ai in range(n_amp):

                observed[channel_index, pi, ai] = (
                    calculate_mi(
                        phases[pi],
                        amplitudes[ai]
                    )
                )

        print("Observed PAC calculated.")

        # Independent surrogate sequences for each
        # minimum-shift configuration.
        for shift_seconds in MIN_SHIFTS_SECONDS:

            min_shift = int(
                shift_seconds
                * FS
                / DOWNSAMPLE_FACTOR
            )

            if n_samples <= 2 * min_shift:
                raise ValueError(
                    f"Insufficient signal length for "
                    f"{shift_seconds}s shift."
                )

            print(
                f"Generating {MAX_SURROGATES} surrogates; "
                f"minimum shift={shift_seconds}s"
            )

            output = surrogate_data[shift_seconds][
                channel_index
            ]

            for si in range(MAX_SURROGATES):

                shift = int(
                    rng.integers(
                        min_shift,
                        n_samples - min_shift
                    )
                )

                shifted = np.roll(
                    amplitudes,
                    shift,
                    axis=1
                )

                for pi in range(n_phase):
                    for ai in range(n_amp):

                        output[si, pi, ai] = calculate_mi(
                            phases[pi],
                            shifted[ai]
                        )

                if (
                    (si + 1) % PROGRESS_INTERVAL == 0
                    or si + 1 == MAX_SURROGATES
                ):
                    print(
                        f"Channel {channel_id} | "
                        f"shift {shift_seconds}s | "
                        f"{si + 1}/{MAX_SURROGATES}"
                    )

    return observed, surrogate_data


# ============================================================
# STATISTICS FOR EACH CONFIGURATION
# ============================================================

def evaluate_configuration(
    observed,
    surrogates,
    n_surrogates
):

    selected = surrogates[:, :n_surrogates]

    exceedances = np.sum(
        selected >= observed[:, None, :, :],
        axis=1
    )

    p_values = (
        1 + exceedances
    ) / (
        n_surrogates + 1
    )

    q_values = benjamini_hochberg(
        p_values
    )

    significant = (
        np.isfinite(q_values)
        & (q_values < FDR_ALPHA)
    )

    surrogate_mean = np.nanmean(
        selected,
        axis=1
    )

    return {
        "p": p_values,
        "q": q_values,
        "significant": significant,
        "surrogate_mean": surrogate_mean
    }


# ============================================================
# SAVE AND SUMMARIZE
# ============================================================

def summarize_results(observed, surrogate_data):

    rows = []

    for shift_seconds in MIN_SHIFTS_SECONDS:

        surrogate_array = surrogate_data[
            shift_seconds
        ]

        for n_surrogates in SURROGATE_COUNTS:

            print(
                f"\nEvaluating shift={shift_seconds}s, "
                f"N={n_surrogates}"
            )

            stats = evaluate_configuration(
                observed,
                surrogate_array,
                n_surrogates
            )

            n_tests = int(
                np.isfinite(stats["q"]).sum()
            )

            n_significant = int(
                stats["significant"].sum()
            )

            rows.append({
                "minimum_shift_seconds": shift_seconds,
                "n_surrogates": n_surrogates,
                "n_tests": n_tests,
                "significant_FDR": n_significant,
                "significant_percentage": (
                    100 * n_significant / n_tests
                    if n_tests else np.nan
                ),
                "minimum_p": np.nanmin(stats["p"]),
                "minimum_q": np.nanmin(stats["q"]),
                "mean_observed_MI": np.nanmean(observed),
                "mean_surrogate_MI": np.nanmean(
                    stats["surrogate_mean"]
                )
            })

            # Detailed results for every test.
            for ci, channel_id in enumerate(CHANNEL_IDS):
                for pi, phase_frequency in enumerate(
                    PHASE_FREQUENCIES
                ):
                    for ai, amplitude_frequency in enumerate(
                        AMPLITUDE_FREQUENCIES
                    ):

                        rows_detail.append({
                            "minimum_shift_seconds": shift_seconds,
                            "n_surrogates": n_surrogates,
                            "channel_id": channel_id,
                            "channel_location": CHANNEL_LOCATIONS[ci],
                            "phase_frequency": phase_frequency,
                            "amplitude_frequency": amplitude_frequency,
                            "observed_MI": observed[ci, pi, ai],
                            "surrogate_mean_MI": stats[
                                "surrogate_mean"
                            ][ci, pi, ai],
                            "empirical_p": stats["p"][ci, pi, ai],
                            "FDR_q": stats["q"][ci, pi, ai],
                            "significant_FDR": stats[
                                "significant"
                            ][ci, pi, ai]
                        })

    return pd.DataFrame(rows)


# ============================================================
# FIGURES
# ============================================================

def create_figures(summary):

    # Significance count.
    pivot = summary.pivot(
        index="minimum_shift_seconds",
        columns="n_surrogates",
        values="significant_FDR"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    image = ax.imshow(
        pivot.values,
        aspect="auto",
        cmap="magma",
        vmin=0
    )

    ax.set_xticks(
        np.arange(len(pivot.columns))
    )

    ax.set_xticklabels(pivot.columns)

    ax.set_yticks(
        np.arange(len(pivot.index))
    )

    ax.set_yticklabels(pivot.index)

    ax.set_xlabel("Number of surrogates")
    ax.set_ylabel("Minimum shift (seconds)")
    ax.set_title("Number of PAC tests significant after FDR")

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(
                j, i,
                str(int(pivot.iloc[i, j])),
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Significant tests"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "pac_sensitivity_significance.png",
        dpi=300
    )

    plt.close(fig)

    # Minimum q-values.
    pivot_q = summary.pivot(
        index="minimum_shift_seconds",
        columns="n_surrogates",
        values="minimum_q"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    image = ax.imshow(
        pivot_q.values,
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(
        np.arange(len(pivot_q.columns))
    )

    ax.set_xticklabels(pivot_q.columns)

    ax.set_yticks(
        np.arange(len(pivot_q.index))
    )

    ax.set_yticklabels(pivot_q.index)

    ax.set_xlabel("Number of surrogates")
    ax.set_ylabel("Minimum shift (seconds)")
    ax.set_title("Minimum FDR-adjusted q-value")

    for i in range(len(pivot_q.index)):
        for j in range(len(pivot_q.columns)):
            ax.text(
                j, i,
                f"{pivot_q.iloc[i, j]:.3f}",
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Minimum q-value"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "pac_sensitivity_qvalues.png",
        dpi=300
    )

    plt.close(fig)

    # Minimum empirical p-values.
    pivot_p = summary.pivot(
        index="minimum_shift_seconds",
        columns="n_surrogates",
        values="minimum_p"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    image = ax.imshow(
        pivot_p.values,
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(
        np.arange(len(pivot_p.columns))
    )

    ax.set_xticklabels(pivot_p.columns)

    ax.set_yticks(
        np.arange(len(pivot_p.index))
    )

    ax.set_yticklabels(pivot_p.index)

    ax.set_xlabel("Number of surrogates")
    ax.set_ylabel("Minimum shift (seconds)")
    ax.set_title("Minimum empirical p-value")

    for i in range(len(pivot_p.index)):
        for j in range(len(pivot_p.columns)):
            ax.text(
                j, i,
                f"{pivot_p.iloc[i, j]:.4f}",
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Minimum empirical p-value"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "pac_sensitivity_min_pvalues.png",
        dpi=300
    )

    plt.close(fig)

    print("\nSensitivity figures saved.")


# ============================================================
# MAIN
# ============================================================

def main():

    global rows_detail
    rows_detail = []

    start = time.time()

    print("=" * 75)
    print("PAC SURROGATE SENSITIVITY ANALYSIS")
    print("=" * 75)

    print("Minimum shifts:", MIN_SHIFTS_SECONDS)
    print("Surrogate counts:", SURROGATE_COUNTS)
    print("Maximum surrogates per shift:", MAX_SURROGATES)
    print("FDR alpha:", FDR_ALPHA)

    data = load_data()

    observed, surrogate_data = calculate_sensitivity(
        data
    )

    np.savez_compressed(
        RESULTS_DIR / "pac_sensitivity_observed.npz",
        observed_PAC=observed,
        phase_frequencies=PHASE_FREQUENCIES,
        amplitude_frequencies=AMPLITUDE_FREQUENCIES,
        channel_ids=CHANNEL_IDS,
        channel_locations=CHANNEL_LOCATIONS,
        minimum_shifts_seconds=np.array(
            MIN_SHIFTS_SECONDS
        ),
        surrogate_counts=np.array(
            SURROGATE_COUNTS
        ),
        fs=FS,
        effective_fs=FS / DOWNSAMPLE_FACTOR,
        random_seed=RANDOM_SEED
    )

    summary = summarize_results(
        observed,
        surrogate_data
    )

    summary_path = (
        RESULTS_DIR / "pac_sensitivity_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    detail_path = (
        RESULTS_DIR / "pac_sensitivity_results.csv"
    )

    pd.DataFrame(rows_detail).to_csv(
        detail_path,
        index=False
    )

    create_figures(summary)

    print("\n" + "=" * 75)
    print("PAC SENSITIVITY ANALYSIS COMPLETED")
    print("=" * 75)

    print("\nSUMMARY:")
    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nFILES:")
    print(summary_path)
    print(detail_path)
    print(
        RESULTS_DIR / "pac_sensitivity_observed.npz"
    )

    print("\nElapsed minutes:",
          round((time.time() - start) / 60, 2))


if __name__ == "__main__":
    main()
