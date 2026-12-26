import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from pynwb import NWBHDF5IO

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = (
    "data/raw/DANDI_000253/"
    "dandi000253_excerpt.nwb"
)

OUTPUT_DIR = Path("results/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD NWB FILE
# --------------------------------------------------

with NWBHDF5IO(DATA_PATH, "r") as io:
    nwb = io.read()

    lfp = nwb.acquisition["probe_1_lfp"]

    # Recover acquisition clock rate
    start = lfp.electrical_series["probe_1_lfp_start"]
    end = lfp.electrical_series["probe_1_lfp_end"]

    start_ticks = np.asarray(start.timestamps[:])
    end_ticks = np.asarray(end.timestamps[:])

    units = nwb.units.to_dataframe()

    spike_trains = [
        np.asarray(train, dtype=float)
        for train in units["spike_times"]
        if len(train) > 0
    ]

    all_spikes = np.concatenate(spike_trains)

    tick_rate = (
        (end_ticks[-1] - start_ticks[0])
        / (all_spikes.max() - all_spikes.min())
    )

    tick_step = np.median(np.diff(start_ticks))

    fs = tick_rate / tick_step

    print("=" * 65)
    print("LFP QUALITY CONTROL")
    print("=" * 65)

    print(f"Sampling frequency: {fs:.6f} Hz")

    series_names = [
        "probe_1_lfp_start",
        "probe_1_lfp_window",
        "probe_1_lfp_end",
    ]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(14, 10)
    )

    # --------------------------------------------------
    # ANALYZE EACH SERIES
    # --------------------------------------------------

    for i, name in enumerate(series_names):

        es = lfp.electrical_series[name]

        data = np.asarray(es.data[:], dtype=np.float64)

        # Convert to volts
        data_volts = data * es.conversion + es.offset

        # Convert to microvolts
        data_uv = data_volts * 1e6

        print("\n" + "-" * 65)
        print(name)
        print("-" * 65)

        print("Shape:", data_uv.shape)
        print("Channels:", data_uv.shape[1])
        print("Samples:", data_uv.shape[0])

        print(f"Minimum: {np.min(data_uv):.3f} µV")
        print(f"Maximum: {np.max(data_uv):.3f} µV")
        print(f"Mean: {np.mean(data_uv):.3f} µV")
        print(f"Standard deviation: {np.std(data_uv):.3f} µV")

        rms = np.sqrt(np.mean(data_uv ** 2))

        print(f"RMS: {rms:.3f} µV")

        print(
            "NaN values:",
            np.isnan(data_uv).sum()
        )

        print(
            "Infinite values:",
            np.isinf(data_uv).sum()
        )

        # Plot channel 0, first 2 seconds
        samples_to_plot = min(
            int(2 * fs),
            data_uv.shape[0]
        )

        time = np.arange(samples_to_plot) / fs

        axes[i].plot(
            time,
            data_uv[:samples_to_plot, 0],
            linewidth=0.6
        )

        axes[i].set_title(name)
        axes[i].set_xlabel("Time (seconds)")
        axes[i].set_ylabel("Amplitude (µV)")
        axes[i].grid(alpha=0.3)

    plt.tight_layout()

    output_file = OUTPUT_DIR / "lfp_raw_quality_control.png"

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\n" + "=" * 65)
    print("QC COMPLETED")
    print("Figure saved to:", output_file)
    print("=" * 65)
