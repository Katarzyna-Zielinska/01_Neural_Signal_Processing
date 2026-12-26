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

SERIES_NAME = "probe_1_lfp_window"

# Sampling frequency derived from acquisition clock
FS = 1249.9986642329602

DURATION = 5  # seconds

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

with NWBHDF5IO(DATA_PATH, "r") as io:

    nwb = io.read()

    lfp = nwb.acquisition["probe_1_lfp"]

    es = lfp.electrical_series[SERIES_NAME]

    data = np.asarray(es.data[:], dtype=np.float64)

    electrode_indices = np.asarray(
        es.electrodes.data[:]
    )

    electrode_ids = (
        nwb.electrodes.id.data[:][electrode_indices]
    )

    electrode_table = nwb.electrodes.to_dataframe()

    selected = electrode_table.loc[electrode_ids]

# --------------------------------------------------
# CONVERT TO MICROVOLTS
# --------------------------------------------------

data_uv = (
    data * es.conversion + es.offset
) * 1e6

# Select first 5 seconds
n_samples = min(
    int(DURATION * FS),
    data_uv.shape[0]
)

segment = data_uv[:n_samples, :]

time = np.arange(n_samples) / FS

# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

n_channels = segment.shape[1]

fig, axes = plt.subplots(
    n_channels,
    1,
    figsize=(15, 16),
    sharex=True
)

for channel in range(n_channels):

    signal = segment[:, channel]

    location = selected.iloc[channel]["location"]

    electrode_id = electrode_ids[channel]

    axes[channel].plot(
        time,
        signal,
        linewidth=0.5
    )

    axes[channel].set_ylabel(
        f"Ch {channel}\nµV",
        fontsize=8
    )

    axes[channel].set_title(
        f"Electrode {electrode_id} | {location}",
        fontsize=9,
        loc="left"
    )

    axes[channel].grid(
        alpha=0.25
    )

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "Raw LFP signals – 10 channels",
    fontsize=15,
    y=1.002
)

plt.tight_layout()

output_file = (
    OUTPUT_DIR /
    "lfp_all_channels_raw.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Visualization completed.")
print("Channels:", n_channels)
print("Duration:", DURATION, "seconds")
print("Sampling frequency:", FS, "Hz")
print("Saved:", output_file)
