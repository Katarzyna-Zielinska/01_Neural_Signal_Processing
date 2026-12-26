import numpy as np
import pandas as pd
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

OUTPUT_DIR = Path("results")
FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

SERIES_NAME = "probe_1_lfp_window"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

with NWBHDF5IO(DATA_PATH, "r") as io:

    nwb = io.read()

    lfp = nwb.acquisition["probe_1_lfp"]

    es = lfp.electrical_series[SERIES_NAME]

    data = np.asarray(es.data[:], dtype=np.float64)

    data_uv = (
        data * es.conversion + es.offset
    ) * 1e6

    electrode_indices = np.asarray(
        es.electrodes.data[:]
    )

    electrode_ids = (
        nwb.electrodes.id.data[:][electrode_indices]
    )

    electrode_table = nwb.electrodes.to_dataframe()

    selected_electrodes = electrode_table.loc[
        electrode_ids
    ]

# --------------------------------------------------
# CHANNEL STATISTICS
# --------------------------------------------------

records = []

for channel in range(data_uv.shape[1]):

    signal = data_uv[:, channel]

    records.append({
        "channel": channel,
        "electrode_id": int(electrode_ids[channel]),
        "location": selected_electrodes.iloc[channel]["location"],
        "mean_uV": np.mean(signal),
        "std_uV": np.std(signal),
        "rms_uV": np.sqrt(np.mean(signal ** 2)),
        "min_uV": np.min(signal),
        "max_uV": np.max(signal),
        "peak_to_peak_uV": np.ptp(signal),
        "nan_count": np.isnan(signal).sum(),
        "inf_count": np.isinf(signal).sum()
    })

df = pd.DataFrame(records)

print("=" * 75)
print("CHANNEL QUALITY CONTROL")
print("=" * 75)

print(df.to_string(index=False))

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

csv_path = OUTPUT_DIR / "channel_quality_metrics.csv"

df.to_csv(csv_path, index=False)

# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 9)
)

# Standard deviation
axes[0].bar(
    df["channel"],
    df["std_uV"]
)

axes[0].set_title("LFP standard deviation by channel")
axes[0].set_xlabel("Channel")
axes[0].set_ylabel("Standard deviation (µV)")
axes[0].grid(axis="y", alpha=0.3)

# RMS
axes[1].bar(
    df["channel"],
    df["rms_uV"]
)

axes[1].set_title("LFP RMS by channel")
axes[1].set_xlabel("Channel")
axes[1].set_ylabel("RMS (µV)")
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()

figure_path = FIGURE_DIR / "channel_quality_metrics.png"

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nResults saved:")
print(csv_path)
print(figure_path)
