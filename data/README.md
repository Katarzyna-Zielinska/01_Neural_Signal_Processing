# Data

This directory contains the NWB (Neurodata Without Borders) recording excerpt used in the **Neural Signal Processing** project.

## Dataset

The recording excerpt originates from **DANDI: 000253** and contains local field potential (LFP) data acquired from the `probe_1_lfp` acquisition.

| Property | Value |
|---|---:|
| File | `dandi000253_excerpt.nwb` |
| Format | NWB |
| DANDI identifier | `000253` |
| Acquisition | `probe_1_lfp` |
| Electrical series | `probe_1_lfp_window` |
| Number of samples | 159,507 |
| Number of channels | 10 |
| Sampling frequency | ~1,249.999 Hz |
| Nyquist frequency | ~625 Hz |
| Analysed duration | ~127.6 s |

The excerpt contains LFP channels associated with the `VISpm` cortical locations represented in the NWB electrode metadata. The sampling frequency was derived by comparing the LFP time base with the spike-time clock.

## File access

The file is a binary NWB data container. GitHub does not render its contents as readable source code or a document preview. This does not mean that the file is corrupted; inspect or analyse it with an NWB-compatible tool such as `pynwb` or `h5py`.

The file can be loaded in Python, for example:

```python
from pynwb import NWBHDF5IO

file_path = "data/dandi000253_excerpt.nwb"

with NWBHDF5IO(file_path, "r") as io:
    nwbfile = io.read()
    print(nwbfile)
```

Run the example from the repository root. The project analysis scripts use the NWB file as an input to the LFP inspection and signal-processing workflow.

## Source and scope

The source dataset is available through the [DANDI Archive](https://dandiarchive.org/) under identifier **000253**.

This file is a short excerpt used for exploratory computational analysis. It is not the complete recording session or the complete source dataset. Results obtained from this excerpt should therefore be interpreted within the scope and limitations described in the main project [README](../README.md).

## Reproducibility

Keep the original NWB file unchanged when reproducing the analysis. Record any separately generated or modified excerpts, including the extraction procedure and parameters, rather than silently replacing the source file.
