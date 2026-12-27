# Neural Signal Processing

Exploratory neuroinformatics project focused on the processing and analysis of local field potential (LFP) recordings stored in the Neurodata Without Borders (NWB) format.

The project implements a Python-based workflow covering signal quality assessment, spectral analysis, filtering, phase and amplitude estimation, functional connectivity, graph-theoretical analysis, phase-amplitude coupling (PAC), and event-related phase analysis.

## Project objectives

- Inspect an NWB recording and extract LFP data with its electrode metadata.
- Assess signal and channel quality before downstream analysis.
- Characterize signal properties in the time and frequency domains.
- Apply digital filtering and Hilbert-based signal characterization.
- Estimate functional connectivity using complementary phase-based metrics.
- Explore network properties using graph-theoretical measures.
- Estimate phase-amplitude coupling and evaluate its robustness.
- Examine phase-related patterns around detected events.

## Data

The analysis uses a short NWB excerpt from the DANDI archive (DANDI: 000253).

The extracted LFP recording contains 10 channels and 159,507 samples. The sampling frequency was estimated at approximately 1,250 Hz by comparison with the spike-time clock.

**Important data limitation:** this is an excerpt, not the complete recording session. The short duration and limited number of channels constrain the scope of biological interpretation. The analysis is exploratory and should not be treated as evidence of population-level or causal effects.

## Workflow

The analysis is organized into the following stages:

1. **Data inspection and quality control** — inspect the NWB structure, extract LFP data, review channel metadata, and assess signal quality.
2. **Spectral characterization** — estimate power spectral density and inspect spectral peaks and the aperiodic component.
3. **Time-frequency analysis** — characterize time-varying spectral content using STFT and Morlet wavelets.
4. **Band-limited signal analysis** — estimate band power, apply digital filters, and derive phase, amplitude, and instantaneous frequency.
5. **Functional connectivity** — calculate phase-based connectivity metrics, including PLV, PLI, wPLI, and debiased wPLI (dwPLI), and examine their temporal variability.
6. **Graph analysis** — derive network measures, assess density sensitivity, and examine community structure and network stability.
7. **Phase-amplitude coupling** — estimate PAC, assess surrogate-based significance, and examine sensitivity and robustness.
8. **Event-related phase analysis** — explore phase distributions and phase progression around detected events.

## Selected figures

The figures below are stored in the repository's top-level `figures/` directory. The paths are relative to this README file.

### Time-frequency analysis

![STFT across LFP channels](figures/stft_all_channels.png)

*Short-time Fourier transform (STFT) across the recorded channels.*

![Morlet time-frequency representation](figures/morlet_selected_channels.png)

*Morlet wavelet time-frequency representation for selected channels.*

### Band power

![Relative band power heatmap](figures/band_power_relative_heatmap.png)

*Relative power across frequency bands and channels.*

![Band power channel profiles](figures/band_power_channel_profiles.png)

*Channel-level profiles of band power.*

### Functional connectivity

![PLV connectivity matrices](figures/connectivity_plv_matrices.png)

*Connectivity matrices estimated using the phase-locking value (PLV).*

![PLI connectivity matrices](figures/connectivity_pli_matrices.png)

*Connectivity matrices estimated using the phase-lag index (PLI).*

![wPLI connectivity matrices](figures/connectivity_wpli_matrices.png)

*Connectivity matrices estimated using the weighted phase-lag index (wPLI).*

![dwPLI connectivity matrices](figures/connectivity_dwpli_matrices.png)

*Connectivity matrices estimated using debiased wPLI (dwPLI).*

### Graph analysis

![Graph network examples](figures/graph_network_examples.png)

*Examples of functional networks derived from connectivity estimates.*

![Global efficiency](figures/graph_global_efficiency.png)

*Global efficiency across the analyzed networks.*

![Modularity](figures/graph_modularity.png)

*Modularity estimates for the analyzed networks.*

### Phase-amplitude coupling

![Mean PAC comodulogram](figures/pac_comodulogram_mean.png)

*Mean phase-amplitude coupling comodulogram.*

![PAC channel comparison](figures/pac_mi_channel_comparison.png)

*Comparison of modulation-index estimates across channels.*

### Event-related phase analysis

![Event phase histograms](figures/pac_event_phase_histograms.png)

*Phase distributions associated with detected events.*

![Event phase progression](figures/pac_event_phase_progression_mrl.png)

*Event-related phase progression summarized using mean resultant length (MRL).*

## Methods and software

The project uses Python and scientific-computing tools for electrophysiological data handling and signal analysis. The workflow includes:

- **PyNWB / NWB** — reading and inspecting neurophysiology data.
- **NumPy and pandas** — numerical operations and tabular data handling.
- **SciPy** — signal processing, spectral estimation, filtering, and statistical utilities.
- **MNE** — time-frequency analysis using Morlet wavelets.
- **NetworkX** — graph and network analysis.
- **Matplotlib / Seaborn** — visualization.

Specific parameters are defined in the individual analysis scripts.

## Repository structure

```text
P1_Neural_Signal_Processing/
├── data/
│   ├── raw/
│   └── processed/
├── figures/
├── report/
├── results/
│   └── figures/
├── scripts/
└── README.md
```

The `figures/` directory at the repository root contains the figures embedded in this README. The working analysis outputs are organized under `results/figures/` in the local project. If the repository copy is maintained separately, keep the README image paths synchronized with the location of the uploaded figures.

## Interpretation and limitations

- The recording is a short excerpt with 10 LFP channels; results are descriptive and exploratory.
- Channel amplitude differences do not by themselves establish channel failure or justify channel exclusion.
- Spectral peaks detected computationally are not, by themselves, evidence of a physiological oscillation.
- Connectivity estimates depend on the metric, frequency band, windowing, and thresholding choices. They do not establish direct anatomical connections or causal interactions.
- Graph measures and community assignments are sensitive to network construction and density.
- PAC estimates can be affected by waveform shape, filtering, harmonics, and finite data length. Surrogate testing and sensitivity analyses reduce some risks but do not eliminate them.
- Event-related phase patterns should be interpreted in light of the event-detection procedure and the limited recording duration.

## Reproducibility

The analysis scripts are provided in `scripts/`. Run them from the project root so that relative input and output paths resolve as intended. The required Python packages and their versions should be installed in the project's Conda environment.

The raw NWB data excerpt is expected under `data/raw/`. Check the relevant script for its exact input filename and any required intermediate files before execution.

## Scope

This repository documents an exploratory computational-neuroscience workflow for LFP signal processing and analysis. It is intended as a reproducible technical portfolio project, not as a clinical analysis or a definitive neuroscientific study.
