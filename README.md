# Neuroinformatics: LFP Signal Processing and Functional Connectivity

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Neurodata Without Borders](https://img.shields.io/badge/Data-NWB-4B8BBE)
![Analysis](https://img.shields.io/badge/Focus-LFP%20%7C%20Signal%20Processing%20%7C%20Connectivity-6A5ACD)
![Status](https://img.shields.io/badge/Project-Research%20Portfolio-2E8B57)

A reproducible, exploratory neuroinformatics pipeline for the analysis of local field potential (LFP) recordings stored in the Neurodata Without Borders (NWB) format. The project covers signal quality assessment, spectral and time-frequency analysis, phase-based connectivity, graph-theoretical network analysis, phase-amplitude coupling (PAC), and phase-related high-amplitude events.

The workflow progresses from inspection of the original electrophysiological recording through signal characterization and preprocessing to multi-method connectivity analysis, network modelling, cross-frequency coupling, and event-related phase analysis. In addition to primary estimates, the project includes validation and sensitivity analyses to examine how analytical choices influence the results.

> **Scope:** this project analyses a short recording excerpt (~127.6 s) containing 10 LFP channels. It is an exploratory computational analysis, not a population-level study or evidence of causal neuronal communication.

## Contents

- [Project objectives](#project-objectives)
- [Dataset and recording](#dataset-and-recording)
- [Analysis workflow](#analysis-workflow)
- [Selected results and figures](#selected-results-and-figures)
- [Methods and validation](#methods-and-validation)
- [Repository structure](#repository-structure)
- [Environment and execution](#environment-and-execution)
- [Limitations](#limitations)
- [Reproducibility](#reproducibility)
- [References](#references)

## Project objectives

The project addresses four broad analytical questions:

1. **Signal characterization:** What are the temporal, spectral, and time-frequency properties of the recorded LFP signals?
2. **Inter-channel synchronization:** How do phase-synchronization estimates differ across frequency bands and channel pairs?
3. **Functional network organization:** How do connectivity-derived graph properties and community assignments depend on frequency band, connectivity estimator, and network density?
4. **Cross-frequency and event-related structure:** Is there evidence of phase-amplitude coupling or phase-related organization of high-amplitude envelope events?

The practical objectives are to:

- inspect an NWB recording and extract LFP data together with electrode metadata;
- assess signal and channel quality before downstream analyses;
- characterize spectral content using power spectral density (PSD), peak inspection, and aperiodic-background fitting;
- examine time-varying spectral content and frequency-band power;
- apply digital filtering and derive phase, amplitude, and instantaneous-frequency representations;
- estimate static and dynamic functional connectivity using complementary phase-based metrics;
- characterize connectivity-derived networks using graph-theoretical measures and community detection;
- estimate phase-amplitude coupling and evaluate its robustness;
- investigate phase distributions and phase progression around detected high-amplitude events.

## Dataset and recording

The analysis uses an NWB recording excerpt from **DANDI: 000253**.

| Property | Value |
|---|---:|
| Recording format | NWB |
| LFP acquisition | `probe_1_lfp` |
| Electrical series | `probe_1_lfp_window` |
| Number of samples | 159,507 |
| Number of channels | 10 |
| Sampling frequency | ~1,249.999 Hz |
| Nyquist frequency | ~625 Hz |
| Analysed duration | ~127.6 s |

The sampling frequency was derived by comparing the LFP time base with the spike-time clock. The excerpt's timestamps should therefore not be interpreted as ordinary seconds without this conversion. The recording contains channels spanning the `VISpm` cortical locations represented in the NWB electrode metadata.

The source NWB file is not included in this repository. See the [DANDI Archive](https://dandiarchive.org/) and dataset identifier **000253** for the source dataset. The exact excerpt used for this analysis should be obtained from the archive and prepared separately.

## Analysis workflow

The scripts are organised as a multi-stage workflow. Validation and sensitivity analyses are retained because they document how estimates respond to methodological choices; they are not intended to be interpreted as independent biological experiments.

| Stage | Scope | Main methods |
|---|---|---|
| 1. Signal quality and preprocessing | Data inspection, channel quality, artefact screening | Descriptive statistics, robust outlier screening |
| 2. Spectral characterization | Power spectra and aperiodic background | Welch PSD, peak detection, robust log-log fitting |
| 3. Time-frequency and band analysis | Temporal changes in spectral power | STFT, Morlet wavelets, band-power dynamics |
| 4. Filtering and analytic signal | Frequency-specific signal components | Butterworth SOS filters, Hilbert transform |
| 5. Functional connectivity | Static and dynamic inter-channel synchrony | PLV, PLI, wPLI, debiased squared wPLI, surrogate testing |
| 6. Graph-theoretical analysis | Network topology and communities | Weighted graph metrics, centrality, Louvain communities, null models |
| 7. Cross-frequency coupling | Phase-amplitude relationships | Tort modulation index, surrogate analysis, sensitivity and waveform checks |
| 8. Event-related phase analysis | Phase organisation of high-amplitude envelope events | Event detection, phase distributions, surrogate comparisons, phase progression |

## Selected results and figures

The ten figures below provide a compact overview of the main analytical stages and representative outputs. Additional diagnostic, parameter-sensitivity, and validation plots are retained in the repository under `results/figures/`.

The image links below use paths relative to the repository root. The GitHub repository therefore needs to contain these files in its top-level `figures/` directory.

### 1. Time-frequency analysis

**STFT time-frequency representation**

![STFT across all LFP channels](figures/stft_all_channels.png)

*The short-time Fourier transform (STFT) shows how spectral power changes over time across the recorded LFP channels. It provides a time-resolved overview based on fixed-length analysis windows.*

**Morlet wavelet time-frequency representation**

![Morlet time-frequency representation](figures/morlet_selected_channels.png)

*The Morlet representation provides a time-frequency view using wavelets, allowing frequency-dependent temporal structure to be inspected across selected channels.*

### 2. Band-power analysis

**Relative band-power distribution**

![Relative band-power heatmap](figures/band_power_relative_heatmap.png)

*The heatmap compares the relative contribution of the analysed frequency bands across channels. Relative power facilitates comparison of spectral composition when total signal power differs between channels.*

**Channel-level band-power profiles**

![Band-power channel profiles](figures/band_power_channel_profiles.png)

*The profiles summarize how band power varies between channels, complementing the heatmap with a channel-oriented view of the frequency-band estimates.*

### 3. Functional connectivity and network organization

**Debiased weighted phase-lag connectivity**

![Debiased wPLI connectivity matrices](figures/connectivity_dwpli_matrices.png)

*The matrices summarize pairwise phase-lag connectivity estimated with debiased wPLI. This estimator reduces finite-sample bias and down-weights contributions associated with zero-lag phase relationships; it does not eliminate all possible connectivity confounds.*

**Connectivity-derived network examples**

![Functional network examples](figures/graph_network_examples.png)

*The network visualizations show example graph representations derived from connectivity estimates. Nodes represent recorded channels and edges represent retained pairwise connections under the selected network-construction settings.*

**Network modularity**

![Graph modularity](figures/graph_modularity.png)

*Modularity summarizes the extent to which a network can be divided into groups with relatively dense within-group connections. Values depend on the connectivity matrix, graph construction, and community-detection procedure.*

### 4. Phase-amplitude coupling and validation

**Mean phase-amplitude coupling comodulogram**

![Mean PAC comodulogram](figures/pac_comodulogram_mean.png)

*The comodulogram summarizes the estimated coupling between phase at lower frequencies and amplitude at higher frequencies. It is an exploratory estimate and should be interpreted alongside surrogate testing and waveform-related checks.*

**PAC robustness summary**

![PAC robustness summary](figures/pac_robustness_summary.png)

*The robustness summary brings together selected sensitivity analyses used to assess how PAC estimates respond to methodological choices. Stability across settings supports reproducibility of the estimate but does not, by itself, establish a physiological mechanism.*

### 5. Event-related phase analysis

**Event-related phase distributions**

![Event phase histograms](figures/pac_event_phase_histograms.png)

*The histograms show the distribution of phase values associated with detected high-amplitude envelope events. These patterns describe the analysed excerpt and depend on the operational event-detection procedure.*

## Methods and validation

The pipeline includes methodological checks beyond the primary estimates:

- **Signal quality:** channel-level descriptive metrics and robust amplitude-outlier screening.
- **Spectral analysis:** PSD peak inspection and aperiodic-background fitting. The aperiodic fit is a simple robust log-log model, not a full parameterisation of periodic and aperiodic components.
- **Connectivity:** comparison of PLV, PLI, wPLI, and debiased squared wPLI; surrogate testing; and sensitivity to edge trimming.
- **Dynamic connectivity:** sliding-window estimates. Adjacent windows overlap and are not independent observations.
- **Graph analysis:** multiple network densities, node-level metrics, community detection, partition stability, and random-graph comparisons.
- **PAC:** surrogate testing, variation in surrogate count and minimum shift, sampling-rate comparison, amplitude-threshold sensitivity, waveform/harmonic inspection, and cycle-by-cycle analysis.
- **Event-related analysis:** phase distributions at event onset, peak, and offset, with surrogate-based comparisons and circular phase-difference analysis.

Statistical significance in this single recording excerpt should be interpreted as evidence relative to the specific null models and parameter settings used. It does not establish a general physiological effect.

## Repository structure

```text
P1_Neural_Signal_Processing/
├── README.md
├── environment.yml
├── scripts/                 # Analysis and validation scripts
├── notebooks/               # Exploratory notebooks, if applicable
├── data/
│   ├── raw/                 # Source data location (not committed)
│   └── processed/            # Intermediate data (only if selected for release)
├── figures/                 # Ten selected figures embedded in this README
├── results/
│   ├── figures/              # Full set of generated figures and diagnostics
│   ├── tables/               # CSV summaries and tabular outputs
│   └── ...                   # Other generated outputs, where relevant
├── report/                   # Project report and supporting documentation
└── references/               # Bibliography and methodological references
```

The `figures/` directory at the repository root contains the ten selected images embedded in this README. The full set of generated analysis outputs is retained locally under `results/figures/`. Large raw data files and redundant intermediate arrays should not be committed.

## Environment and execution

The analysis was developed in **Python 3.11** in a Conda environment named `neuro_signal`.

Create the environment:

```bash
conda env create -f environment.yml
conda activate neuro_signal
```

Run individual scripts from the project root so that relative paths resolve consistently:

```bash
python scripts/01_inspect_lfp.py
```

The scripts are designed as sequential stages and may depend on outputs generated by earlier scripts. Consult each script's input/output paths before running it independently. The source NWB excerpt must be obtained separately and placed in the expected data location.

## Limitations

1. **Short excerpt and small channel count:** the analysis covers ~127.6 seconds and 10 channels. It cannot support broad claims about the full recording session or population-level neuronal organisation.
2. **Connectivity interpretation:** PLV can be affected by common sources, volume conduction, and reference effects. PLI and wPLI reduce some zero-lag contributions but do not eliminate all confounds.
3. **Graph interpretation:** graph metrics depend on the connectivity estimator, thresholding density, edge weights, and treatment of disconnected components. The random-graph null models used here do not preserve all relevant network properties.
4. **PAC interpretation:** small modulation-index values and surrogate-dependent results require caution. Nonsinusoidal waveforms, transients, and nonstationarity can produce apparent cross-frequency structure.
5. **Event definition:** detected events are operationally defined high-amplitude envelope events based on thresholds and duration/merging parameters. They should not automatically be labelled as physiological bursts.
6. **Statistical dependence:** channels, time windows, cycles, and detected events within one recording are not independent biological replicates.
7. **Timing metadata:** the LFP sampling frequency was inferred using the spike-time clock; precise latency claims are not a goal of this analysis.

## Reproducibility

For reproducibility, retain:

- the Conda environment specification (`environment.yml`);
- the analysis scripts and their parameter settings;
- the source dataset identifier and a description of the excerpt used;
- the generated summary tables and figures needed to support the report.

Do not commit private data, large raw recordings, credentials, or temporary files. Before publishing, verify every relative figure link in this README against the actual contents of the repository's top-level `figures/` directory.

## References

The source dataset is available through the [DANDI Archive](https://dandiarchive.org/) under identifier **000253**. Method-specific references should be listed in `references/` and cited in the project report using a consistent citation style.
