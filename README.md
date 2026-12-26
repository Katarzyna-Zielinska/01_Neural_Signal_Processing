# Neuroinformatics: LFP Signal Processing and Functional Connectivity

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Neurodata Without Borders](https://img.shields.io/badge/Data-NWB-4B8BBE)
![Analysis](https://img.shields.io/badge/Focus-LFP%20%7C%20Signal%20Processing%20%7C%20Connectivity-6A5ACD)
![Status](https://img.shields.io/badge/Project-Research%20Portfolio-2E8B57)

A reproducible, exploratory neuroinformatics pipeline for the analysis of local field potential (LFP) recordings stored in the Neurodata Without Borders (NWB) format. The project covers signal quality assessment, spectral and time-frequency analysis, phase-based connectivity, graph-theoretical network analysis, phase-amplitude coupling (PAC), and phase-related high-amplitude events.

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

## Project objectives

The project addresses four broad analytical questions:

1. **Signal characterization:** What are the temporal, spectral, and time-frequency properties of the recorded LFP signals?
2. **Inter-channel synchronization:** How do phase-synchronization estimates differ across frequency bands and channel pairs?
3. **Functional network organization:** How do connectivity-derived graph properties and community assignments depend on frequency band, connectivity estimator, and network density?
4. **Cross-frequency and event-related structure:** Is there evidence of phase-amplitude coupling or phase-related organization of high-amplitude envelope events?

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

The figures below are selected to provide a compact overview. The repository retains additional diagnostic, parameter-sensitivity, and validation plots in `results/figures/`.

### 1. Signal quality and spectral characterization

**Raw LFP overview**

![Raw LFP quality control](results/figures/lfp_raw_quality_control.png)

[Open full-size figure](results/figures/lfp_raw_quality_control.png)

**Channel-level signal quality**

![Channel quality metrics](results/figures/channel_quality_metrics.png)

[Open full-size figure](results/figures/channel_quality_metrics.png)

The PSD analysis and its channel-level outputs are generated by the spectral-analysis stage. The corresponding figure can be added here after confirming its exact filename in `results/figures/`.

### 2. Time-frequency and band-power analysis

**STFT time-frequency representation**

![STFT all channels](results/figures/stft_all_channels.png)

[Open STFT figure](results/figures/stft_all_channels.png)

**Morlet time-frequency representation**

![Morlet selected channels](results/figures/morlet_selected_channels.png)

[Open Morlet figure](results/figures/morlet_selected_channels.png)

### 3. Functional connectivity

Connectivity matrices and pairwise connectivity summaries are retained with the generated results. Their figure links can be added after confirming the exact filenames in `results/figures/`.

**Graph-level metrics**

- [Mean weighted clustering](results/figures/graph_mean_clustering.png)
- [Global efficiency](results/figures/graph_global_efficiency.png)
- [Modularity](results/figures/graph_modularity.png)
- [Node strength](results/figures/graph_node_strength.png)
- [Example functional networks](results/figures/graph_network_examples.png)

### 4. Phase-amplitude coupling

The PAC stage generates channel-level comodulograms and aggregate frequency summaries. Add the preferred aggregate figure here after confirming its exact filename in `results/figures/`.

Additional PAC validation and sensitivity figures:

- Surrogate analysis: see the PAC surrogate figures in `results/figures/`.
- [Sampling-rate comparison](results/figures/pac_robustness_sampling_comparison.png)
- [Threshold sensitivity](results/figures/pac_robustness_threshold_sensitivity.png)
- [Waveform/harmonic comparison](results/figures/pac_robustness_harmonic_comparison.png)
- [Integrated robustness summary](results/figures/pac_robustness_summary.png)

### 5. Phase-related high-amplitude events

**Event detection examples**

![PAC event detection examples](results/figures/pac_event_detection_examples.png)

[Open event detection figure](results/figures/pac_event_detection_examples.png)

Additional event-related figures:

- [Event raster](results/figures/pac_event_raster.png)
- [Event phase distributions](results/figures/pac_event_phase_histograms.png)
- [Polar phase distributions](results/figures/pac_event_polar_plots.png)
- [Surrogate distributions](results/figures/pac_event_surrogate_distributions.png)
- [Event phase progression](results/figures/pac_event_phase_progression_polar.png)
- [Circular phase differences](results/figures/pac_event_phase_differences_polar.png)
- [Phase progression: mean resultant length](results/figures/pac_event_phase_progression_mrl.png)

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
│   └── processed/           # Intermediate data (only if selected for release)
├── results/
│   ├── figures/             # Selected figures and diagnostic plots
│   ├── tables/              # CSV summaries and tabular outputs
│   └── ...                  # Other generated outputs, where relevant
├── report/                  # Project report and supporting documentation
└── references/              # Bibliography and methodological references
```

The exact contents may evolve as the repository is prepared for publication. Large raw data files and redundant intermediate arrays should not be committed.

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

Do not commit private data, large raw recordings, credentials, or temporary files. Before publishing, verify every relative figure link in this README against the actual contents of `results/figures/`.

## References

The source dataset is available through the [DANDI Archive](https://dandiarchive.org/) under identifier **000253**. Method-specific references should be listed in `references/` and cited in the project report using a consistent citation style.
