# EEG Signal Analysis and Demo Assets

This repository contains a compact EEG analysis workflow plus two visualization/demo generators:

- A full single-channel signal analysis pipeline from Excel input
- A simulated EEG artifact demonstration figure
- A class-imbalance explanation diagram and methods table

The project is organized so that running scripts under `src/app/analysis/` writes figures/tables into `src/app/results/`.

## What This Project Does

### 1) Core signal pipeline (`signal_analysis.py`)

- Loads single-channel data from `src/dataset/Data.xlsx`
- Denoises the signal with:
  - 50 Hz notch filter
  - 0.5-40 Hz Butterworth bandpass filter
- Visualizes time and frequency domains
- Splits data into 5-second segments
- Computes Hjorth features per segment:
  - Activity
  - Mobility
  - Complexity
- Runs statistical testing:
  - Odd vs even segments (Welch t-test or Mann-Whitney U based on normality)
  - Across Hjorth parameters (Friedman + pairwise Wilcoxon with Holm correction)

### 2) EEG artifact demo (`generate_eeg_artifacts_demo.py`)

- Simulates clean EEG + blink + EMG + 50 Hz line noise
- Applies basic filtering (notch + bandpass)
- Saves a multi-panel comparison figure

### 3) Like/dislike imbalance assets (`generate_eeg_imbalance_assets.py`)

- Generates a practical class-imbalance methods table (CSV)
- Generates a cause-and-mitigation diagram (PNG)

## Repository Layout

```text
src/
  app/
    analysis/
      signal_analysis.py
      generate_eeg_artifacts_demo.py
      generate_eeg_imbalance_assets.py
    results/
      figures/
      tables/
  dataset/
    Data.xlsx
README.md
```

## Requirements

- Python 3.9+
- pip

Install dependencies:

```bash
python -m pip install --user numpy pandas scipy matplotlib seaborn statsmodels openpyxl
```

## Quick Start

Run from the project root:

```bash
# Core analysis pipeline
python src/app/analysis/signal_analysis.py

# Artifact demonstration figure
python src/app/analysis/generate_eeg_artifacts_demo.py

# Imbalance diagram + methods table
python src/app/analysis/generate_eeg_imbalance_assets.py
```

## Outputs

### Figures (`src/app/results/figures`)

- `part_a_time_frequency_raw.png`
- `part_b_denoising_comparison.png`
- `average_segment_waveform.png`
- `hjorth_odd_even_boxplots.png`
- `eeg_artifacts_demo.png`
- `eeg_imbalance_like_dislike_diagram.png`
- `eeg_small_n_feature_selection_diagram.png` (if already generated in your local workspace)

### Tables (`src/app/results/tables`)

- `denoised_signal.csv`
- `hjorth_per_segment.csv`
- `statistical_summary.json`
- `eeg_imbalance_methods_table.csv`
- `eeg_small_n_feature_model_table.csv` (if already generated in your local workspace)

## Key Data Assumptions (Core Pipeline)

- Sampling rate: 128 Hz
- Segment duration: 5 seconds
- Expected total duration: 190 seconds
- Expected samples: 24,320

If the input length differs, the script warns and still processes available data.

## Reproducibility Notes

- All outputs are written to `src/app/results/`.
- The core pipeline exports both intermediate-style data (`denoised_signal.csv`) and statistical summaries (`statistical_summary.json`).
- A fixed random seed is used in the artifact simulation for repeatable demo output.

## Troubleshooting

- `FileNotFoundError` for dataset:
  - Ensure `src/dataset/Data.xlsx` exists.
- Missing Python packages:
  - Re-run the pip install command above.
- Headless/server environment without display:
  - Matplotlib file saving is already used; scripts should still export PNGs.

