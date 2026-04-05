# Stock Weather Impact Analysis

A modular Python course project for analyzing the relationship between weather conditions and stock price movement, with both baseline machine-learning models and an LSTM sequence model.

## Overview

This repository was refactored from notebook-based coursework into a cleaner Python package structure for GitHub upload, reproducible experiments, and later maintenance. The dataset for the project is publicly hosted on Hugging Face, so the repository no longer needs to bundle large CSV files directly inside the codebase.

## Dataset Source

Public dataset repository: `Zhangqingyue127/weather-stock-prediction-data`

The repository contains three useful sections:
- `Raw Crawled Data/`: original stock and weather CSV files
- `Data Preprocessing/`: cleaned feature tables, balanced datasets, PCA outputs, and summary files
- `Sliding Window Segmented Train & Test Datasets/`: rolling train/test CSV splits for modeling

## Repository Structure

```text
stock-weather-impact-analysis-refactored/
├─ src/stock_weather/
│  ├─ analysis/         # Correlation analysis and leakage checks
│  ├─ data/             # Raw data preparation, rolling splits, and Hugging Face sync helpers
│  ├─ features/         # Feature cleaning, selection, and sequence generation
│  ├─ models/           # Baseline ML models and LSTM model builder
│  ├─ pipelines/        # End-to-end runnable pipelines
│  ├─ utils/            # IO helpers and project path helpers
│  └─ visualization/    # Plotting utilities
├─ scripts/             # Command-line entry points
├─ data/
│  ├─ raw/
│  ├─ processed/
│  └─ external/
├─ outputs/
├─ models/
└─ archive/notebooks_original/
```

## Installation

```bash
pip install -r requirements.txt
```

Optional editable install:

```bash
pip install -e .
```

## Quick Start

### 1. Download the dataset from Hugging Face

Download everything needed for the project:

```bash
python scripts/download_hf_data.py
```

Only download processed modeling files:

```bash
python scripts/download_hf_data.py --skip-raw-data
```

Only download the raw crawled files:

```bash
python scripts/download_hf_data.py --skip-data-preprocessing --skip-rolling-splits
```

### 2. Run the main experiments

Run the baseline pipeline:

```bash
python scripts/run_baselines.py --processed-dir data/processed --output-dir outputs/baselines
```

Run the LSTM pipeline:

```bash
python scripts/run_lstm.py --processed-dir data/processed --output-dir outputs/lstm
```

Run correlation analysis on the processed balanced datasets:

```bash
python scripts/run_correlation_analysis.py --train data/processed/train_set_fine_grained_balanced.csv --test data/processed/test_set_fine_grained_balanced.csv --output-dir outputs/correlation
```

### 3. Optional: rebuild processed data from raw CSV files

```bash
python scripts/run_data_preparation.py --stock data/raw/sh_core_stocks_20y_20251215.csv --weather data/raw/duandian_data.csv --output-dir data/processed
```

## Main Modules

- `data.prepare`: merge raw stock and weather data, engineer features, and export rolling train/test splits
- `data.hf_hub`: download and synchronize the project dataset from Hugging Face
- `analysis.correlation`: inspect weather variables and their relationship with returns
- `models.baselines`: Logistic Regression, Random Forest, XGBoost, and LightGBM
- `models.lstm_classifier`: LSTM architecture for sequence classification
- `visualization.plots`: confusion matrix, feature importance, PR curve, and training history plots

## Notes

- The original notebooks are preserved in `archive/notebooks_original/` for reference.
- The processed Hugging Face files can be used directly for the baseline and LSTM pipelines.
- The raw Hugging Face files can be used to rerun the project-specific preprocessing pipeline from scratch.
