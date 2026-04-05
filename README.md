# Stock-Weather Impact Analysis

A data mining project on stock sensitivity prediction driven by weather factors, combining financial time-series modeling, feature engineering, and model interpretability.

## Overview

This project studies whether weather-related factors can help predict stock price movement directions for weather-sensitive stocks. Using daily weather observations in Shanghai and daily trading data for 30 leading stocks listed on the Shanghai Stock Exchange, the project builds a multi-model prediction framework that integrates stock technical indicators, weather-derived factors, and industry-weather interaction features.

The full workflow covers data crawling, data preprocessing, feature engineering, dimensionality reduction, baseline machine learning models, LSTM modeling, SHAP-based interpretability analysis, and data leakage inspection.

## Project Background

This repository is based on the final project for my **Data Mining** course during the **first semester of my junior year**. It was completed as a **three-person team project**, and I served as the **team leader**.

My main responsibilities included:
- crawling 20 years of stock and weather data
- handling missing values and outliers in the dataset
- performing feature dimensionality reduction
- building prediction models
- training models
- conducting SHAP-based visualization
- conducting data leakage visualization and inspection

## Research Goal

The goal of this project is to build a binary classification model that predicts whether a stock will go up or down under specific weather conditions.

The project focuses on three key questions:
1. Can weather factors provide useful auxiliary signals for stock movement prediction?
2. Do different industries respond differently to extreme weather conditions?
3. Can time-series models outperform traditional machine learning models on this task?

## Dataset

The dataset used in this project has been uploaded to Hugging Face:

**Hugging Face Dataset:**  
`Zhangqingyue127/weather-stock-prediction-data`

It includes:
- raw crawled weather data
- preprocessing outputs
- sliding-window train/test datasets

### Data Scope
- **Region:** Shanghai, China
- **Weather data period:** 2005-01-04 to 2024-12-15
- **Stock universe:** 30 leading Shanghai Stock Exchange stocks
- **Industries covered:** Energy, Infrastructure, Airline

### Prediction Setting
- Binary classification
- `1` = stock price goes up
- `0` = stock price goes down or stays flat

## Methodology

### 1. Data Collection
- Crawled long-range weather data with a breakpoint-resume mechanism
- Collected stock trading data aligned with the same time range
- Matched weather and stock data by date and stock code

### 2. Data Preprocessing
- date alignment across multiple sources
- invalid column filtering
- infinite value replacement
- missing value imputation
- outlier handling
- feature cleaning for modeling

### 3. Feature Engineering
The feature system includes three parts:
- **stock technical factors**
- **weather-derived factors**
- **industry-weather interaction factors**

Examples include:
- daily volatility
- moving average trend
- turnover rate
- temperature deviation
- extreme high temperature
- heavy rainfall
- continuous hot days
- industry-specific interaction terms

### 4. Feature Reduction
To improve feature quality and reduce redundancy, the project applies:
- correlation filtering
- VIF-based multicollinearity checking
- PCA dimensionality reduction

### 5. Models
The following models are compared:
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- LSTM

### 6. Evaluation
The main evaluation metrics are:
- Accuracy
- Precision
- Recall
- F1-score

A rolling time-series split is used to avoid leakage:
- **9 years for training**
- **1 year for testing**
- rolling forward by 1 year

## Main Results

Among all compared models, **LSTM achieved the best performance**.

| Model | Accuracy | Precision | Recall | F1-score |
|------|----------|-----------|--------|----------|
| Logistic Regression | 0.7439 | 0.7244 | 0.7424 | 0.7331 |
| Random Forest | 0.7472 | 0.7300 | 0.7411 | 0.7353 |
| XGBoost | 0.7489 | 0.7319 | 0.7424 | 0.7370 |
| LightGBM | 0.7510 | 0.7358 | 0.7411 | 0.7383 |
| **LSTM** | **0.8961** | **0.8849** | **0.8977** | **0.8912** |

The results suggest that:
- stock-weather relationships are highly nonlinear
- weather factors are useful auxiliary predictors
- time-series modeling brings a clear advantage over static models
- industry-specific weather sensitivity matters

## Interpretability

To improve interpretability, this project includes:
- PCA component importance analysis
- SHAP feature importance visualization
- SHAP summary plots
- data leakage inspection based on feature-label correlation

The interpretability results show that:
- stock trading features are the core predictive drivers
- weather-related variables also contribute meaningful auxiliary information
- the impact of weather factors differs across industries

## Repository Structure

```text
stock-weather-impact-analysis/
├── data/
│   ├── raw/
│   └── processed/
├── scripts/
│   ├── download_hf_data.py
│   ├── run_data_preparation.py
│   ├── run_correlation_analysis.py
│   ├── run_baselines.py
│   └── run_lstm.py
├── src/
│   └── stock_weather/
│       ├── analysis/
│       ├── data/
│       ├── features/
│       ├── models/
│       ├── pipelines/
│       └── visualization/
├── outputs/
├── archive/
│   └── notebooks_original/
├── README.md
├── requirements.txt
└── pyproject.toml
````

## Installation

```bash
pip install -r requirements.txt
```

## Data Download

To download the dataset from Hugging Face:

```bash
python scripts/download_hf_data.py
```

Optional examples:

```bash
python scripts/download_hf_data.py --skip-raw-data
python scripts/download_hf_data.py --skip-data-preprocessing --skip-rolling-splits
```

## Run the Project

### Run baseline models

```bash
python scripts/run_baselines.py --processed-dir data/processed --output-dir outputs/baselines
```

### Run the LSTM model

```bash
python scripts/run_lstm.py --processed-dir data/processed --output-dir outputs/lstm
```

### Run correlation analysis

```bash
python scripts/run_correlation_analysis.py
```

## Key Contributions

This project contributes a complete data mining pipeline for stock sensitivity prediction under weather conditions, including:

* long-horizon financial and weather data integration
* multi-source preprocessing and feature engineering
* nonlinear and time-series model comparison
* SHAP-based explainability analysis
* data leakage inspection
* industry-aware weather-stock interaction modeling

## Limitations and Future Work

Current limitations include:

* lack of macroeconomic and policy-related external features
* limited treatment of spatial weather heterogeneity
* relatively low proportion of extreme weather samples
* single-stock modeling without graph-based market relations

Possible future directions:

* introduce macroeconomic and sentiment features
* extend to more regions and broader stock universes
* incorporate graph neural networks
* build spatiotemporal forecasting models
* deploy a real-time decision support system

## Acknowledgment

This repository is adapted from our course project report for **Data Mining** and reorganized into a cleaner GitHub-friendly codebase for reproducibility, presentation, and future extension.

```

如果你要，我下一条可以直接继续给你一版 **更像 GitHub 科研项目首页风格的精简版 README**，会更适合放在仓库首页展示。
```
