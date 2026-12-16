# DataMind AI – Smart Data Intelligence & Prediction Platform

> **Make Data Think**

**Live Demo:** https://2uzhwhxvnvfgzdzddnm7wc.streamlit.app

---

## Introduction

**DataMind AI** is a full-stack, interactive tabular data intelligence and machine learning platform built with Python and Streamlit. It lets any visitor upload a CSV or Excel workbook (up to 20 MB) and walk through an end-to-end analytics pipeline—from validation and cleaning to exploratory visualizations, leak-free predictive modeling, anomaly detection, and deterministic insights—without writing a single line of code.

## Problem

Non-technical analysts and data teams often juggle fragmented spreadsheets and ad-hoc scripts to inspect data quality, build quick baseline models, and spot outliers. Many quick prototypes either hardcode metrics, leak test data during preprocessing, or crash with tracebacks on imperfect real-world files.

## Objectives

- Work reliably on **any valid tabular CSV or Excel file** (not a hardcoded demo).
- Enforce **leak-free ML** by fitting imputation, scaling, and encoding strictly on training splits.
- Handle edge cases (empty, corrupt, single-column, all-missing, tiny datasets) with clear messages.
- Provide deterministic, rule-based insights derived solely from calculated statistics (no LLM/API keys).

## Features

- **8-Page Interactive Workspace**: Home, Data Upload, Data Cleaning, Data Analysis, Prediction, Anomaly Detection, Smart Insights, and About Project.
- **Multi-Format Upload**: CSV (with encoding fallback) and Excel `.xlsx` with sheet selection, plus a built-in sample dataset (`data/sample.csv`).
- **Interactive Data Cleaning**: Configurable missing-value imputation, duplicate removal, dtype inference, before/after delta cards, and cleaned CSV download.
- **Exploratory Data Analysis**: Mean, median, mode, min, max, std dev, correlation heatmap, and Plotly Histogram, Scatter, Box, Bar, and Trend charts.
- **Auto-ML Prediction**: Auto-detects regression vs. classification, drops ID-like columns, compares 2 models against a baseline, plots feature importance, and provides a live prediction form.
- **Anomaly Detection**: Isolation Forest with adjustable contamination sensitivity, row-level driver explanations, scatter map, and CSV export.
- **Rule-Based Smart Insights**: Actionable findings on missingness, duplicates, skewness, correlations, category dominance, anomalies, and model lift.

## Tech Stack

- **Frontend / App Framework**: Streamlit
- **Data Processing**: Pandas, NumPy, openpyxl
- **Machine Learning & Anomaly Detection**: Scikit-learn
- **Visualization**: Plotly
- **Testing**: pytest, Streamlit `AppTest`

## Architecture & Workflow Diagram

```mermaid
flowchart LR
    A[Upload CSV/Excel] --> B[Validate Size & Schema]
    B --> C[Clean Missing/Duplicates/Dtypes]
    C --> D[Analyze Stats & Charts]
    D --> E[Predict: Baseline + 2 Models]
    E --> F[Detect Anomalies: Isolation Forest]
    F --> G[Rule-Based Smart Insights]
    G --> H[Download Cleaned / Flagged CSV]
```

## What I Built in Each Module

- `app.py`: 8-page Streamlit UI, `session_state` lifecycle & reset on new uploads, `@st.cache_data` caching, Plotly charts, and CSV download buttons.
- `src/data.py`: File-size (20 MB) and schema validation, CSV/Excel loading with sheet discovery, health checks, summary profiling, and configurable cleaning.
- `src/ml.py`: ID-column detection, regression/classification auto-detection, leak-free `ColumnTransformer` + `Pipeline`, baseline vs. 2-model evaluation, feature importance aggregation, and single-row inference.
- `src/anomaly.py`: Isolation Forest pipeline with `SimpleImputer` + `StandardScaler` and z-score-based human-readable anomaly reasons.
- `src/insights.py`: Deterministic rule engine producing severity-tagged findings and recommendations from calculated dataset, anomaly, and ML metrics.
- `tests/`: Unit and `AppTest` integration tests covering CSV, Excel, cleaning, ML, anomalies, invalid/empty files, and all 8 pages.

## Setup & Run Locally

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the test suite
pytest -v

# 4. Start the Streamlit app
streamlit run app.py
```

## Deployment Steps (Streamlit Community Cloud)

1. Push this repository to GitHub (ensure `.venv`, `__pycache__`, and secrets are excluded via `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and main file path `app.py`.
4. Click **Deploy** and verify the live public URL.

## Screenshots

Place screenshots of the running app in `screenshots/` and link them here:

- `screenshots/home.png` – Home & Live Metrics
- `screenshots/analysis.png` – Data Analysis & Correlation Heatmap
- `screenshots/prediction.png` – Model Comparison & Feature Importance

## Future Work

- Support time-series forecasting models and cross-validation folds.
- Add batch CSV prediction upload & download.
- Export full HTML/PDF summary reports.

## Author

**Aryan Raj Singh**  
GitHub: https://github.com/aaryanraj2601
