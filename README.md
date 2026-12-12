# InsightFlow AI

**AI-Powered Business Intelligence Platform** built with Python, Streamlit, Pandas, Plotly, SQLite, ReportLab, and the Google Gemini API.

InsightFlow AI enables non-technical and business users to upload CSV or Excel datasets, inspect data quality, explore interactive dashboards, ask natural-language analytical questions, detect statistical anomalies, and export executive PDF and CSV reports—while keeping all numerical calculations grounded in local Pandas execution.

---

## Problem Statement

Business teams frequently work with spreadsheet exports (`.csv`, `.xlsx`) without access to dedicated BI engineering or SQL pipelines. Traditional chatbots can hallucinate numbers when asked to analyze raw spreadsheets, while manual spreadsheet analysis is slow, error-prone, and lacks automated outlier detection.

## Project Objectives

- Provide an intuitive, SaaS-style self-service analytics workspace for CSV and Excel datasets.
- Combine **LLM-assisted natural-language understanding** (Gemini) with **deterministic local computation** (Pandas) so numerical answers are never fabricated.
- Enforce strict security boundaries: no `eval()`, no `exec()`, no AI-generated SQL, allowlist-validated query plans, and schema-only context sharing.
- Surface actionable statistical summaries, interactive Plotly visualizations, IQR/Z-score anomaly detection, and downloadable executive reports.

---

## Key Features

- **Data Upload, Validation & Profiling (`app.py`, `3_Data_Explorer.py`)**
  - Drag-and-drop `.csv` (with automatic `utf-8` / `utf-8-sig` / `cp1252` / `latin-1` encoding fallback) and `.xlsx` upload up to 20 MB.
  - Non-destructive validation for empty datasets, empty rows/columns, duplicate records, missing values, and automatic detection of numeric, categorical, and date-like columns.
  - Includes a built-in synthetic sample sales dataset (`data/sample_sales.csv`) for immediate testing.
- **Interactive BI Dashboard (`1_Dashboard.py`)**
  - Dataset-agnostic dynamic KPI cards, numeric metrics (excluding ID-like totals), categorical leaders, and date ranges.
  - Live categorical, date-range, and numeric-range filters operating on a copy of the dataset.
  - Interactive Plotly Express charts (Bar, Line, Pie, Scatter, Histogram, Box) with automatic column recommendations and compatibility checks.
  - Integrated IQR Anomaly Overview and **Automated AI Insights** (Executive Summary, Key Findings, Positive Trends, Areas of Concern, Suggested Actions, and Data Limitations).
- **Gemini-Powered AI Data Analyst (`2_AI_Analyst.py`)**
  - Translates natural-language questions into a structured JSON query plan (`QueryPlanSchema`), validates every operation and column against allowlists, and executes calculations locally via Pandas.
  - Displays the interpreted operation, expandable JSON query plan, calculated answer, result table, Plotly chart, CSV export, and separate AI business explanation.
- **Statistical Anomaly Detection (`4_Anomaly_Detection.py`)**
  - Supports **Interquartile Range (IQR)** with adjustable multiplier and **Z-score** with adjustable threshold.
  - Visualizes Normal vs. Unusual values with boundary lines, explains why each record was flagged, allows CSV export, and displays the statistical anomaly disclaimer.
- **Reports & SQLite Query History (`5_Reports.py`)**
  - Persists AI Analyst question metadata (`timestamp`, `dataset_name`, `question`, `operation`, `status`, `result_summary`) in SQLite without storing API keys or datasets.
  - Exports statistical summaries, active datasets, and query history as CSV, and generates formatted **PDF Executive Reports** via ReportLab.

---

## Technology Stack

| Technology | Role in InsightFlow AI |
| :--- | :--- |
| **Python 3.14** | Core application runtime and modular backend logic. |
| **Streamlit** | Multi-page SaaS web interface, file uploader, forms, and cross-page `session_state`. |
| **Pandas & NumPy** | Local dataset loading, validation, profiling, filtering, aggregations, correlations, and outlier math. |
| **Plotly Express** | Interactive, dark-themed business charts (Bar, Line, Pie, Scatter, Histogram, Box, Anomaly scatter). |
| **Google Gemini API (`google-genai`)** | Natural-language query planning (structured JSON) and plain-language explanations of verified Pandas outputs. |
| **SQLite (`sqlite3`)** | Lightweight local persistence for AI Analyst query history metadata (`data/insightflow.db`). |
| **OpenPyXL** | Reading `.xlsx` Excel workbooks into Pandas DataFrames. |
| **ReportLab** | Generating structured, executive-ready PDF reports in memory. |
| **Pytest** | Automated unit, integration, and Streamlit `AppTest` verification suite. |

---

## Architecture Diagram

```mermaid
flowchart TD
    User["Business User (Streamlit UI)"] --> Upload["Data Ingestion & Profiling\n(file_loader, validator, profiler)"]
    Upload --> State["Streamlit session_state\n(Preserved DataFrame & Profile)"]
    State --> Dash["Interactive Dashboard\n(kpi_engine, chart_engine)"]
    State --> Anom["Anomaly Detector\n(IQR & Z-Score)"]
    User --> Question["Natural-Language Question"]
    Question --> Planner["Gemini Query Planner\n(Compact Schema Only -> JSON Plan)"]
    Planner --> Validator["Query Validator\n(Allowlist & Column/Type Checks)"]
    Validator --> Executor["Local Pandas Query Executor\n(Deterministic Calculations)"]
    State --> Executor
    Executor --> Insight["Gemini Insight Generator\n(Explains Verified Results Only)"]
    Executor --> DB["SQLite Repository\n(Query History Metadata)"]
    Dash --> Export["CSV & ReportLab PDF Exporter"]
    Anom --> Export
    Insight --> Export
    DB --> Export
```

---

## Project Folder Structure

```text
InsightFlow-AI/
├── app.py                          # Home page: upload, validation, profiling overview
├── config.py                       # Environment & app configuration
├── pytest.ini                      # Pytest root path configuration
├── requirements.txt                # Python dependencies
├── .env.example                    # Template for GEMINI_API_KEY and GEMINI_MODEL
├── .gitignore                      # Excludes .env, .venv, local uploads, and SQLite DBs
├── assets/
│   └── style.css                   # Dark navy, white, and blue-accent SaaS styles
├── data/
│   └── sample_sales.csv            # 165-row synthetic sample sales dataset for testing
├── pages/
│   ├── 1_Dashboard.py              # Interactive filters, KPIs, Plotly charts & AI insights
│   ├── 2_AI_Analyst.py             # Natural-language analyst powered by JSON query plans
│   ├── 3_Data_Explorer.py          # Interactive dataset preview, profiling & statistics
│   ├── 4_Anomaly_Detection.py      # IQR & Z-score outlier detection and CSV export
│   └── 5_Reports.py                # Executive PDF report, CSV exports & SQLite history
├── src/
│   ├── ai/
│   │   ├── gemini_client.py        # Safe Google Gen AI SDK client wrapper
│   │   ├── query_planner.py        # Compact schema builder & structured JSON planner
│   │   ├── query_validator.py      # Operation, column, filter & type allowlist validator
│   │   └── insight_generator.py    # Explanations & executive insights from Pandas stats
│   ├── analytics/
│   │   ├── kpi_engine.py           # Dataset-agnostic KPIs, filters & summaries
│   │   ├── chart_engine.py         # Plotly Express chart engine & anomaly scatter plots
│   │   └── anomaly_detector.py     # IQR and Z-score anomaly detection engine
│   ├── database/
│   │   ├── db.py                   # SQLite connection manager & schema initialization
│   │   └── history_repository.py   # Query history CRUD operations
│   ├── ingestion/
│   │   ├── file_loader.py          # Safe CSV & Excel loader with encoding fallback
│   │   ├── validator.py            # Non-destructive dataset quality & type checks
│   │   └── profiler.py             # Column & statistical dataset profiler
│   ├── processing/
│   │   └── query_executor.py       # Local Pandas executor for validated query plans
│   └── utils/
│       ├── session.py              # Cross-page Streamlit session_state helpers
│       ├── export.py               # CSV and ReportLab PDF report exporters
│       └── ui.py                   # Shared theme, sidebar, uploader & KPI UI helpers
└── tests/
    ├── test_ingestion.py           # File loading, validation & profiling tests
    ├── test_app_stage2.py          # Home & Data Explorer AppTest suite
    ├── test_dashboard.py           # KPI, filter, chart & Dashboard AppTest suite
    ├── test_ai_analyst.py          # Planner, validator, executor & AI Analyst tests
    ├── test_stage5.py              # Anomaly detection & automated insights tests
    └── test_stage6_integration.py  # End-to-end workflow, PDF & Reports AppTest suite
```

---

## Installation & Setup (macOS)

1. **Navigate to the project directory:**
   ```bash
   cd /Users/HP-K/InsightFlow-AI
   ```
2. **Create and activate a Python virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your Gemini API key (either `GEMINI_API_KEY` or `GOOGLE_API_KEY`):
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```
   *(The upload, profiling, dashboard, anomaly detection, and PDF/CSV export features also work offline without an API key.)*

---

## How to Run the Application

```bash
source .venv/bin/activate
streamlit run app.py
```

To run the automated test suite:

```bash
.venv/bin/pytest -v
```

---

## Example Questions for the AI Analyst

Once `data/sample_sales.csv` (or your own dataset) is loaded, try asking:

1. `Which product generated the highest total sales?`
2. `Compare average profit across regions.`
3. `Show monthly sales trends.`
4. `Find the top five products by quantity sold.`
5. `Which category has the highest average sales?`
6. `Calculate the correlation between sales and profit.`
7. `Show missing values in each column.`
8. `What is the average salary of employees?` *(Demonstrates missing-column clarification)*

---

## Screenshots (Placeholders)

> Add screenshots after running the app locally and capturing your favorite views:
> - `docs/screenshots/home_upload.png` — Home & Dataset Profiling
> - `docs/screenshots/dashboard.png` — Interactive BI Dashboard & Automated Insights
> - `docs/screenshots/ai_analyst.png` — Gemini AI Data Analyst & Query Plan
> - `docs/screenshots/anomaly_detection.png` — IQR / Z-Score Anomaly Detection
> - `docs/screenshots/reports.png` — Executive PDF & SQLite Query History

---

## Security Considerations

- **No `eval()` or `exec()`:** AI outputs are never executed as Python code or SQL.
- **Allowlist Query Validation:** Every Gemini query plan is validated against `ALLOWED_OPERATIONS`, `ALLOWED_AGGREGATIONS`, `ALLOWED_FILTER_OPERATORS`, column existence, and data types before Pandas runs.
- **Privacy-Safe Context:** Only compact schema summaries and low-cardinality safe examples are sent to Gemini—never entire datasets or sensitive row-level fields.
- **Secret Hygiene:** API keys are loaded from `.env` / environment variables / `st.secrets` and excluded via `.gitignore`; keys are never logged, printed in UI errors, or stored in SQLite.
- **Non-Destructive Processing:** Original uploaded DataFrames in `st.session_state["df"]` are preserved untouched; filters and analysis operate on copies.

---

## Future Improvements

- Optional safe data-cleaning actions (e.g., user-approved duplicate removal or missing-value imputation on a working copy).
- Multi-sheet Excel workbook selector.
- Optional legacy `.xls` support via `xlrd` if needed.
- Embedding Plotly chart images directly inside the ReportLab PDF export.
