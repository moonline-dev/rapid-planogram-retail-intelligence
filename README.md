# RAPID — Planogram, Retail & Procurement Intelligence Platform

**Version 5.9.78 · Python / Streamlit · Portfolio project**

A local, multi-module decision-support application for retail category management, procurement and commercial analysis. It brings shelf planning, assortment scenarios, demand forecasting, inventory analysis, supplier performance and Joint Business Planning (JBP) into one Streamlit interface.

> **Project status:** Working analytical prototype, not a production-certified enterprise or ERP system. Outputs from optimization and forecasting are model-based scenarios, not guaranteed business outcomes.

## Explore the software (English documentation)

To understand **what the application does, how each module works and what business decisions it supports**, start with these documents:

- **[Full Software User Guide & SOP](docs/SOP.md)** — detailed step-by-step procedures for all eight workspaces, data loading, refresh, validation, interpretation, exports, troubleshooting and limitations.
- **[Business Case Studies](docs/BUSINESS_CASE_STUDIES.md)** — seven demonstration workflows for planogram optimization, assortment replacement, forecasting, promotion scenarios, supplier negotiations, lifecycle review and data synchronization.
- **[Data Requirements & Mapping Guide](docs/DATA_REQUIREMENTS.md)** — exact target columns, data-source separation and suggested IT integration requirements.

**Screenshots and recorded demonstrations:** These are not included yet; they should be captured from V5.9.78 with synthetic or publication-approved data. The written case studies describe workflows, **not verified business outcomes**.

## What it includes

| Area | Capabilities |
| --- | --- |
| **Planogram & shelf planning** | Current shelf checks, space utilization, facing recommendations and commercial-impact scenarios. |
| **Assortment & range review** | SKU comparisons, facing reallocation, candidate-product scenarios and range review indicators. |
| **Demand forecasting & inventory** | Historical-sales analysis, demand forecasts, reorder-policy explanations and stock-cover indicators. |
| **Commercial intelligence & promotions** | Revenue, gross-profit and margin analysis; price/promotion scenarios and category KPIs. |
| **Supplier management** | Supplier 360, performance and spend views, supplier research and negotiation scenarios. |
| **Joint Business Planning** | Supplier target drafts, cost-reduction scenarios, funding follow-up and target-versus-actual evidence tracking. |
| **Data Preparation Studio** | Excel/CSV column mapping, cleaning, validation, exception review and reusable profiles; optional SQL reporting-view access. |
| **Local data sync** | Linked Excel-file refresh on application startup and storage of last validated snapshots in SQLite. |

## Technology

Python · Streamlit · Pandas · NumPy · Matplotlib · Plotly · SQLite · Excel (`openpyxl`, `XlsxWriter`). Optional: SQLAlchemy / database driver for reporting views, and packages for supplier web research.

## Getting started

**Requirements:** Python 3.10+ and a virtual environment are recommended. The app runs locally in a web browser; Windows is the primary tested workflow.

```bash
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install and launch:

```bash
python -m pip install -r requirements.txt
python -m streamlit run Planogram_V5978_AutoSync.py
```

On Windows you can alternatively double-click **`Start_Planogram_V5978.bat`** after installing dependencies. Keep the terminal open while using the app.

### Providing data

This public repository intentionally **does not contain actual company datasets or saved database snapshots**.

1. Open **Data Preparation Studio** in the application.
2. Load an **authorized, preferably synthetic or anonymized Excel/CSV dataset**, or enter the path of a file you are permitted to access.
3. Choose the appropriate target (`Current Store Data` or `Historical Sales`), map columns and inspect validation results.
4. Publish only validated data. To enable automatic refresh of a linked Excel/CSV file, save its connection and cleaning profile.
5. Supplier/JBP Master is a separate, multi-sheet Excel source in this version. Configure it under the saved data connections section.

The application needs suitable product, sales and inventory attributes for specific modules. If a data source is missing, those analyses may be unavailable or use clearly identified fallback calculations. **Never interpret a fallback as a verified actual or forecast.**

### Refresh and storage

- Last validated data and connection metadata are kept in a **local SQLite database** outside the source directory (on Windows, under `%LOCALAPPDATA%\PlanogramOptimizer\data`).
- When the app starts, it can check saved file links. A manual refresh is also available.
- If a refresh fails validation, the last accepted snapshot is retained and a warning is shown.
- It does **not** continuously synchronize while closed or provide a multi-user database.
- Do not use shared/sensitive business information unless your organization has approved the environment and local data retention.

## Optional SQL reporting views

A read-only SQL reporting source can be configured through local Streamlit secrets, with an explicit allowlist of approved views. SQL connectivity is **configuration-dependent and has not been validated against a live company ERP**.

```bash
python -m pip install -r requirements-sql.txt
```

See [`examples/sql_secrets.example.toml`](examples/sql_secrets.example.toml). Copy the example to **`.streamlit/secrets.toml` locally**, then replace the placeholders using IT-approved, least-privilege credentials. **Never commit real credentials.**

For supplier web research dependencies:

```bash
python -m pip install -r requirements-research.txt
```

## Repository structure

```text
.
├── Planogram_V5978_AutoSync.py       # Streamlit application
├── assortment_engine_v5973.py        # Assortment/facing scenarios
├── data_prep_studio_v5977.py         # Data mapping, cleaning and validation
├── data_sync_v5978.py               # Local SQLite snapshots and file refresh
├── Start_Planogram_V5978.bat         # Windows launcher
├── requirements.txt                 # Core dependencies
├── requirements-sql.txt             # Optional SQL connection dependencies
├── requirements-research.txt        # Optional supplier research dependencies
├── tests/
│   └── test_v5978_autosync.py        # Offline regression checks
├── examples/
│   └── sql_secrets.example.toml      # SQL configuration example (no credentials)
├── docs/
│   ├── SOP.md                        # Full user guide & operating procedures
│   ├── BUSINESS_CASE_STUDIES.md      # Demonstration business workflows
│   └── DATA_REQUIREMENTS.md          # Source data and column mapping guide
├── v5977_function_fingerprints.json # Regression reference for legacy calculations
├── .gitignore                       # Excludes sensitive data and local artifacts
└── README.md                        # Project overview and documentation links
```

## Tests

Run offline regression checks:

```bash
python tests/test_v5978_autosync.py
```

These verify SQLite persistence, Excel source updates, preservation of a previously validated snapshot after a failed refresh, JBP workbook persistence, and legacy-function fingerprints. **They do not constitute a complete application, security or production integration test.**

## Known limitations and roadmap

- Some analysis depends on complete and sufficiently current sales, stock, price and supplier data.
- Live SQL/ERP integrations, scheduled background jobs and managed multi-user access are **not implemented as production features**.
- The Data Preparation Studio supports core mapping and validation, but is not a full replacement for Power Query (for example, advanced merges and unpivoting are not comprehensive).
- Supplier/JBP Master uses a separate multi-sheet Excel path; end-to-end transformation of the complete JBP workbook from SQL has not been implemented.
- Forecast accuracy, optimality and JBP funding realization require independent business validation and appropriate source data.

## Privacy and publication

No employer or client data, private supplier records, credentials, SQLite snapshots, executable builds or personal file paths are included in this repository. Before deploying or sharing a fork, review source files and configuration for information your organization considers confidential. Do not upload `.streamlit/secrets.toml` or workbooks containing nonpublic information.

**License:** No open-source license is granted by this repository by default. Rights and reuse permissions must be clarified by the owner before third-party reuse.
