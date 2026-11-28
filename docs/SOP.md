# Planogram Optimizer V5.9.78
## Software User Guide & Standard Operating Procedures (SOP)

**Product:** Retail & Procurement Intelligence Platform  
**Application build:** V5.9.78 AutoSync  
**Document type:** Functional user manual, operating procedures and analytical controls  
**Audience:** Retail/category managers, procurement analysts, supply-chain planners, commercial analysts, project reviewers and technical evaluators  
**Status:** Portfolio prototype documentation — not a company-approved production SOP  
**Source of truth:** `Planogram_V5978_AutoSync.py`, `data_prep_studio_v5977.py`, `data_sync_v5978.py` and `assortment_engine_v5973.py`

> **Read this first.** This software provides analytical and scenario-based decision support. It does **not** make approved purchase, pricing, supplier or store-layout decisions. Forecasts, hypothetical gains, draft JBP targets and other modeled outcomes must be reconciled with authorized business data and approved by the appropriate decision maker. The public repository intentionally excludes private business data.

---

## Table of contents

1. [Purpose and operating principles](#1-purpose-and-operating-principles)
2. [Application architecture and navigation](#2-application-architecture-and-navigation)
3. [Installation and launch](#3-installation-and-launch)
4. [Data inputs and business definitions](#4-data-inputs-and-business-definitions)
5. [SOP 01 — Data Preparation Studio](#5-sop-01--data-preparation-studio)
6. [SOP 02 — Saved sources, refresh and SQLite](#6-sop-02--saved-sources-refresh-and-sqlite)
7. [SOP 03 — Planogram and shelf corrections](#7-sop-03--planogram-and-shelf-corrections)
8. [SOP 04 — Assortment and shelf optimization](#8-sop-04--assortment-and-shelf-optimization)
9. [SOP 05 — Commercial Intelligence and forecasting](#9-sop-05--commercial-intelligence-and-forecasting)
10. [SOP 06 — Promotion and smart-margin scenarios](#10-sop-06--promotion-and-smart-margin-scenarios)
11. [SOP 07 — Range Review](#11-sop-07--range-review)
12. [SOP 08 — Product Lifecycle / NPD](#12-sop-08--product-lifecycle--npd)
13. [SOP 09 — Supplier / JBP](#13-sop-09--supplier--jbp)
14. [SOP 10 — Supplier Research](#14-sop-10--supplier-research)
15. [Reporting and evidence control](#15-reporting-and-evidence-control)
16. [Quality assurance and calculations](#16-quality-assurance-and-calculations)
17. [Troubleshooting](#17-troubleshooting)
18. [Security, permissions and limitations](#18-security-permissions-and-limitations)
19. [End-to-end operator checklist](#19-end-to-end-operator-checklist)
20. [Glossary](#20-glossary)

---

## 1. Purpose and operating principles

### 1.1 Objective

Planogram Optimizer integrates retail assortment, shelf-space planning, commercial analysis, forecasting, inventory indicators, promotion scenario modeling, supplier evaluation, JBP planning and source-data preparation into a local Python/Streamlit application.

The operational sequence is:

```mermaid
flowchart LR
    A[Approved source data] --> B[Map, clean and validate]
    B --> C[Publish validated snapshots]
    C --> D[Select store, category and scope]
    D --> E[Analyze and simulate]
    E --> F[Inspect evidence and limitations]
    F --> G[Export for human review]
```

### 1.2 Principles

- **Source separation:** Current Store Data supports the physical planogram; Historical Sales supports dated trend/forecast analyses; Supplier/JBP Master remains an independent multi-sheet workbook.
- **Quality before publication:** Inspect required fields, row acceptance, exception reasons and Store/Category coverage before using prepared data.
- **Scenario vs actual:** Distinguish observed sales, inventory and invoices from estimated demand, run-rate extrapolations, draft plans and supplier funding requests.
- **No automatic operational execution:** Recommendations are for human review; the app does not directly alter an ERP, a supplier contract or an approved store planogram.
- **Approved information only:** Use permitted synthetic, anonymized or organization-approved datasets; keep credentials and sensitive workbooks out of the public repository.

### 1.3 Suggested roles

| Role | Responsibility |
| --- | --- |
| Data preparer | Source selection, mapping, data validation and exception resolution. |
| Category/space planner | Shelf geometry, facing rules, planogram and range scenario review. |
| Commercial analyst | Sales/margin/forecast interpretations and scenario assumptions. |
| Buyer / supplier manager | Supplier evidence, draft negotiation cases and JBP actions. |
| IT / data owner | Approval of source access, read-only SQL views, local storage and refresh arrangements. |
| Business approver | Independent confirmation before implementing real-world changes. |

---

## 2. Application architecture and navigation

### 2.1 Navigation menu

The **Workspace** menu contains eight entries:

| Workspace | Main purpose |
| --- | --- |
| **Planogram** | Current shelf corrections and separate assortment/shelf scenarios. |
| **Commercial Intelligence** | Revenue, gross profit, trend, forecasting, inventory and growth analysis. |
| **Promo Intelligence** | Manual promotions, historical promotional performance and Smart Margin Optimizer. |
| **Range Review** | SKU assortment decision signals and explanations. |
| **Product Lifecycle / NPD** | Lifecycle stages, launch evidence and product-development review. |
| **Supplier / JBP** | Supplier 360, negotiation scenarios, purchasing/funding evidence and JBP drafts. |
| **Supplier Research** | Source-linked prospective supplier discovery and provisional shortlists. |
| **Data Preparation Studio** | Connect, map, clean, validate, publish and register source-data links. |

### 2.2 Implementation

- **Interface:** Streamlit in a local browser.
- **Data processing:** Pandas/NumPy; plotting and Excel export packages.
- **Last-validated storage:** Local SQLite database, with optional linked-file refresh when the application opens and manual refresh through the UI.
- **Optional SQL:** An IT-configured, read-only, allowlisted reporting-view source. This is not a verified production ERP integration.
- **Supplier Research:** Web-source discovery and Excel research log, independent of the JBP financial source.

### 2.3 Input separation

```mermaid
flowchart TD
  A[Current Store Data: SKU snapshot] --> P[Planogram / Range / Commercial]
  B[Historical Sales: dated SKU history] --> Q[Forecast / Trend / Lifecycle]
  C[Supplier/JBP Master: multi-sheet workbook] --> R[Supplier / JBP]
  D[Shelf Master: geometry] --> P
  E[Candidate SKU file: optional] --> P
  F[Supplier research web sources] --> S[Provisional supplier research log]
  G[Data Preparation Studio] --> A
  G --> B
```

**Do not place a JBP Master file into the Current Store Data input simply because both contain a `Planogram Data` worksheet.** The sources serve different purposes and have separate connection mechanisms.

---

## 3. Installation and launch

### 3.1 Preconditions

- Python **3.10+** (recommended), access to a local terminal and a browser.
- The files in this repository kept together in a working directory.
- Access to an authorized sample workbook or approved reporting data.
- An optional virtual environment to isolate packages.

### 3.2 Installation

In the repository directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the application:

```powershell
python -m streamlit run Planogram_V5978_AutoSync.py
```

On Windows, `Start_Planogram_V5978.bat` is an alternative launcher after installing Python dependencies. Keep the command window open while working; closing it stops the Streamlit process.

### 3.3 Optional dependencies

```powershell
python -m pip install -r requirements-sql.txt
python -m pip install -r requirements-research.txt
```

Install these only if using the corresponding optional functions. SQL access additionally requires approved credentials, drivers and allowlisted views. Web research depends on external connectivity and public sites, so results and availability vary.

### 3.4 First-run checklist

1. Confirm the page title shows **Planogram Optimizer V5.9.78**.
2. Open **Data Preparation Studio** and check saved source status.
3. If no approved data is linked, configure a sample source before opening the analytical workspaces.
4. Confirm the **Current Store Data** source is independent of **Supplier/JBP Master**.
5. Verify the current store and category filters before interpreting figures.

---

## 4. Data inputs and business definitions

### 4.1 Primary input streams

| Input | Grain and content | Ingestion route | Used by |
| --- | --- | --- | --- |
| **Current Store Data** | One current snapshot row per `Store + Category + SKU`; quantity, pricing, margins, facings and stock parameters. | Original upload or validated Data Preparation Studio output. | Planogram and many commercial/supplier indicators. |
| **Historical Sales** | `Store + Category + SKU + Week_Start` observations, or daily transactions aggregated to weeks. | Original upload or validated Data Preparation Studio output. | Forecast, actual trends, lifecycle, promotion history. |
| **Supplier / JBP Master** | Multi-sheet XLSX with `Planogram Data`, `JBP Targets` and `JBP Action Plan`. | Independent sidebar upload or saved JBP path. | Supplier/JBP. |
| **Shelf Master** | `Store + Category + Shelf` plus shelf width, depth and height. | Optional sidebar upload. | Physical fit and planogram geometry. |
| **Candidate SKU file** | Candidate product/demand, cost and dimensions. | Optional upload in Planogram → Assortment & Shelf Optimization. | SKU additions and replacement tests. |
| **Supplier research sources** | Public company/product websites and evidence links. | Supplier Research workspace. | Provisional discovery; not approved supplier master. |

### 4.2 Mandatory target fields — Data Preparation Studio

**Current Store Data target** — `Store`, `Category`, `SKU`, `Product`, `Brand`, `Weekly_Units`, `Unit_Price`, `Unit_Cost`, `Gross_Margin_Pct`, `Current_Stock_Units`, `Safety_Stock_Units`, `Lead_Time_Days`, `Target_Stock_Weeks`, `Best_Before_Date`, `Current_Facings`, `Min_Facings`, `Max_Facings`, `Current_Shelf`.

**Historical Sales target** — `Store`, `Category`, `SKU`, `Week_Start`, `Units_Sold`. For daily transaction inputs, `Sales_Date` may be mapped and aggregated to weekly data using the transaction-grain option.

**Supplier Reference target (export only)** — `Supplier`. This is a simple reference export and **does not replace** the full annual Supplier/JBP Master workbook.

### 4.3 Useful additional fields

| Data area | Optional columns used by supported workflows |
| --- | --- |
| Current snapshot | `Supplier`, `Supplier_ID`, `Width_cm`, `Depth_cm`, `Height_cm`, `On_Order_Qty`, `ETA_Date`, `Launch_Date`, `Payment_Term_Days`, `Strategic_Priority`, `Promo_Flag`. |
| Historical sales | `Year`, `Week_No`, `Revenue`, `Promo_Flag`, `OOS_Days`, `Actual_Unit_Price`, `Base_Unit_Price`, `Ending_Stock_Units`, `Sales_Date`. |
| Shelf geometry | `Store`, `Category`, `Shelf`, `Width_cm`, `Depth_cm`, `Height_cm`. |

**Key conventions:** `Gross_Margin_Pct` is a fraction between **0 and 1**, for example `0.35` for 35%, rather than `35`. `Weekly_Units` is a snapshot weekly run-rate, not the same as a full dated sales history. Financial interpretation depends on consistent VAT, return and unit-cost definitions.

---

## 5. SOP 01 — Data Preparation Studio

**Workspace:** `Data Preparation Studio`  
**Objective:** Convert authorized Excel/CSV or read-only SQL views into validated Current Store Data or Historical Sales outputs, with reusable column mapping and cleaning settings.

### 5.1 Choose a data model and connection mode

1. Open **Data Preparation Studio**.
2. Under **Target data model**, choose **Current Store Data**, **Historical Sales** or **Supplier Reference (export only)**.
3. Under **Source**, choose one:
   - **Excel / CSV** — one-time upload; does not establish a saved automatic link.
   - **Linked Excel file (auto refresh)** — saved `.xlsx`/`.csv` path accessible to the machine running Streamlit.
   - **SQL reporting view** — an administrator-approved, allowlisted read-only view.
4. For Excel, select the correct **Worksheet**. A typical current source may use `Planogram Data`, while historical data may use `Weekly Sales`; choose according to the actual workbook rather than relying on a filename.
5. Inspect the preview and source-row count.

### 5.2 Column mapping

1. Expand **2. Column Mapping**.
2. Match each source column to the standardized target field.
3. Select **Ignore** for irrelevant source fields.
4. Confirm all required target fields are mapped exactly once.
5. For **Historical Sales**, verify that date and units are not accidentally mapped from current inventory or facing fields.

**Common error:** `Missing required mappings: Week_Start, Units_Sold` means the Historical Sales model is missing the weekly date and units fields. Do not publish a Current Store Data worksheet as Historical Sales to bypass this error.

### 5.3 Cleaning and transformations

Open **3. Cleaning & Transformation Rules**. Review:

- Trim whitespace in identifiers and text.
- Optional uppercase SKU/product identifiers, only if identifiers are case-insensitive in the source system.
- Explicit numerical locale: Conservative, European (`1.234,56`) or US (`1,234.56`). Ambiguous number formatting may be rejected.
- Date interpretation, including day-first formats.
- For history only: **Source is transaction/daily grain — aggregate into weekly sales** and **Normalize Week_Start to Monday**.
- Optional lookup enrichment. Note that lookup enrichment is not persisted as part of automatic refresh profiles in V5.9.78.

### 5.4 Validate and investigate exceptions

Review **4. Validate**:

| Validation indicator | Interpretation |
| --- | --- |
| **Input rows** | Source records received for the current preparation run. |
| **Accepted rows** | Records remaining after validation. |
| **Exception rows** | Invalid, ambiguous, duplicate or conflicting rows to review. |
| **Exact duplicates** | Identical repeated records excluded from the accepted result. |
| **Accepted data preview** | Standardized fields to be published/exported. |
| **Exception ledger** | Row-level reasons; available as CSV download when exceptions exist. |

Validation checks include required-field presence, dates, numeric formats, negative quantities where prohibited, facing constraints, margin fraction range and duplicate business keys. Historical weekly conflicts are quarantined rather than silently selecting one record.

**Decision gate:** Before publishing, confirm the record scope, reporting period, store/category coverage, prices and units. Resolve or explicitly acknowledge any exception rows for a **manual** publish. Saved **automatic** refresh registration requires **zero exception rows**.

### 5.5 Publish and export

1. Use **Download validated dataset (.xlsx)** if an audit copy is required.
2. Use **Download reusable cleaning profile (.json)** for reference.
3. For Current Store Data or Historical Sales, click **Publish validated data to application** after completing validation and the required exception acknowledgement.
4. Return to an analytical workspace; in the sidebar select **Prepared Data (Data Preparation Studio)** if it is not already active.
5. Confirm the sidebar identifies the published validated snapshot.

**Important distinction:** Publishing a one-time uploaded file persists a local validated snapshot but does **not** register an automatic source link. Use SOP 02 if the source should refresh on new app sessions.

### 5.6 Acceptance criteria

- Source file/worksheet matches the intended target model.
- Required columns are mapped once each.
- Date, number and key semantics are checked.
- Accepted/excluded row totals are explainable.
- No unintended Store/Category groups or reporting periods disappear.
- Output provenance and any excluded rows are retained for review.

---

## 6. SOP 02 — Saved sources, refresh and SQLite

**Objective:** Reuse validated datasets without repeating manual uploads while protecting the most recently accepted snapshot.

### 6.1 Register Current Store Data or Historical Sales

1. In Data Preparation Studio select the correct target model.
2. Select **Linked Excel file (auto refresh)** and supply the **full existing path** to a saved `.xlsx` or `.csv`, or use an approved **SQL reporting view**.
3. Select the worksheet, map fields and configure cleaning as in SOP 01.
4. Verify **zero exception rows**.
5. Click **Save connection, cleaning profile and refresh now**.
6. Expand **Saved Data Connections & Automatic Refresh** and verify **Linked Source**, **Last Validated**, **Last Check**, **Refresh Error** and **Enabled**.

A successful registration stores the connection settings and cleaning profile in the local database. Changes saved in the Excel source can be checked on the next new application session; this is **not** a background watcher while the app is closed.

### 6.2 Register Supplier / JBP Master separately

1. Expand **Saved Data Connections & Automatic Refresh**.
2. Under **Link a multi-sheet Supplier/JBP Master workbook**, enter the full `.xlsx` path.
3. Click **Save JBP connection and validate**.
4. Verify the original workbook contains at least `Planogram Data`, `JBP Targets` and `JBP Action Plan` and is valid.
5. Confirm the Supplier/JBP Master shows a validated linked source.

The JBP workbook is retained as a **multi-sheet source**, not flattened or substituted for the Current Store Data prepared output.

### 6.3 Refresh controls

- On a **new Streamlit session**, the app checks enabled registered links once.
- Click **Refresh all linked sources now** for an explicit recheck while the application is open.
- A valid changed source can replace the last validated snapshot.
- An unchanged source retains its current snapshot.
- A failed refresh records an error and retains the previous validated snapshot; it should **not** be described as fresh data.
- To stop future checks, choose a dataset under **Disable a saved automatic connection** and click **Disable automatic refresh for selected source**. This does not erase its last validated data.

### 6.4 Local database and backup

Default Windows database location:

```text
%LOCALAPPDATA%\PlanogramOptimizer\data\planogram_sync.sqlite3
```

An operator may override the data directory through the `PLANOGRAM_DATA_DIR` environment variable. Use **Back up local validated database now** to create a consistent backup under the local `backups` folder. This is local single-user storage, **not an encrypted enterprise data platform or multi-user server**.

### 6.5 Automatic-refresh rejection conditions

Automatic replacement is blocked if the file/view is inaccessible, parsing fails, the selected worksheet disappears, the source is too large, required fields are missing, any exception rows are produced or previously accepted scope is unexpectedly lost. The current implementation also blocks more than a **20%** reduction in accepted record count and loss of previously present Store/Category groups.

**Technical limits:** 100 MB maximum for a linked local source file; a bounded **100,000-row** import/preview limit for Data Preparation Studio. Large data sets require upstream filtering or a more scalable ingestion design.

### 6.6 Optional SQL read-only mode

1. Ask IT for an approved reporting view and least-privilege credentials.
2. Configure `.streamlit/secrets.toml` locally from `examples/sql_secrets.example.toml`; never commit real credentials.
3. Install optional SQL dependencies and any organization-required database driver.
4. Select **SQL reporting view** in the Studio, preview, map and validate.
5. Register the connection only when the view is allowlisted and the data passes validation.

The application performs **SELECT-only** reads of approved reporting views. It does not write to the ERP. Live production ERP connectivity has **not** been verified as part of this portfolio package.

---

## 7. SOP 03 — Planogram and shelf corrections

**Workspace:** `Planogram` → `Current Shelf Corrections`  
**Objective:** Compare the current SKU/shelf arrangement with a modeled shelf allocation while checking physical capacity and merchandising guardrails.

### 7.1 Preconditions

- Published or uploaded Current Store Data for the chosen Store/Category.
- Valid SKU facing, revenue, margin, stock and shelf-assignment fields.
- Product width/depth/height and a **Shelf Master** when physical feasibility must be confirmed. Without Shelf Master, fallback dimensions are available; fallback depth/height are advisory rather than fully verified fixture geometry.

### 7.2 Set scope and geometry

1. In the sidebar choose **Store** and **Category**.
2. Under **Shelf Setup**, upload the optional **Shelf Master** or configure fallback shelf width/count/depth/height.
3. If required, enable individual shelf dimensions for manual per-shelf overrides.
4. Review **Active shelf dimensions**.
5. Check product dimensions and existing facing/shelf assignments for the active category.

### 7.3 Configure optimization assumptions

Under **Planogram Rules**, select brand blocking, eye-level priority and fuller-shelf preference as appropriate. Under **Optimization Goal**, choose **Balanced Full Shelf**, **Profitability First** or **Full Shelf**. Review target utilization, maximum SKU share per shelf, incremental margin/cm threshold, low-stock protection, minimum active facing and controlled hard-fill settings. Under **Merchandising Guardrails**, examine relevant category-specific constraints and user-entered weights. Record significant deviations from defaults.

### 7.4 Review and edit the planogram

1. Compare **Current Planogram** with **Optimized Planogram**.
2. Inspect shelf capacity and SKU facings; look for over-capacity or dimensions that do not fit.
3. Use supported visual/manual editor controls to test shelf changes. **Reset to Current** returns to the snapshot arrangement; **Use Optimized Plan** applies the modeled arrangement to the interactive editing state, not an external store system.
4. Open **Optimization result — current vs optimized validation**.
5. Open **Why did the optimizer keep or change each SKU? — diagnostic** to review exclusion or guardrail signals.
6. Review shelf performance, facing recommendations and contribution breakdown; export relevant Excel reports if available.

### 7.5 Interpretation and controls

- Results are **comparative scenario estimates**, not realized uplift.
- Shelf-width fit is constrained by SKU widths; an exact target utilization may be mathematically impossible.
- An unchanged optimization result may be legitimate when existing shelf layout, constraints and assumptions already limit feasible changes.
- Verify replenishment, demand, expiry, local assortment and supplier availability before approving a physical shelf change.

**Output:** An evidence-backed proposal for manual category/space-planning review, not an automatically deployed planogram.

---

## 8. SOP 04 — Assortment and shelf optimization

**Workspace:** `Planogram` → `Assortment & Shelf Optimization`  
**Objective:** Evaluate candidate SKUs, a same-SKU facing transfer, unused-space additions and one-for-one replacement scenarios **without changing the original shelf corrections**.

### 8.1 Candidate discovery and readiness

1. Start with the active Current Store Data snapshot and chosen Store/Category.
2. The engine can identify same-category candidates seen in other stores but not listed in the active store.
3. Optionally upload **Optional candidate SKU file (.xlsx or .csv)** with product identifiers, dimensions, weekly units, prices, costs and facing limits.
4. Review **Candidate SKU audit and data readiness**: source, evidence stores, width, proxy weekly revenue/GP, usable-evidence flag and data issues.
5. Export the candidate audit if needed.

### 8.2 Scenario types

| Scenario | What it tests | What it does not prove |
| --- | --- | --- |
| **Commercial facing reallocation** | Moving a facing between current SKUs on the same shelf while retaining the SKU set. | Guaranteed sales or causal uplift. |
| **Add candidates into free space** | Introducing an evidence-backed SKU where measured spare capacity permits. | Store-specific demand certainty or listing approval. |
| **One-for-one replacement** | Removing one SKU and inserting a candidate under geometry and guardrails. | Full-category global optimality, cannibalization or supplier availability. |

### 8.3 Operating procedure

1. Select the **Candidate demand transfer assumption (%)**. This is an explicit haircut on other-store demand **proxy** data, not a local validated forecast.
2. Decide whether to **Protect high-strategic-priority SKUs**.
3. Review only candidates marked ready for scenario analysis.
4. Check positive-GP facing-transfer proposals and download the facing-reallocation report.
5. Check additions into unused shelf space and export qualifying scenarios.
6. Inspect feasible one-for-one swaps, hypothetical weekly GP delta and fit checks.
7. If a positive swap is shown, evaluate assortment breadth, substitution/cannibalization, local demand, new listing and supplier conditions before presenting for approval.

**Output:** Candidate assessment and conditional weekly gross-profit scenarios. No candidate is automatically listed, delisted or applied to the active planogram.

---

## 9. SOP 05 — Commercial Intelligence and forecasting

**Workspace:** `Commercial Intelligence`  
**Objective:** Examine current commercial measures, dated actual performance, forecast evidence, future demand and inventory/order-policy scenarios.

### 9.1 Baseline commercial analysis

1. Verify the Store/Category selection or configure **Global Scope** where the section permits independent scope.
2. Review **Data Readiness** indicators for commercial, history, inventory, inbound, geometry and strategic data.
3. Review revenue, gross profit, margin, working capital and inventory metrics.
4. Use **Calculation Validation** to inspect revenue, margin, reorder-point, ETA and order-logic checks.
5. Distinguish current weekly snapshot estimates from full-year actual sales.

Illustrative formula definitions in the application:

```text
Weekly Revenue = Weekly_Units × Unit_Price
Weekly Gross Profit = Weekly Revenue × Gross_Margin_Pct
Dynamic Reorder Point = Lead-Time Demand + Dynamic Safety Stock
```

These calculations rely on valid prices, units, timing and accounting definitions.

### 9.2 Historical actuals

1. Load a dated Historical Sales feed matching the active Store/Category/SKU scope.
2. Use the actual-performance period selector (for example 1W, 4W, 13W, 26W, 52W or YTD).
3. Inspect historical trend charts and the annual actual-performance comparison when sufficient observations exist.
4. Check the duplicate-week and coverage QA section before interpreting trends.
5. Export actual performance only when data coverage is credible.

### 9.3 Forecast Foundation

1. In the sidebar **Demand & Stock Planning** area choose a relevant forecast method, growth options and service-level assumptions.
2. Open **Forecast Foundation**.
3. Confirm historical evidence: number of matched rows, Store-SKU combinations, distinct weeks, latest week and duplicate or invalid-date warnings.
4. Inspect the forecast-ready coverage, forecast-error and historical backtest information.
5. Review the SKU × Store forecasts and only then their aggregated store/category/brand views.
6. Compare available P50/P80/P95 inventory scenarios and future horizons when data supports them.

**Availability gate:** The interface advises that approximately **10 usable weekly observations per Store-SKU** are needed for a forecast output. A current snapshot alone does not provide a valid historical forecast. Forecast accuracy shown is based on historical one-step backtests; it is **not** a guarantee for future 8- or 13-week results.

### 9.4 Inventory and replenishment

1. Review current stock, safety stock, lead time and optional on-order quantity/ETA.
2. Configure **Target Stock Weeks**, **Min Stock Weeks**, **Max Stock Weeks**, service level, stock policy and **Use Inbound / ETA** as appropriate.
3. Confirm the application is using dated forecast inputs rather than a fallback-only demand assumption.
4. Inspect forecast stock cover, dynamic reorder point, stock gap, proposed order quantity and supporting explanation.
5. Export **Inventory & Stock by Store** and the order-explanation report when available.
6. Escalate recommendations to inventory or procurement planning; do not generate or submit an actual PO directly from scenario values.

**Control:** A non-zero stock gap does not necessarily mean a purchase order is triggered; the application's policy checks projected available stock against the dynamic reorder point. Review MOQ, supplier ordering rules and open orders externally before execution.

### 9.5 Forward growth and decline

Review **Commercial Intelligence / Forward Growth & Decline** only when matched history and forecast output are present. Compare periods and SKU trend direction, inspect confidence and data gaps, and export the growth/decline evidence. Missing forecast coverage is a **missing-input limitation**, not automatically an application failure.

---

## 10. SOP 06 — Promotion and smart-margin scenarios

**Workspace:** `Promo Intelligence`  
**Tabs:** `Manual Promotion`, `Historical Performance`, `Smart Margin Optimizer`.

### 10.1 Manual Promotion

1. Choose **Scenario Store Scope**, **Scenario Category** and **Scenario Horizon**.
2. Confirm baseline data and the products included in the category scope.
3. Select a product and change the permitted price, units, cost support or funding assumptions using the available controls.
4. Where available, inspect **Advanced demand assumptions / forecast quality** and the fallback elasticity.
5. Review total-category impact separately from the changed SKU's own commercial impact.
6. Use **Excel-style SKU Calculation Audit** and other detailed views to trace the result.
7. Export scenario and profitability reports for human review.

**Important:** The historical price response is observational rather than proven causal uplift. The app allows a fallback elasticity assumption for SKUs without reliable history. Optional promotional-event uplift is disabled by default to avoid double-counting.

### 10.2 Historical Performance

1. Confirm sufficient historical sales and promotional flags or price evidence are available.
2. Review the historical-promotion comparison under the selected scope.
3. Assess coverage, differences in store mix, stockouts and missing price history.
4. Interpret observed correlations cautiously; do not claim a causal effect without a controlled analysis.

### 10.3 Smart Margin Optimizer

1. Select the category to optimize.
2. Review demand-training diagnostics and store-normalized demand where available.
3. Set category-level margin objectives and **Advanced Optimization Settings**.
4. Inspect constraints covering price, number of changed SKUs and margin protection.
5. Review proposed pricing/promotion scenarios and detailed SKU profitability calculations.
6. Compare the scenario with baseline sales, gross profit, margin and demand assumptions before export.

**Output:** Conditional promotion/price/cost scenarios and audit tables; no price change is sent to the selling system. Historical demand evidence and optional supplier support assumptions need independent confirmation.

---

## 11. SOP 07 — Range Review

**Workspace:** `Range Review`  
**Objective:** Turn commercial, forecast, stock, priority and lifecycle evidence into **review signals**, not irreversible SKU decisions.

### 11.1 Procedure

1. Select **Range Review Store Scope** (individual store or all stores) and **Range Review Category**.
2. Review the SKU population and full-category/total-business sales-share denominators.
3. Inspect the recommendation/decision breakdown, including growth, margin, stock and forecast evidence.
4. Open the **SKU Decision Breakdown** for a selected SKU.
5. Use **Why no Grow recommendations? (audit)** if the output contains few or no growth suggestions.
6. Read **How Range Review decides** and verify guardrails before exporting the review report.

### 11.2 Decision interpretation

- Recommendations may highlight **Grow**, **Maintain**, **Reduce** or **Delist Candidate** types of review signal depending on available data and logic.
- The system **never automatically delists** a SKU.
- High strategic priority, stockout/availability pressure and expiry conditions can override a simplistic sales-based conclusion.
- In a network view, each store-SKU is evaluated in its store context before aggregation.
- Brand/SKU display filters do not redefine the full-category or total-business comparison denominator.

**Output:** A buyer/category manager review shortlist with interpretable commercial and risk reasons.

---

## 12. SOP 08 — Product Lifecycle / NPD

**Workspace:** `Product Lifecycle / NPD`  
**Objective:** Assess SKU maturity, launch evidence and future-growth context with explicit uncertainty when launch dates are not available.

### 12.1 Procedure

1. Select a Store and Category in the sidebar.
2. Load historical data and, if available, `Launch_Date` in Current Store Data.
3. Review lifecycle overview and forecast/supply context.
4. Select an item under **SKU Lifecycle Detail**.
5. Open **Lifecycle stage logic** to interpret classification rules.
6. Separate products with verified launch dates from products identified only through their first observed sale.
7. Review demand, margin, stock and trend evidence before proposing listing expansion, promotional support or discontinuation.

### 12.2 Important distinction

If `Launch_Date` is missing, the model uses **First Observed Week**. Products present at the beginning of the available data are labeled **Pre-existing / launch date unknown**, not automatically treated as newly launched. A short observed history can reflect incomplete coverage rather than true product age.

**Output:** Lifecycle review flags and NPD/launch-support context, not a confirmed product age or approved commercialization decision.

---

## 13. SOP 09 — Supplier / JBP

**Workspace:** `Supplier / JBP`  
**Objective:** Separate supplier sales/COGS run-rates, actual purchasing evidence, funding status, negotiation scenarios and annual JBP plans.

### 13.1 Source selection and scope

1. Upload or link the separate **Supplier / JBP Master Excel**, where available.
2. Under **Data source & annual JBP selection**, choose the appropriate source and year.
3. Select **Store scope**, **Category scope**, **Reporting period** and **Transaction period end**.
4. Review any unmatched supplier names, missing invoices, funding and profile records.
5. Use **Upload additional purchases, funding and supplier profiles** when a valid separate ledger is available; confirm its scope.

**Core accounting distinction:** `Estimated COGS = weekly snapshot run-rate × reporting weeks` is a model estimate. It is **not actual invoice spend**. Purchase orders, invoices and supplier funding must be kept separate. Funding **Requested**, **Confirmed** and **Received** are different states and are not silently included in baseline operating GP.

### 13.2 Main tabs and procedures

| Tab | Operating steps | Primary output |
| --- | --- | --- |
| **Decision Cockpit** | Review input completeness, supplier risk/recommendations, threshold assumptions and decision triggers; inspect supplier-level evidence. | Rule-based review cues; not purchase/negotiation approval. |
| **Negotiation Lab** | Select supplier/category/SKU and horizon; test cost reduction or unit-mix scenarios; inspect financial bridge and evidence. | Draft negotiation comparison; not agreed supplier terms. |
| **Supplier Ranking** | Compare suppliers using available invoice evidence or explicitly labeled estimated COGS; check data coverage. | Supplier ranking with source-basis caveats. |
| **Supplier Detail** | Choose a supplier and review SKU, margin, spend and operational signals. | Supplier 360 evidence and export. |
| **Purchases & Funding** | Review separate Purchase Ledger and Supplier Funding Ledger tabs, transaction dates and statuses. | Document-level financial evidence; exceptions/omissions remain visible. |
| **JBP Action Plan** | Review annual plan inputs; configure and export draft targets; compare with explicitly verified actuals where provided. | Draft JBP targets/action plans and funding follow-up. |
| **SKU Working Capital** | Inspect SKU stock/cost/payment-related working-capital measures. | Working-capital analysis for buyer review. |

### 13.3 Annual JBP Target Planner

1. Expand **Annual JBP Target Planner — all suppliers (DRAFT)**.
2. Choose a **Draft plan year**.
3. Select either **Policy-derived negotiation suggestions (scenario)** or **Manual assumptions (start at zero)**.
4. If policy-derived, review user-entered margin floor, negotiated saving cap, assumed volume adjustment and **NEW support ASK** rate.
5. Edit draft assumptions when needed; never describe them as supplier-approved contracts.
6. Review draft sales/GP bridge and **Calculation Method**.
7. Export **scenario-based JBP target drafts (.xlsx)** for commercial discussion.

Annualized 52-week snapshot run-rates are **not booked full-year actuals**. New supplier support requests are kept separate from operating gross profit.

### 13.4 Target versus actual and funding follow-up

1. Expand **JBP Target vs Actual Evidence + Funding Follow-up**.
2. Select which targets to review.
3. Enter or import verified full-year finance actuals only through the supported, auditable workflow, including source reference where requested.
4. Review missing actuals, unmatched supplier names and funding statuses before interpreting attainment percentages.
5. Export the evidence/follow-up report.

**Do not infer customer sales or operating GP from an invoice ledger or supplier funding.** Draft/planned targets are not an actual-versus-budget comparison until approved and properly sourced annual actuals are present.

### 13.5 Review controls

- Confirm whether the selected workbook contains demonstration or actual commercial records.
- Confirm document dates and invoice versus PO transaction types.
- Verify supplier IDs/name matching, store/category attribution and currency.
- Do not interpret the absence of data as zero realized funding or zero purchases.
- Use **Calculation QA & JBP Scenario Lab** to trace supplier-level calculations and their source lines.

---

## 14. SOP 10 — Supplier Research

**Workspace:** `Supplier Research`  
**Objective:** Build a source-linked, provisional supplier discovery log separate from approved supplier and JBP master data.

**Navigation prerequisite in this build:** The research calculations do not use Store/Category figures, but the main application currently has a general data-upload gate before the Supplier Research page. A current store workbook or eligible JBP fallback must therefore be available to reach this workspace in the standard UI.

### 14.1 Procedure

1. Enter **Product / Supplier Search**.
2. Specify the **Country where supplier is established**, if location qualification matters.
3. Select **Supplier Type**: manufacturer/producer, wholesaler/distributor or both.
4. Optionally provide a **Known supplier website**; it must be a public HTTPS URL.
5. Set maximum leads and **Research depth**.
6. Click **Research suppliers and log to Excel**.
7. Review **Provisional Shortlist**, **Further Verification**, **All Leads**, **Excluded Results** and **Source Evidence**.
8. Use **Download Complete Supplier Research Log (.xlsx)** when needed.

### 14.2 Evidence rules

- Shortlisted leads are **provisional** and are **not** legally verified suppliers.
- A country-of-establishment search is not proof of legal registration or regulatory eligibility.
- External evidence links must be inspected; websites may change or may not establish claimed certifications or capabilities.
- Unpublished prices, MOQs, certifications, payment terms and lead times must **not** be invented.
- Buyer due diligence, credential checks and RFQs are necessary before onboarding or contractual discussions.

The workbook log is local; it is not a replacement for a secure supplier-master system.

---

## 15. Reporting and evidence control

### 15.1 Export guidance

The application includes page-specific `.xlsx` exports; these can include supplier scorecards, JBP drafts, purchase/funding ledgers, candidate SKU audits, range review, promotion simulations, commercial actuals/forecasts, planogram diagnostics and shelf performance. Buttons appear only for supported outputs and when requisite data is available.

Before sharing an export:

1. Record the **application version** and report creation date.
2. State source workbook(s), date range, selected Store/Category/SKU scope and last-successful sync time.
3. Separate **actual**, **forecast**, **snapshot run-rate**, **scenario** and **draft** figures in the report discussion.
4. Disclose missing data, exceptions, fallback dimensions, estimated cost or hypothetical elasticity assumptions.
5. Retain calculation audit/explanation exports where available.
6. Obtain organization approval before sending commercially sensitive content outside approved systems.

### 15.2 Suggested evaluation evidence for a GitHub portfolio

Use **synthetic data only** for public screenshots and demonstrations. Recommended examples:

- Data Preparation Studio: accepted/exception counts and saved-source status with neutral paths.
- Planogram: current versus optimized shelf visualization and constraints.
- Commercial Intelligence: data readiness and forecast evidence with complete synthetic weekly history.
- Range Review: SKU decision breakdown and guardrail explanations.
- Promo Intelligence: baseline versus scenario comparison and audit.
- Supplier/JBP: draft target versus invoice/funding separation.
- Supplier Research: provisional shortlist with source-evidence labels and non-sensitive web references.

A missing screenshot is **not** evidence that the underlying analysis is production-ready. Screen capture, any demo data and live integrations require separate validation.

---

## 16. Quality assurance and calculations

### 16.1 Basic QA checks

| Test | Review expectation |
| --- | --- |
| **Source identity** | Correct file, worksheet, model, date range and scope. |
| **Business keys** | No unexplained conflicting `Store + Category + SKU` or weekly keys. |
| **Numeric conventions** | Appropriate decimal separator; prices/costs and margin percentages interpreted correctly. |
| **Historical time series** | Valid week-start dates, sufficient weeks and no silently filled source gaps. |
| **Planogram geometry** | Positive verified dimensions; shelf width/depth/height and facing limits checked. |
| **Stock planning** | On-hand stock, open inbound, ETA, lead time and safety stock are consistently dated. |
| **Supplier accounting** | Invoice, PO, estimated COGS, funding and contractual targets are kept distinct. |
| **Forecast evidence** | Forecast coverage, backtest basis and out-of-sample limitations disclosed. |
| **Refresh status** | Latest success and any refresh errors visible before users assume the data is current. |

### 16.2 Automated regression checks

From the repository root:

```powershell
python tests/test_v5978_autosync.py
```

These offline tests exercise saved snapshot persistence, file-change refresh, preservation of a previously validated snapshot after a failed refresh, JBP workbook handling and legacy function-regression fingerprints. They are **not** a substitute for complete interface, security, database-driver, finance reconciliation or production integration testing.

### 16.3 Business validation still needed

- Reconcile sales and GP against the source finance/ERP reporting definitions.
- Backtest forecasts using a properly separated evaluation window and compare relevant baseline methods.
- Validate physical shelf plans against real fixture measurements and store merchandising rules.
- Challenge candidate-product demand-transfer, promotional uplift and supplier price/cost assumptions.
- Confirm supplier commitments and JBP funding with signed documentation and recognized finance actuals.

---

## 17. Troubleshooting

| Symptom | Likely explanation | Operator response |
| --- | --- | --- |
| **Historical Sales shows zero accepted rows** | Wrong worksheet/source or `Week_Start`/`Units_Sold` mapping missing. | Use the dated historical workbook, select the weekly or transaction sheet and remap required fields. |
| **Forecast Foundation shows no forecast** | No matched historical Store-SKU series or fewer than roughly 10 usable weeks. | Link/publish dated history, check SKU/store identifiers, dates and history QA. |
| **Data stays unchanged after editing Excel** | Changes not saved, Streamlit session still open, source link disabled or file signature unchanged. | Save the workbook, then click **Refresh all linked sources now** and inspect Last Check/Refresh Error. |
| **Refresh error; prior figures still visible** | Safety guard blocked a faulty source or unexpected scope/row reduction. | Inspect the exception or error, correct the source and retry; do not label old data as current. |
| **New source has exception rows** | Invalid values, missing fields, duplicate keys or ambiguous formatting. | Download Exception Ledger, fix mapping/locale/data, validate again. |
| **Shelf optimization cannot validate fit** | No real product or Shelf Master dimensions; fallback is advisory. | Obtain verified dimensions and load the Shelf Master. |
| **No positive assortment swaps** | No ready candidates, no spare geometry or restrictive guardrails. | Inspect candidate audit; review constraints and demand-proxy limitations rather than claiming current plan is globally optimal. |
| **Supplier ranking lacks actual purchase data** | No invoice ledger for the selected period. | Load authorized invoices/receipts and review transaction types; run-rate COGS is not invoice spend. |
| **JBP targets do not show achievement** | Verified full-year finance actuals absent. | Obtain and reconcile annual actuals and source references; do not fabricate attainment. |
| **SQL reporting view unavailable** | Credentials/driver/view allowlist missing or permission issue. | Ask IT to configure read-only views and `.streamlit/secrets.toml` securely. |
| **Supplier Research fails to save log** | Workbook open in Excel or file permission issue. | Close the workbook, check local permissions and retry. |
| **Current and JBP data appear mixed** | Wrong source uploaded or planogram fallback activated because Current Store Data is missing. | Independently load Current Store Data and separate JBP Master, then confirm sidebar source-origin message. |

---

## 18. Security, permissions and limitations

### 18.1 Data handling

- Do not publish company sales, inventory, pricing, supplier, finance, personal records or access credentials to GitHub without written authorization.
- Keep `.streamlit/secrets.toml`, source workbooks, local SQLite files, backups and research logs outside the public repository.
- The local SQLite cache uses machine/account-level file permissions; this application is **not** a hardened multi-user access-control system.
- Confirm employer/IT policies before storing real data in local snapshots or backups.
- Registered source paths should be treated as trusted local-administrator configuration; do not expose this Studio to untrusted public users without additional security controls.

### 18.2 Functional limitations

1. This is a **working analytical prototype**, not a production-certified enterprise platform.
2. Source refresh runs on new app sessions or explicit user action; no unattended nightly job is included.
3. The app does not automatically write back to ERP, buying systems, supplier contracts or physical store plans.
4. SQL read-only reporting view support requires real-world IT configuration; no live ERP integration is established by this repository.
5. The full multi-sheet Supplier/JBP Master has **linked XLSX support**, not a complete SQL-to-JBP transformation pipeline.
6. Data Preparation Studio is not a general-purpose ETL product; advanced merge/unpivot and scalable incremental pipelines are outside this version.
7. Some analyses need authentic price, cost, dated sales history, stock and physical dimensions; fallback and scenario numbers may not represent observed reality.
8. Forecasting, promotion response and assortment profitability need independent empirical validation before operational decisions.

---

## 19. End-to-end operator checklist

Use this checklist for a complete demonstration or internal analytical review:

- [ ] Launch V5.9.78 and confirm the application version.
- [ ] Select an approved/synthetic Current Store Data source.
- [ ] Map all mandatory columns; check numeric, date and margin conventions.
- [ ] Inspect and resolve or acknowledge exceptions; publish validated Current Store Data.
- [ ] Load and validate a separate Historical Sales feed if forecast/trend demonstrations are needed.
- [ ] Confirm Supplier/JBP Master is linked **separately** if JBP functionality is needed.
- [ ] Verify `Last Validated`, `Last Check`, `Refresh Error` and `Enabled` indicators.
- [ ] Confirm Store/Category/period scope and available product/shelf geometry.
- [ ] Review Planogram current-vs-optimized arrangements and guardrails.
- [ ] Test candidate additions, one-for-one swaps and facing changes, labeling proxy assumptions.
- [ ] Open Commercial Intelligence; inspect data readiness, actuals, forecast and inventory evidence.
- [ ] Run a promotion scenario and review category-level margin impact.
- [ ] Inspect Range Review and Lifecycle rationale for selected SKUs.
- [ ] Review supplier rankings with invoice/run-rate distinctions; export only draft JBP proposals.
- [ ] Use Supplier Research as a provisional discovery workflow, not an approved vendor list.
- [ ] Export results with source scope, timestamps and assumptions documented.
- [ ] Obtain human approval for any action outside the application.

---

## 20. Glossary

| Term | Meaning in this SOP |
| --- | --- |
| **SKU** | Stock Keeping Unit; the product-level identifier in the source data. |
| **Facing** | Front-facing shelf display quantity/width allocation for a SKU. |
| **Planogram** | A representation of product positions and allocated shelf space. |
| **Gross Profit (GP)** | Revenue less the relevant cost basis; definitions must be reconciled with Finance. |
| **Gross Margin %** | Gross profit divided by revenue; represented as a `0..1` fraction in prepared snapshot data. |
| **Snapshot run-rate** | Current-period measure extrapolated from present weekly quantities; not necessarily observed annual sales. |
| **Forecast P50/P80/P95** | Alternative modeled demand-coverage levels for planning, subject to forecast evidence and assumptions. |
| **OOS** | Out of stock; can bias observed sales below true demand. |
| **ETA** | Estimated time/date of arrival for inbound inventory. |
| **JBP** | Joint Business Plan; supplier/category planning targets, commercial actions and funding follow-up. |
| **COGS** | Cost of Goods Sold; estimated weekly COGS must not be confused with invoice-backed purchasing. |
| **Exception ledger** | Data Preparation Studio list of rejected/duplicate/conflicting rows and reasons. |
| **Last validated snapshot** | Most recent dataset that passed publication/refresh checks and was stored in local SQLite. |
| **Read-only SQL view** | IT-approved report/query source with select-only behavior and explicit view allowlist. |

---

## Document maintenance

This user guide is written against the **V5.9.78** repository source. UI labels and procedures must be rechecked after application revisions. Screenshots, sample outputs and company-specific controls are not included until verified and approved for publication. For structured demonstration scenarios, see [Business Case Studies](BUSINESS_CASE_STUDIES.md); for required input definitions, see [Data Requirements](DATA_REQUIREMENTS.md).
