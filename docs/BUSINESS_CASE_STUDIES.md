# Business Case Studies — Planogram Optimizer V5.9.78

**Purpose:** Demonstrate how a retail, procurement or category-management reviewer can investigate an operational question using the application's supported workflows.  
**Audience:** Hiring managers, category/procurement professionals and technical reviewers.  
**Evidence status:** These are **demonstration protocols**, not reports of achieved commercial improvements. No fabricated numbers, real employer data or asserted customer outcomes are included.

> All public demonstrations should use authorized **synthetic data**. An estimated gross-profit increase is not a recorded business result. The application does not implement a change in stores, POS systems or purchasing systems.

## Case 1 — Improve shelf-space productivity without violating fixture capacity

**Business question:** Can the current shelf accommodate a more commercially productive facing mix while retaining basic assortment coverage and physical fit?

**Inputs:** Current Store Data with SKU, facing and commercial measures; accurate product dimensions; Shelf Master with width, depth and height for the selected store/category. Optional dated sales evidence for demand context.

**Workflow:**

1. Open **Planogram → Current Shelf Corrections**.
2. Select Store and Category and verify current data provenance.
3. Load Shelf Master or clearly label fallback dimensions as unverified.
4. Review the current shelf and optimization goal; keep low-stock, minimum-facing and SKU-share rules relevant to the category.
5. Compare the **Current Planogram** with the **Optimized Planogram**.
6. Inspect physical-capacity warnings, facing recommendations and **Optimization result — current vs optimized validation**.
7. Export diagnostics and request a fixture-level validation before proposing any store change.

**Evidence to show in a portfolio:** Two screenshots (current/optimized layouts), a table of facing changes and a narrative describing any constraints. **Do not insert an invented uplift figure.**

**Interpretation:** A positive modeled weekly GP delta makes a layout worth reviewing; it does not guarantee causal sales uplift, logistical feasibility or retailer approval.

## Case 2 — Decide whether to retain or replace a low-performing SKU

**Business question:** Does an evidence-backed candidate product potentially outperform an existing listing after considering available shelf width, strategic priorities and uncertain transferable demand?

**Inputs:** Current Store Data for multiple stores in a category, or an optional candidate SKU file with dimensions, cost and demand evidence. Physical dimensions are necessary for meaningful swap feasibility.

**Workflow:**

1. Open **Planogram → Assortment & Shelf Optimization**.
2. Check **Candidate SKU audit and data readiness** before selecting any candidate.
3. Set **Candidate demand transfer assumption (%)**; explain why other-store sales are only a proxy.
4. Keep high-strategic-priority SKU protection where appropriate.
5. Review **Commercial facing reallocation**, **Add candidate SKUs into unused shelf space** and **Product replacement — one-for-one candidate swaps**.
6. Compare the best qualifying candidate with its removal SKU and the applicable shelf constraints.
7. Export the swap analysis. Record cannibalization, store relevance, supplier readiness and buyer-approval questions still outstanding.

**Portfolio evidence:** Candidate-readiness audit, assumptions, a representative feasible swap and its clearly labeled *hypothetical* GP bridge.

**Interpretation:** The tool ranks conditional alternatives; it does not establish a globally optimal assortment or make a delisting decision.

## Case 3 — Explain why a forecast or purchase recommendation is unavailable

**Business question:** Can the organization reliably forecast a selected Store-SKU and identify reorder needs using dated sales, available stock and confirmed incoming goods?

**Inputs:** Current Store Data plus `Store + Category + SKU + Week_Start + Units_Sold` historical records; optional open orders with ETA. Approximately 10 usable weeks per Store-SKU are required by the displayed forecast readiness logic.

**Workflow:**

1. Use **Data Preparation Studio** to validate and publish weekly Historical Sales separately from Current Store Data.
2. Open **Commercial Intelligence → Data Readiness / Forecast Foundation**.
3. Review matched history counts, latest week, duplicate/conflict warnings and forecast-ready coverage.
4. Review forecast/baseline outputs only where evidence exists.
5. Configure the relevant inventory planning service level, stock policy, on-order quantities and ETA.
6. Inspect reorder-point, stock-gap and recommended-order explanations.
7. If forecasting is not available, document *why* (missing dates, insufficient weeks or unmatched keys) rather than manufacturing a forecast.

**Portfolio evidence:** A data-readiness screenshot, forecast evidence/coverage panel and a short explanation of a zero/unavailable order recommendation.

**Interpretation:** Replenishment scenarios are review inputs; supplier MOQs, PO approval, lead times and physical stock must be checked before ordering.

## Case 4 — Assess a promotion while protecting category margin

**Business question:** How might a price reduction or supplier-supported promotion affect product volume, category revenue and gross profit under stated demand assumptions?

**Inputs:** Current SKU costs/prices/weekly units; dated sales/price/promotion evidence where available; optional assumptions for supplier cost support or funding.

**Workflow:**

1. Open **Promo Intelligence → Manual Promotion**.
2. Choose Store, Category and horizon.
3. Select an SKU and specify the scenario price or other available assumptions.
4. Inspect the active demand-response model; identify whether it relies on historical data or fallback elasticity.
5. Compare the category-wide effect with the individual changed SKU's economics.
6. Review **Excel-style SKU Calculation Audit**, gross-profit impact and margin protection.
7. Cross-check **Smart Margin Optimizer** as a separate optimization experiment and export the relevant audit.

**Portfolio evidence:** Baseline/scenario comparison with an explicit assumptions table, not a purported measured lift.

**Interpretation:** An observational price response is not a causal estimate; model-based promotional effects require market and finance review.

## Case 5 — Build an evidence-based supplier negotiation pack

**Business question:** Which suppliers merit review for cost, working capital, service or promotional support, and what is the difference between commercial planning and documented spend?

**Inputs:** Current product/supplier snapshot, Supplier/JBP Master and optional invoice, PO, funding and supplier-profile ledgers.

**Workflow:**

1. Open **Supplier / JBP** and choose the correct JBP source/year and reporting scope.
2. Verify whether invoice and funding transaction records exist for the selected period.
3. Review **Supplier Ranking** and its source-basis warnings: actual invoices vs estimated snapshot COGS.
4. Use **Decision Cockpit** to inspect supplier-level evidence and configured review thresholds.
5. Use **Negotiation Lab** to test a hypothetical cost reduction for a selected supplier/SKU/horizon.
6. Expand **Annual JBP Target Planner — all suppliers (DRAFT)** and compare policy-derived and manual assumption routes.
7. Export the draft negotiation/JBP packet and keep unbooked support asks outside operating GP.

**Portfolio evidence:** Source-basis note, supplier scorecard, negotiation assumptions and an explicitly marked **DRAFT** JBP output.

**Interpretation:** Requested funding is not received funding; a margin-floor negotiation ask is not a supplier agreement; snapshot run-rate × 52 is not booked annual turnover.

## Case 6 — Identify lifecycle and range-review opportunities

**Business question:** Which SKUs warrant investigation for expansion, maintenance, launch support or range simplification?

**Inputs:** Current Store Data, optional verified `Launch_Date`, dated history, forecast coverage, stock/OOS and strategic priority fields.

**Workflow:**

1. Open **Range Review** and inspect SKU decision breakdown and guardrail explanations.
2. Check whether a low-selling SKU is constrained by out-of-stock conditions or is strategically protected.
3. Open **Product Lifecycle / NPD** and select the same Store/Category/SKU.
4. Read the lifecycle detail and stage logic.
5. Separate a verified launch date from a *first observed sale* that might be caused by data-window truncation.
6. Prepare a buyer discussion record with evidence, uncertainties and recommended next checks.

**Portfolio evidence:** Side-by-side range decision signal and lifecycle explanation for a synthetic SKU.

**Interpretation:** A **Delist Candidate** is a review flag, not an automatic deletion. First observed sale does not necessarily mean a product launch.

## Case 7 — Establish a repeatable, auditable data refresh

**Business question:** Can an analyst reuse validated data and cleaning settings without manually reuploading every time, while avoiding accidental replacement by invalid source changes?

**Inputs:** Saved, authorized Current Store Data and Historical Sales `.xlsx`/`.csv` files; optional separately saved multi-sheet Supplier/JBP Master.

**Workflow:**

1. In Data Preparation Studio select the correct target model and **Linked Excel file (auto refresh)**.
2. Map source fields, configure cleaning and inspect input/accepted/exception counts.
3. Register only a **zero-exception** connection through **Save connection, cleaning profile and refresh now**.
4. Save an authorized test edit in the original Excel file; click **Refresh all linked sources now**.
5. Inspect `Last Validated`, `Last Check`, `Refresh Error` and `Enabled`.
6. Test an invalid update in a safe demonstration copy; verify that the last successfully validated snapshot remains available and an error is displayed.
7. Make a backup with **Back up local validated database now** when appropriate.

**Portfolio evidence:** The source-status table before and after a controlled demo change, together with a clear note about last-good snapshot protection. Redact personal file paths.

**Interpretation:** Refresh happens on application session creation or manual trigger; it is **not** a scheduled background sync service.

---

## Suggested 2–3 minute demo flow

| Time | Show | Message |
| --- | --- | --- |
| 0:00–0:25 | App title, workspace menu and input-source status | One interface with separated analytical data inputs. |
| 0:25–0:55 | Studio mapping and accepted/exception ledger | Auditable preparation before publication. |
| 0:55–1:25 | Current and optimized planogram | Physical shelf and margin-aware scenario planning. |
| 1:25–1:55 | Commercial/Forecast and Range Review | Evidence, data readiness and interpretable decisions. |
| 1:55–2:20 | Promo and Supplier/JBP | Explicit scenario assumptions; invoices/funding vs estimates separated. |
| 2:20–2:45 | Downloaded Excel reports / SOP links | Explainability and handover for human approval. |

**Publication check:** Record only synthetic or authorized demonstration data; remove real supplier contacts, internal financials, credentials and personal local paths from the video and screenshot set.
