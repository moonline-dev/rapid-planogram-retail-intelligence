# Data Requirements & Source-Mapping Guide — V5.9.78

This page specifies the **data inputs currently used by the application** and distinguishes them from optional future enterprise/ERP capabilities. It is not a statement that all fields exist in every company's source system.

## Minimum source streams

| Dataset | Key / grain | Mandatory data for the Data Preparation Studio | Other valuable fields |
| --- | --- | --- | --- |
| **Current Store Data** | One `Store + Category + SKU` snapshot row | `Store`, `Category`, `SKU`, `Product`, `Brand`, `Weekly_Units`, `Unit_Price`, `Unit_Cost`, `Gross_Margin_Pct`, `Current_Stock_Units`, `Safety_Stock_Units`, `Lead_Time_Days`, `Target_Stock_Weeks`, `Best_Before_Date`, `Current_Facings`, `Min_Facings`, `Max_Facings`, `Current_Shelf` | Supplier, dimensions, inbound/ETA, launch date, payment terms, priority, promo flag. |
| **Historical Sales** | One weekly `Store + Category + SKU + Week_Start` row; alternatively daily transactions for weekly aggregation | `Store`, `Category`, `SKU`, `Week_Start`, `Units_Sold`. A `Sales_Date` mapping can support the transaction-to-week option. | Revenue, promo flag, stockout days, actual/base unit price, ending stock. |
| **Supplier Reference** | Supplier key | `Supplier` | Supplier ID, country, contact, lead times, payment terms, MOQ, risk, quality status. **Export only**, not the annual JBP Master. |
| **Supplier/JBP Master** | Multi-sheet XLSX | Worksheets: `Planogram Data`, `JBP Targets`, `JBP Action Plan`. | Additional Purchase, Funding, Supplier Profile and action records, if included and accepted by the existing JBP reader. |
| **Shelf Master** | `Store + Category + Shelf` | `Store`, `Category`, `Shelf`, `Width_cm`, `Depth_cm`, `Height_cm` | Verified dimensions and effective dates maintained outside the app. |
| **Assortment candidates** | Candidate SKU in the selected category | Depends on scenario; SKU/category and credible cost/demand/dimensions must be available for ranking and fit. | Product, width/depth/height, units, price, cost, facings. |

**Field conventions:** Monetary measures should follow the source accounting convention and be reconciled to ex-VAT reporting. `Gross_Margin_Pct` is a fraction from `0` to `1`; `0.40` means 40%. Use stable SKU identifiers as **text** to preserve leading zeroes. Distinguish dates on snapshot records from dates in sales history.

## Dataset preparation path

1. Choose **Current Store Data** or **Historical Sales** in Data Preparation Studio.
2. Choose a one-time Excel/CSV upload, saved file path, or IT-approved SQL reporting view.
3. Verify the correct worksheet and inspect the preview.
4. Map all mandatory columns; apply verified date and numeric formats.
5. Validate accepted rows and the exception ledger. Review Store/Category coverage.
6. **Publish** validated data; separately register a linked source when automatic rechecks are required.
7. Do **not** substitute JBP Master for Current Store Data. Link JBP from its dedicated saved-workbook control.

## Integration requirements to discuss with IT

These are **requested source capabilities**, not existing live ERP functionality:

| Priority | Source area | Suggested information | Preferred update pattern |
| --- | --- | --- | --- |
| Critical | Product/store/SKU master | Store, SKU, barcode, product, category, brand, active status, supplier, packaging and dimensions. | Daily/on change. |
| Critical | Historical sales | Dated store-SKU units, net sales, discounts/returns, promotional status, cost basis; ideally 12–24 months. | Daily. |
| Critical | Inventory and purchasing | On-hand stock, available stock, inbound quantities, PO line, supplier, received quantities, expected/actual delivery dates. | Daily, or more frequent if approved. |
| High | Price and cost history | Selling price ex-VAT, purchase cost/COGS basis, VAT, effective dates, currency, costs by store or price zone. | On change/daily. |
| High | Supplier master and evidence | Supplier ID, SKU mapping, PO, invoices, receipts, supplier terms and delivery quality. | Daily/on change. |
| Additional | Shelf geometry and placement | Fixture/shelf IDs, shelf dimensions, SKU position, facings, effective planogram version. | On change. |
| Additional | JBP plans, contracts and funding | Annual targets, contract periods, negotiated terms, rebates and funding status with invoice/finance source references. | On change/as booked. |

**Access request:** Read-only, allowlisted reporting views or controlled scheduled exports; source field dictionary, business keys, update timestamps, secure credentials and owner-approved pilot scope. No ERP write access is needed for this analytical prototype.

## Data quality acceptance rules

- **Exact keys:** `Store + Category + SKU` for current snapshot; `Store + Category + SKU + Week_Start` for weekly history.
- **No silent conflict resolution:** Conflicting duplicate business keys enter the exception ledger.
- **Numerical/date hygiene:** Reject invalid numbers, unsupported date values and certain ambiguous separators.
- **Physical constraints:** Required facing counts should be integers; `Min_Facings` cannot exceed `Max_Facings`.
- **Margins:** `Gross_Margin_Pct` must be a `0..1` fraction.
- **Auto-refresh:** Zero exceptions required; missing groups or a material record loss may block replacement.
- **Safety limits:** 100 MB linked-file cap and 100,000 rows per bounded import.
- **Reconciliation:** Compare sales/GP and purchase/funding figures against approved source reports before operational use.

## Separate source-accounting bases

| Measure | Correct description | Avoid describing it as |
| --- | --- | --- |
| Current `Weekly_Units` | Present weekly demand/sales run-rate input. | Full dated historical sales. |
| Forecast Foundation result | Model-generated forward demand with historical coverage and backtest context. | Guaranteed orders or realized demand. |
| Estimated supplier COGS | Snapshot unit cost × current weekly units × selected number of weeks. | Actual supplier invoice spend. |
| Purchase order | Ordered goods/commitment record. | Confirmed invoiced or received purchases. |
| Funding requested/confirmed | Supplier support under request or agreement status. | Funding received or booked operating GP. |
| Draft JBP targets | Scenario or buyer planning assumptions. | Approved budget, contract or verified annual actuals. |

See the [full SOP](SOP.md) and [Business Case Studies](BUSINESS_CASE_STUDIES.md) for user workflows and interpretation controls.
