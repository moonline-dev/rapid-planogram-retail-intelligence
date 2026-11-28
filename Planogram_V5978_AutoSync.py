import streamlit as st
from assortment_engine_v5973 import (
    assortment_candidate_pool, assortment_swap_scenarios,
    assortment_facing_reallocations, assortment_addition_scenarios
)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import to_hex
from io import BytesIO
from datetime import date
from statistics import NormalDist
import hashlib




def explain_planogram_constraints(frame, placed_shelves, shelf_widths, goal, target_utilization,
                                  minimum_incremental_margin, protect_low_stock,
                                  hard_fill_enabled):
    """Read-only, per-SKU post-optimization diagnostics; never changes a facing.

    These are individually testable exclusion signals, NOT a global optimality proof.
    Post-placement diagnostics may list multiple binding constraints for one SKU.
    """
    if frame is None or frame.empty:
        return pd.DataFrame()
    available_space = {}
    for number, blocks in placed_shelves.items():
        try:
            capacity = float(shelf_widths[number])
        except (KeyError, IndexError, TypeError):
            capacity = 0.0
        occupied = sum(max(0.0, float(item.get("Width_cm", 0) or 0)) for item in blocks)
        available_space[number] = max(0.0, capacity - occupied)
    output = []
    for _, row in frame.iterrows():
        current = int(row.get("Current_Facings", 0) or 0)
        chosen = int(row.get("Suggested_Facings", 0) or 0)
        width = max(0.0, float(row.get("Width_cm", 0) or 0))
        preferred_max = int(row.get("Max_Facings", chosen) or chosen)
        hard_max = int(row.get("Hard_Max_Facings", preferred_max) or preferred_max)
        blocks = []
        if not bool(row.get("Physically_Fits", True)):
            blocks.append("Physical product / shelf fit")
        if bool(row.get("Expiry_Increase_Blocked", False)) and chosen >= current:
            expiry = str(row.get("Expiry_Risk", "Not supplied"))
            blocks.append("Expiry safeguard (" + expiry + ")")
        if bool(protect_low_stock) and bool(row.get("Below_Safety_Stock", False)) and not bool(row.get("Stock_Growth_Supported", False)):
            blocks.append("Stock below safety level, no confirmed growth support")
        if chosen >= hard_max:
            blocks.append("Hard maximum facings reached")
        elif chosen >= preferred_max and not bool(hard_fill_enabled):
            blocks.append("Preferred maximum facings reached; hard fill off")
        elif chosen >= preferred_max and bool(hard_fill_enabled):
            blocks.append("Preferred maximum reached; emergency placement rules apply")
        margin_per_cm = float(row.get("Incremental_Margin_per_cm", 0) or 0)
        if goal != "Full Shelf" and margin_per_cm + 1e-9 < float(minimum_incremental_margin):
            blocks.append("Incremental margin/cm below configured floor")
        if width > 0 and available_space and not any(free + 1e-9 >= width for free in available_space.values()):
            blocks.append("No shelf has free width for an extra pack")
        if chosen == current and not blocks:
            blocks.append("No superior, rule-compliant allocation selected")
        state = "Increase" if chosen > current else ("Reduce" if chosen < current else "Maintain")
        output.append({
            "SKU": str(row.get("SKU", "")), "Product": str(row.get("Product", "")),
            "Current Facings": current, "Optimized Facings": chosen,
            "Facing Delta": chosen-current, "Action": state,
            "Potential Constraints": " | ".join(blocks) if blocks else "No blocking signal; model choice",
            "Expiry Status": str(row.get("Expiry_Risk", "No Date")),
            "Incremental GP / cm (scenario €)": round(margin_per_cm, 3),
            "Max Facings": preferred_max,
            "Hard Max Facings": hard_max,
        })
    return pd.DataFrame(output)


def explain_forecast_replenishment(bridge):
    """Read-only order rationale, plus an explicitly unapproved target-fill scenario.

    Actual Recommended Order always comes straight from the original policy.
    A gap-to-target is not a purchase authorization.
    """
    if bridge is None or bridge.empty:
        return pd.DataFrame()
    b = bridge.copy()
    n = len(b)
    def nums(key):
        return pd.to_numeric(b.get(key, pd.Series(0., index=b.index)), errors="coerce").fillna(0).astype(float)
    supply = nums("Forecast_Projected_Stock_After_ETA")
    reorder = nums("Forecast_Reorder_Point")
    target = nums("Forecast_Target_Stock")
    gap = nums("Forecast_Stock_Gap_to_Target").clip(lower=0)
    actual = nums("Forecast_Recommended_Order_Qty").clip(lower=0)
    on_order = nums("On_Order_Qty")
    ready = b.get("Forecast_Available", pd.Series(False, index=b.index)).fillna(False).astype(bool)
    status = b.get("Forecast_Supply_Action", pd.Series("", index=b.index)).fillna("").astype(str)
    reasons=[]
    for i in range(n):
        a = float(actual.iloc[i]); s = float(supply.iloc[i]); r = float(reorder.iloc[i]);
        t = float(target.iloc[i]); o = float(on_order.iloc[i]); tag = str(status.iloc[i]);
        if tag == "Urgent — OOS Before ETA":
            reason = "Stockout risk before inbound ETA: expedite / verify delivery; order quantity follows reorder policy"
        elif a > 0:
            reason = "Projected supply at/below reorder point; top up toward target"
        elif tag == "Inbound Covered" or (o > 0 and s > r + 1e-9):
            reason = "Inbound supply covers reorder point; no new order now"
        elif s < t - 1e-9 and s > r + 1e-9:
            reason = "Below target but above reorder point; monitor, do not order yet"
        elif s >= t - 1e-9:
            reason = "Projected supply meets/exceeds target; no order"
        elif s <= r + 1e-9 and a == 0:
            reason = "At/below reorder point but no order quantity: inspect target gap / data"
        else:
            reason = "Review policy thresholds and underlying inputs"
        if not bool(ready.iloc[i]):
            reason += " | Legacy-demand fallback: insufficient verified forecast history"
        reasons.append(reason)
    keys=[c for c in ("Store", "Category", "SKU", "Product", "Forecast_Available",
                      "Forecast_Supply_Action") if c in b.columns]
    out=b[keys].copy().reset_index(drop=True)
    out["Projected Supply After ETA"] = supply.to_numpy()
    out["Reorder Point"] = reorder.to_numpy()
    out["Target Stock"] = target.to_numpy()
    out["Gap to Target"] = gap.to_numpy()
    out["Existing Inbound Units"] = on_order.to_numpy()
    out["Recommended Order (CURRENT policy)"] = actual.to_numpy()
    out["Hypothetical Target Top-up (NOT an order)"] = np.ceil(gap.to_numpy())
    out["Reason / Next Step"] = reasons
    return out

def planogram_project_shelf_economics(frame, proposed_shelves, eye_level_shelf,
                                      shelf_position_penalty, elasticity):
    """Return independently reconcilable per-SKU shelf-plan scenario effects.

    A facing-only model misses cases where the optimizer moves a product to a
    different shelf with unchanged facings. This uses the same relative shelf
    attractiveness and 0.85..1.15 guardrails as the existing Manual plan.
    Neither factor is a proven causal demand forecast; both are assumptions.
    """
    f = frame.copy()
    def _attractiveness(shelf):
        return max(0.70, 1.0 - float(shelf_position_penalty) *
                   abs(float(shelf) - float(eye_level_shelf)))

    attr_weighted = {}
    attr_facings = {}
    for shelf_num, blocks in proposed_shelves.items():
        for block in blocks:
            sku = str(block["SKU"])
            count = max(0.0, float(block.get("Manual_Facings", 1)))
            attr_weighted[sku] = attr_weighted.get(sku, 0.0) + count * _attractiveness(shelf_num)
            attr_facings[sku] = attr_facings.get(sku, 0.0) + count

    f["Current_Shelf_Attractiveness"] = f["Current_Shelf"].apply(_attractiveness)
    f["Optimized_Shelf_Attractiveness"] = f.apply(
        lambda r: attr_weighted.get(str(r["SKU"]), 0.0) /
        attr_facings.get(str(r["SKU"]), 1.0)
        if attr_facings.get(str(r["SKU"]), 0.0) > 0
        else r["Current_Shelf_Attractiveness"], axis=1)
    f["Optimized_Shelf_Factor"] = (
        f["Optimized_Shelf_Attractiveness"] /
        f["Current_Shelf_Attractiveness"].replace(0, 1)
    ).clip(lower=0.85, upper=1.15)
    f["Facing_Delta"] = f["Suggested_Facings"] - f["Current_Facings"]
    f["Optimized_Facing_Factor"] = (1.0 + float(elasticity) * f["Facing_Delta"]).clip(lower=0.75)
    f["Projected_Units"] = (
        f["Weekly_Units"] * f["Optimized_Facing_Factor"] * f["Optimized_Shelf_Factor"]
    ).where(f["Suggested_Facings"] > 0, 0.0).clip(lower=0.0)
    f["Projected_Revenue"] = f["Projected_Units"] * f["Unit_Price"]
    f["Projected_Margin"] = f["Projected_Revenue"] * f["Gross_Margin_Pct"]
    f["Revenue_Contribution"] = f["Projected_Revenue"] - f["Weekly_Revenue"]
    f["Margin_Contribution"] = f["Projected_Margin"] - f["Weekly_Margin"]
    return f


def forecast_resolve_duplicate_weeks(hist, units_col):
    """Resolve identical file re-uploads; quarantine contradictory weekly rows.

    A raw sum of same Store/Category/SKU/Week records doubles the demand when
    overlapping files are uploaded. Exact same observations may be de-duplicated
    while conflicting observations are excluded for their whole Store-SKU
    pending source correction, never guessed or silently summed.
    """
    if hist is None or hist.empty:
        return hist.copy(), {"identical_rows": 0, "conflicted_skus": 0, "conflicted_keys": 0}
    h = hist.copy()
    keys = ["Store", "Category", "SKU", "_Date"]
    fields = [units_col] + [c for c in (
        "Revenue", "Promo_Flag", "OOS_Days", "Actual_Unit_Price",
        "Base_Unit_Price", "Ending_Stock_Units") if c in h.columns and c != units_col]
    # Numeric type normalization makes equivalent 10 vs 10.0 observations identical.
    for c in fields:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    distinct = h.drop_duplicates(subset=keys + fields, keep="first")
    conflicts = distinct.groupby(keys, dropna=False).size()
    conflicted = conflicts[conflicts > 1]
    if len(conflicted):
        rejected = set((str(a), str(b), str(c)) for a, b, c, _ in conflicted.index)
        mask = h.apply(lambda r: (str(r["Store"]), str(r["Category"]), str(r["SKU"])) in rejected, axis=1)
        distinct = distinct.loc[~distinct.apply(
            lambda r: (str(r["Store"]), str(r["Category"]), str(r["SKU"])) in rejected,
            axis=1)].copy()
    else:
        rejected = set()
    return distinct, {"identical_rows": int(len(h)-len(h.drop_duplicates(subset=keys+fields))),
                      "conflicted_skus":len(rejected), "conflicted_keys":len(conflicted)}


def promo_profitability_rates(gross_profit, net_sales, purchase_cost):
    """Sales-based gross margin and purchase-cost-based markup, in %.

    Supplier funding can contribute to the effective GP numerator, but it does
    not also reduce the purchase-cost denominator. A separately agreed supplier
    cost discount *does* reduce purchase cost. A zero/nonpositive denominator
    is undefined (NaN), never an invented 0%.
    """
    gm = float(gross_profit)
    sales = float(net_sales)
    cost = float(purchase_cost)
    return (100.0 * gm / sales if sales > 0 else float('nan'),
            100.0 * gm / cost if cost > 0 else float('nan'))

def promo_detect_scenario_inputs(row):
    """Treat populated commercial cells as simultaneous SKU scenario changes.

    Price priority: explicit ex-VAT price > price change %. Demand priority:
    explicitly entered units (including zero) > positive target net sales >
    nonzero unit change > price-response Auto Forecast > unchanged baseline.
    Funding and supplier cost support NEVER replace these demand inputs.
    Any populated economic input activates the SKU without a user-selected mode.
    """
    def num(field, default=0.0):
        value = pd.to_numeric(pd.Series([row.get(field, default)]), errors="coerce").iloc[0]
        return float(value) if pd.notna(value) else float(default)
    raw_units = pd.to_numeric(pd.Series([row.get("Scenario Units", float("nan"))]), errors="coerce").iloc[0]
    manual_units = bool(pd.notna(raw_units))
    price_entered = num("Scenario Selling Price €") > 0
    price_delta = abs(num("Price Change %")) > 1e-10
    target_entered = num("Target Net Sales €") > 0
    units_delta = abs(num("Unit Change %")) > 1e-10
    discount_entered = num("Supplier Cost Discount %") > 0
    funding_entered = num("Funding Value") > 0
    changed = any((price_entered, price_delta, manual_units, target_entered,
                   units_delta, discount_entered, funding_entered))
    if manual_units:
        mode = "Manual Units"
    elif target_entered:
        mode = "Target Net Sales"
    elif units_delta:
        mode = "Unit Change %"
    elif price_entered or price_delta:
        mode = "Auto Forecast (Historical / Fallback)"
    else:
        mode = "Baseline Units"
    return {
        "apply": bool(row.get("Apply", False)) or changed,
        "mode": mode,
        "trigger": "Entered scenario fields" if changed else ("Apply checkbox" if bool(row.get("Apply", False)) else "Baseline"),
        "price_conflict": price_entered and price_delta,
        "demand_conflict": manual_units and (target_entered or units_delta) or target_entered and units_delta,
    }


def promo_editor_values_equal(a, b):
    """Compare Streamlit data_editor cell values without false changes from NaN/dtypes."""
    try:
        if pd.isna(a) and pd.isna(b):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_)) and bool(a) == bool(b)
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        return bool(np.isclose(float(a), float(b), rtol=1e-10, atol=1e-9, equal_nan=True))
    return str(a) == str(b)


def promo_resolve_funding_type(funding_type, funding_value):
    """Resolve manual funding inputs, never silently throw away a positive value.

    The editor starts at None, so pre-existing positive values with None would
    previously be ignored. As an explicit *scenario-only* convention, interpret
    those values as a fixed, campaign-total amount and prominently disclose it.
    €/unit and percentage calculations ALWAYS require their explicit type.
    """
    declared = str(funding_type).strip()
    value = max(float(funding_value or 0.0), 0.0)
    if declared in ("", "None", "nan") and value > 0:
        return "Fixed Campaign Amount", True
    return (declared if declared else "None"), False


def promo_funding_euros(funding_type, funding_value, scenario_units,
                        scenario_sales, current_price, scenario_price):
    """Single-store funding calculator (amount is campaign-total when fixed)."""
    funding_type, assumed = promo_resolve_funding_type(funding_type, funding_value)
    units = max(float(scenario_units), 0.0)
    sales = max(float(scenario_sales), 0.0)
    value = max(float(funding_value), 0.0)
    if funding_type == "Fixed €/Unit":
        amount = units * value
    elif funding_type == "% of Sales":
        amount = sales * value / 100.0
    elif funding_type == "% of Price Reduction":
        amount = units * max(float(current_price) - float(scenario_price), 0.0) * value / 100.0
    elif funding_type == "Fixed Campaign Amount":
        amount = value
    else:
        amount = 0.0
    return amount, funding_type, assumed


try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    _STATSMODELS_AVAILABLE = True
except Exception:
    ExponentialSmoothing = None
    _STATSMODELS_AVAILABLE = False

@st.cache_data(show_spinner=False, max_entries=32)
def dataframe_to_xlsx_bytes(df_to_export, sheet_name="Data"):
    """Create a true .xlsx workbook so Excel opens fields in separate columns."""
    output = BytesIO()
    safe_name = str(sheet_name)[:31] or "Data"
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        export_df = df_to_export.copy()
        export_df.to_excel(writer, sheet_name=safe_name, index=False)
        workbook = writer.book
        worksheet = writer.sheets[safe_name]
        header_fmt = workbook.add_format({
            "bold": True,
            "font_color": "white",
            "bg_color": "#1F4E78",
            "border": 1,
            "align": "center",
            "valign": "vcenter",
        })
        for c, col in enumerate(export_df.columns):
            worksheet.write(0, c, col, header_fmt)
        worksheet.freeze_panes(1, 0)
        if len(export_df.columns):
            worksheet.autofilter(0, 0, len(export_df), len(export_df.columns) - 1)
        for c, col in enumerate(export_df.columns):
            # Select columns by POSITION, not label: a legacy view can contain duplicate labels.
            # df[col] would return a DataFrame and .tolist() would crash.
            values = export_df.iloc[:, c].astype(str).head(250).tolist()
            max_len = max([len(str(col))] + [len(str(v)) for v in values]) if values else len(str(col))
            worksheet.set_column(c, c, min(max(max_len + 2, 11), 34))
    return output.getvalue()



# =========================================================
# V5.9.56 — SUPPLIER DEEP RESEARCH / SOURCE-BASED LOCAL EXCEL LOG
# Optional web packages: python -m pip install ddgs requests beautifulsoup4
# No Ollama / paid AI / automatic purchasing or contact actions.
# =========================================================
from pathlib import Path as _sr_Path
from urllib.parse import urlparse as _sr_urlparse, urljoin as _sr_urljoin
from datetime import datetime as _sr_datetime, timezone as _sr_timezone
from concurrent.futures import ThreadPoolExecutor as _sr_ThreadPoolExecutor, as_completed as _sr_as_completed
import re as _sr_re
import os as _sr_os
import tempfile as _sr_tempfile
import uuid as _sr_uuid

_SR_COLUMNS = [
    "Lead_ID", "First_Seen_UTC", "Last_Seen_UTC", "Product_Search",
    "Target_Market", "Requested_Supplier_Type", "Company_Candidate", "Website",
    "Website_Domain", "Supplier_Type_Signal", "Verification_Status", "Country_Verified",
    "Address_As_Published", "Contact_Email", "Contact_Phone", "Contact_Page",
    "Products_Mentioned", "Private_Label_OEM", "Certifications_Claimed",
    "MOQ", "Quoted_Price", "Lead_Time", "Payment_Terms", "Delivery_Region",
    "Source_URLs", "Search_Snippet", "Evidence_Notes", "Outreach_Status", "Priority", "Buyer_Notes"
]
_SR_MANUAL = ["Outreach_Status", "Priority", "Buyer_Notes"]
_SR_SOURCES = ["Run_ID", "Collected_UTC", "Website_Domain", "Evidence_Type", "Source_URL", "Page_Title", "Evidence_Excerpt"]
_SR_RUNS = ["Run_ID", "Started_UTC", "Product_Search", "Target_Market", "Requested_Supplier_Type", "Queries_Used", "Leads_Found", "Sources_Captured", "Search_Warnings"]
_SR_SHEETS = {"Supplier Leads":_SR_COLUMNS,"Source Evidence":_SR_SOURCES,"Research Runs":_SR_RUNS}
_SR_EXCLUDED_DOMAINS = {
    "google.com","bing.com","duckduckgo.com","youtube.com","facebook.com","instagram.com",
    "linkedin.com","amazon.com","alibaba.com","aliexpress.com","made-in-china.com",
    "indiamart.com","europages.com","kompass.com","pinterest.com","wikipedia.org",
    "reddit.com","globalsources.com","tradekey.com","exporthub.com",
}


def sr_public_website(url):
    """Only fetch public-looking HTTPS DNS hostnames, never localhost/IP literals."""
    try:
        p = _sr_urlparse(str(url).strip())
        host = (p.hostname or "").lower().strip(".")
        if p.scheme != "https" or not host or "." not in host or p.username or p.password:
            return False
        if any(host == bad or host.endswith("."+bad) for bad in ("localhost","local","internal","test","invalid")):
            return False
        if not _sr_re.fullmatch(r"[a-z0-9.-]+", host) or not _sr_re.search(r"[a-z]", host):
            return False
        if host.startswith("127.") or host.startswith("10.") or host.startswith("192.168."):
            return False
        return True
    except Exception:
        return False


def sr_domain(url):
    try:
        return (_sr_urlparse(str(url)).hostname or "").lower().removeprefix("www.")
    except Exception:
        return ""


def sr_is_directory(url):
    host = sr_domain(url)
    return any(host == x or host.endswith("." + x) for x in _SR_EXCLUDED_DOMAINS)


def sr_is_recruitment_result(url, title="", snippet=""):
    """Filter employment services, not genuine manufacturers with a careers page.

    Search snippets alone cannot positively validate a supplier, but a
    recruitment-company website or recruitment-only result is off-topic.
    """
    host=sr_domain(url)
    blocked={"jobsplus.gov.mt","jobsplus.mt","jobsinmalta.com","keepmeposted.com.mt",
             "indeed.com","glassdoor.com","monster.com","reed.co.uk"}
    if any(host==d or host.endswith("."+d) for d in blocked):
        return True
    if _sr_re.search(r"(?:^|[.-])(recruit(?:ment|er|ing)?|staffing|jobboard|jobportal|careers)(?:[.-]|$)",host):
        return True
    content=(str(title)+" "+str(snippet)).lower()
    return bool(_sr_re.search(r"\b(?:recruitment agency|staffing agency|employment agency|"
                              r"job vacancies|job vacancies in|recruitment services|"
                              r"jobs portal|job board|talent acquisition agency)\b",content))


def sr_queries(product, market, supplier_type):
    term = " ".join(str(product).split())
    loc = "" if str(market).strip().lower() in ("", "worldwide", "global", "all countries") else " " + str(market).strip()
    roles = []
    if supplier_type in ("Both", "Manufacturer / Producer"):
        roles += [f'"{term}" manufacturer factory private label{loc}', f'"{term}" producer OEM tissue mill{loc}']
    if supplier_type in ("Both", "Wholesaler / Distributor"):
        roles += [f'"{term}" wholesale distributor bulk supplier{loc}', f'"{term}" wholesaler trade supplier{loc}']
    return roles[:4]


def sr_search_hits(product, market, supplier_type, results_per_query=7, search_function=None):
    """Real web search; no seeded/fabricated company names. Returns lead candidates + search evidence."""
    if search_function is None:
        try:
            from ddgs import DDGS
        except ImportError as exc:
            raise RuntimeError("Web search library missing. In CMD run: python -m pip install ddgs requests beautifulsoup4") from exc
        def search_function(q, limit):
            with DDGS(timeout=12) as client:
                return list(client.text(q, max_results=limit))
    found, evidence, warnings = {}, [], []
    queries = sr_queries(product, market, supplier_type)
    for q in queries:
        try:
            hits = search_function(q, int(results_per_query)) or []
        except Exception as exc:
            warnings.append(f"Search failed for '{q}': {type(exc).__name__} — {str(exc)[:180]}")
            continue
        for hit in hits:
            url = str(hit.get("href") or hit.get("url") or "").strip()
            if not sr_public_website(url) or sr_is_directory(url):
                continue
            domain = sr_domain(url)
            title = str(hit.get("title") or "").strip()[:260]
            snippet = str(hit.get("body") or hit.get("snippet") or "").strip()[:650]
            evidence.append({"Website_Domain":domain,"Evidence_Type":"Search result (unverified)",
                             "Source_URL":url,"Page_Title":title,"Evidence_Excerpt":snippet})
            if domain not in found:
                found[domain] = {"url":url,"title":title,"snippet":snippet,"domain":domain}
    return list(found.values()), evidence, warnings, queries


def sr_parse_public_page(url, fetch_function=None):
    """Retrieve a single public HTTPS page without following redirects to private/internal endpoints."""
    if not sr_public_website(url):
        raise ValueError("Unsafe/non-HTTPS website URL")
    if fetch_function is None:
        import requests
        res = requests.get(url, timeout=(4, 7), allow_redirects=False,
                           headers={"User-Agent":"Mozilla/5.0 (compatible; PlanogramSupplierResearch/1.0; public business research)"},
                           stream=True)
        res.raise_for_status()
        if res.status_code in (301,302,303,307,308):
            raise ValueError("Website redirected; page not verified")
        if "html" not in res.headers.get("Content-Type", "").lower():
            raise ValueError("Non-HTML response")
        buf = bytearray()
        for part in res.iter_content(chunk_size=8192):
            buf.extend(part)
            if len(buf) >= 600000:
                break
        html = bytes(buf).decode(res.encoding or "utf-8", errors="replace")
    else:
        html = str(fetch_function(url))
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise RuntimeError("HTML parser missing: python -m pip install beautifulsoup4") from exc
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()
    title = (soup.title.get_text(" ", strip=True) if soup.title else "")[:200]
    site_meta = soup.find("meta", attrs={"property":"og:site_name"})
    site_name = str(site_meta.get("content") or "").strip()[:120] if site_meta else ""
    text = " ".join(soup.stripped_strings)[:65000]
    emails = set(_sr_re.findall(r"\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b", text, flags=_sr_re.I))
    phones = set()
    related = []
    for a in soup.find_all("a", href=True):
        href = str(a.get("href") or "").strip()
        if href.lower().startswith("mailto:"):
            emails.add(href[7:].split("?")[0].strip())
        if href.lower().startswith("tel:"):
            phones.add(href[4:].split("?")[0].strip())
        label = (a.get_text(" ", strip=True) + " " + href).lower()
        if any(t in label for t in ("contact", "about us", "about-us", "impressum", "kontakt", "products", "product-range")):
            link = _sr_urljoin(url, href)
            if sr_public_website(link) and sr_domain(link) == sr_domain(url) and link != url:
                related.append(link)
    return {"url":url,"title":title,"site_name":site_name,"text":text,
            "emails":sorted(emails)[:4],"phones":sorted(phones)[:4],"related":list(dict.fromkeys(related))[:8]}


def sr_profile_candidate(hit, product, market, supplier_type, fetch_function=None, max_extra_pages=2):
    """Assemble only observed signals; never fabricate supplier price, MOQ or certifications."""
    domain = hit["domain"]
    website = "https://" + domain
    pages, issues = [], []
    for url in [website, hit["url"]]:
        try:
            page = sr_parse_public_page(url, fetch_function)
            pages.append(page)
            break
        except Exception as exc:
            issues.append(f"{type(exc).__name__}: {str(exc)[:70]}")
    if pages and max_extra_pages:
        extras = pages[0]["related"]
        # Prioritise published contact and product/about pages; no guessed URLs.
        extras = sorted(extras, key=lambda u: (0 if "contact" in u.lower() else 1, 0 if "product" in u.lower() else 1))
        for url in extras[:max_extra_pages]:
            try:
                pages.append(sr_parse_public_page(url, fetch_function))
            except Exception as exc:
                issues.append(f"{url}: {type(exc).__name__}")
    fulltext = " ".join(p["text"] for p in pages)
    lower = fulltext.lower()
    maker = any(term in lower for term in ("we manufacture", "our factory", "our mill", "our production", "production facility", "tissue manufacturer", "manufacturing facilities"))
    wholesale = any(term in lower for term in ("wholesaler", "wholesale", "distributor", "distribution network", "trade supply"))
    role = ("Manufacturer and wholesaler signals" if maker and wholesale else
            "Manufacturer signal" if maker else "Wholesaler/distributor signal" if wholesale else "Type not verified")
    product_tags = [token for token in ("toilet paper","toilet tissue","jumbo roll","kitchen towel","facial tissue","paper towel","napkin","tissue paper","private label","oem") if token in lower]
    if product.strip().lower() in lower and product.strip().lower() not in product_tags:
        product_tags.insert(0, product.strip().lower())
    certs = [label for label,pattern in (("FSC",r"\bFSC\b"),("PEFC",r"\bPEFC\b"),("ISO 9001",r"\bISO\s*9001\b"),("ISO 14001",r"\bISO\s*14001\b"),("BRC",r"\bBRC\b")) if _sr_re.search(pattern,fulltext,flags=_sr_re.I)]
    moq = "Not published"
    moq_match = _sr_re.search(r"(?:minimum order quantity|\bMOQ\b)\s*[:\-=]\s*(\d[\d,.]*\s*(?:cartons|boxes|pallets|rolls|pcs|units|cases))\b",fulltext,flags=_sr_re.I)
    if moq_match:
        moq = moq_match.group(1).strip()
    emails = list(dict.fromkeys(e for p in pages for e in p["emails"]))
    phones = list(dict.fromkeys(e for p in pages for e in p["phones"]))
    contact = next((p["url"] for p in pages if "contact" in p["url"].lower()),"")
    name = next((p["site_name"] for p in pages if p["site_name"]), "")
    if not name:
        title = pages[0]["title"] if pages else hit["title"]
        name = _sr_re.split(r"\s+[|–—-]\s+",title)[0].strip() if title else ""
    if not name or len(name)>100 or len(name)<2:
        name = domain.split(".")[0].replace("-"," ").title()
    status = "Website inspected — supplier identity not independently verified" if pages else "Search result only — needs verification"
    urls = list(dict.fromkeys([hit["url"]]+[p["url"] for p in pages]))
    values = dict.fromkeys(_SR_COLUMNS, "")
    values.update({
        "Product_Search":str(product).strip(),"Target_Market":str(market).strip() or "Worldwide",
        "Requested_Supplier_Type":supplier_type,"Company_Candidate":name[:140],
        "Website":website,"Website_Domain":domain,"Supplier_Type_Signal":role,
        "Verification_Status":status,"Country_Verified":"Not verified",
        "Address_As_Published":"Not published","Contact_Email":"; ".join(emails[:3]) or "Not published",
        "Contact_Phone":"; ".join(phones[:3]) or "Not published","Contact_Page":contact or "Not found",
        "Products_Mentioned":"; ".join(product_tags) or "Not independently verified",
        "Private_Label_OEM":"Mentioned on website (verify)" if any(x in lower for x in ("private label","own label","oem")) else "Not verified",
        "Certifications_Claimed":"; ".join(certs)+" (website claims; verify)" if certs else "Not published",
        "MOQ":moq,"Quoted_Price":"Not published","Lead_Time":"Not published",
        "Payment_Terms":"Not published","Delivery_Region":"Not verified",
        "Source_URLs":" | ".join(urls),"Search_Snippet":hit["snippet"],
        "Evidence_Notes": " | ".join(issues[:3]) if issues else "Official domain inferred from web result; check company identity",
        "Outreach_Status":"Not contacted","Priority":"Unreviewed","Buyer_Notes":"",
    })
    evidence = [{"Website_Domain":domain,"Evidence_Type":"Company website (observed)","Source_URL":p["url"],
                 "Page_Title":p["title"],"Evidence_Excerpt":p["text"][:650]} for p in pages]
    return values, evidence


def sr_research(product, market, supplier_type, max_companies=12, search_function=None, fetch_function=None, max_extra_pages=2):
    hits, sources, warnings, queries = sr_search_hits(product, market, supplier_type, search_function=search_function)
    selected = hits[:int(max_companies)]
    leads = []
    # 4 workers keep searches responsive without heavy local CPU usage.
    with _sr_ThreadPoolExecutor(max_workers=4) as executor:
        tasks = {executor.submit(sr_profile_candidate,hit,product,market,supplier_type,fetch_function,max_extra_pages):hit for hit in selected}
        for task in _sr_as_completed(tasks):
            hit = tasks[task]
            try:
                lead, ev = task.result()
                leads.append(lead)
                sources.extend(ev)
            except Exception as exc:
                warnings.append(f"Website {hit['domain']}: {type(exc).__name__}: {str(exc)[:130]}")
    leads.sort(key=lambda r:r["Company_Candidate"].casefold())
    return leads,sources,warnings,queries


def sr_clean_excel_cell(value):
    """Do not execute untrusted website text as Excel formulas."""
    if value is None:
        return ""
    value = str(value).replace("\x00", "")[:3000]
    if value.lstrip().startswith(("=","+","-","@")):
        value = "'" + value
    return value


def sr_log_path():
    return _sr_Path(__file__).resolve().parent / "Supplier_Research_Log.xlsx"


def sr_read_log(path):
    if not path.exists():
        return {name:pd.DataFrame(columns=cols) for name,cols in _SR_SHEETS.items()}
    existing = pd.read_excel(path,sheet_name=None,dtype=str,keep_default_na=False)
    return {name:existing.get(name,pd.DataFrame(columns=cols)).reindex(columns=cols,fill_value="") for name,cols in _SR_SHEETS.items()}


def sr_write_log(path, frames):
    """Atomic replace: locked/corrupt files do not get silently overwritten."""
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp = _sr_tempfile.mkstemp(prefix="supplier_research_",suffix=".xlsx",dir=str(path.parent))
    _sr_os.close(fd)
    try:
        with pd.ExcelWriter(tmp,engine="xlsxwriter",engine_kwargs={"options":{"strings_to_formulas":False,"strings_to_urls":False}}) as writer:
            for name,cols in _SR_SHEETS.items():
                frame = frames[name].reindex(columns=cols,fill_value="").fillna("")
                frame = frame.apply(lambda col:col.map(sr_clean_excel_cell))
                frame.to_excel(writer,index=False,sheet_name=name)
                sheet = writer.sheets[name]
                book = writer.book
                hdr = book.add_format({"bold":True,"font_color":"#FFFFFF","bg_color":"#164E63","text_wrap":True,"valign":"vcenter"})
                sheet.set_row(0,34)
                for j,col in enumerate(cols):
                    sheet.write(0,j,col,hdr)
                    width=34 if col in ("Source_URLs","Evidence_Excerpt","Buyer_Notes","Evidence_Notes") else 23 if len(col)>14 else 17
                    sheet.set_column(j,j,width)
                sheet.freeze_panes(1,0)
                if len(cols):
                    sheet.autofilter(0,0,len(frame),len(cols)-1)
        _sr_os.replace(tmp,path)
    finally:
        if _sr_os.path.exists(tmp):
            _sr_os.remove(tmp)


def sr_save_research(path,product,market,supplier_type,leads,sources,warnings,queries,now=None):
    """Append every research run and evidence, update unique leads without losing buyer notes."""
    now = now or _sr_datetime.now(_sr_timezone.utc).isoformat(timespec="seconds")
    run_id = "SR-" + _sr_uuid.uuid4().hex[:12].upper()
    frames = sr_read_log(path)
    old = frames["Supplier Leads"].copy()
    index = {str(r.get("Website_Domain","")).lower():i for i,r in old.iterrows() if str(r.get("Website_Domain","")).strip()}
    new_rows=0
    for r in leads:
        clean = {col:sr_clean_excel_cell(r.get(col,"")) for col in _SR_COLUMNS}
        domain = clean["Website_Domain"].lower()
        if domain in index:
            idx=index[domain]
            for col in _SR_COLUMNS:
                if col in _SR_MANUAL+ ["Lead_ID","First_Seen_UTC"]:
                    continue
                old.at[idx,col]=clean[col]
            old.at[idx,"Last_Seen_UTC"]=now
        else:
            clean["Lead_ID"]="SUP-" + _sr_uuid.uuid4().hex[:12].upper()
            clean["First_Seen_UTC"]=now
            clean["Last_Seen_UTC"]=now
            old = pd.concat([old,pd.DataFrame([clean])],ignore_index=True)
            index[domain]=len(old)-1
            new_rows+=1
    frames["Supplier Leads"]=old
    ev_rows = [{"Run_ID":run_id,"Collected_UTC":now,**{c:sr_clean_excel_cell(s.get(c,"")) for c in _SR_SOURCES if c not in ("Run_ID","Collected_UTC")}} for s in sources]
    if ev_rows:
        frames["Source Evidence"]=pd.concat([frames["Source Evidence"],pd.DataFrame(ev_rows)],ignore_index=True)
    runrow={"Run_ID":run_id,"Started_UTC":now,"Product_Search":product,"Target_Market":market or "Worldwide",
            "Requested_Supplier_Type":supplier_type,"Queries_Used":" | ".join(queries),
            "Leads_Found":str(len(leads)),"Sources_Captured":str(len(sources)),"Search_Warnings":" | ".join(warnings)[:1600]}
    frames["Research Runs"]=pd.concat([frames["Research Runs"],pd.DataFrame([runrow])],ignore_index=True)
    sr_write_log(path,frames)
    return run_id,new_rows,len(old)


def sr_save_review_changes(path,updates):
    frames=sr_read_log(path)
    leads=frames["Supplier Leads"].copy()
    update_by_id={str(r.get("Lead_ID","")):r for _,r in updates.iterrows()}
    for i,r in leads.iterrows():
        newer=update_by_id.get(str(r["Lead_ID"]))
        if newer is None:
            continue
        for col in _SR_MANUAL:
            leads.at[i,col]=sr_clean_excel_cell(newer.get(col,""))
    frames["Supplier Leads"]=leads
    sr_write_log(path,frames)
    return len(leads)



# =========================================================
# V5.9.56 — EVIDENCE-BASED SUPPLIER QUALIFICATION / DEEP RESEARCH
# Runs only when user clicks Research; no local AI, no automatic outreach.
# =========================================================
import ipaddress as _sr55_ipaddress
import socket as _sr55_socket
import json as _sr55_json
import shutil as _sr55_shutil

_SR55_MORE_LEAD_COLUMNS = [
    "Residence_Status", "Residence_Country", "Residence_Evidence_URL", "Residence_Type",
    "Company_Name_Basis", "Product_Relevance", "Product_Evidence_URL",
    "Supplier_Type_Evidence_URL", "Market_Fit", "Market_Evidence_URL",
    "Registered_Address_Claim", "Registration_Claim", "Private_Label_Evidence_URL",
    "Website_Pages_Checked", "Independent_References", "Qualification_Score",
    "Qualification_Status", "Suggested_Buyer_Action", "Unverified_Items", "Research_Depth", "Research_Context_Key",
]
_SR55_EXCLUDED_COLUMNS = ["Run_ID", "Collected_UTC", "Product_Search", "Target_Market", "Candidate_Title", "Website", "Reason", "Source_URL"]
_SR55_RUN_COLUMNS = ["Shortlisted", "Further_Check", "Excluded", "Depth"]
for _sr55_col in _SR55_MORE_LEAD_COLUMNS:
    if _sr55_col not in _SR_COLUMNS:
        _SR_COLUMNS.append(_sr55_col)
for _sr55_col in ["Evidence_Claim", "Evidence_Confidence"]:
    if _sr55_col not in _SR_SOURCES:
        _SR_SOURCES.append(_sr55_col)
for _sr55_col in _SR55_RUN_COLUMNS:
    if _sr55_col not in _SR_RUNS:
        _SR_RUNS.append(_sr55_col)
_SR_SHEETS = {"Supplier Leads":_SR_COLUMNS,"Source Evidence":_SR_SOURCES,
              "Research Runs":_SR_RUNS,"Excluded Results":_SR55_EXCLUDED_COLUMNS}

_SR_EXCLUDED_DOMAINS.update({
    "industrystock.com", "industrystock.de", "europages.co.uk", "europages.de",
    "europages.fr", "europages.eu", "wlw.de", "wer-liefert-was.de",
    "go4worldbusiness.com", "directindustry.com", "thomasnet.com",
    "tradeindia.com", "exportersindia.com", "globalspec.com", "yellowpages.com",
    "yell.com", "tradewheel.com", "exporters.sg", "kompass.de",
})

_SR55_GENERIC_NAMES = {
    "products", "products & services", "services", "home", "homepage", "home page",
    "toilet paper", "toilettenpapier", "grosshandel toilettenpapier deutschland",
    "private label", "company", "contact", "contact us", "about", "about us",
    "supplier", "suppliers", "manufacturer", "manufacturers", "wholesale", "wholesaler",
    "paper products", "tissue paper", "catalogue", "product catalogue", "index",
}
_SR55_EXCLUSION_TERMS = (
    "compare suppliers", "find suppliers", "supplier directory", "business directory",
    "top 10 manufacturers", "top manufacturers", "list of suppliers", "best suppliers",
    "suppliers & manufacturers", "supplier listings", "browse suppliers",
)
_SR55_COUNTRY_WORDS = {
    "germany": ("germany", "deutschland", "bundesrepublik deutschland"),
    "united kingdom": ("united kingdom", "great britain", "england", "scotland", "wales", "uk"),
    "uk": ("united kingdom", "great britain", "england", "scotland", "wales", "uk"),
    "turkey": ("turkey", "türkiye", "turkiye"),
    "france": ("france", "frankreich"),
    "italy": ("italy", "italia", "italien"),
    "spain": ("spain", "españa", "espana", "spanien"),
    "poland": ("poland", "polska", "polen"),
}
_SR55_PRODUCT_ALIASES = {
    "toilet paper": ("toilet paper", "toilet tissue", "toilettenpapier", "toiletten-papier", "klopapier", "wc papier", "wc-papier", "toilet roll", "toilet rolls", "papier toilette"),
    "laundry detergent": ("laundry detergent", "washing powder", "waschmittel", "laundry liquid"),
}
_SR55_ROLE_PATTERNS = {
    "Manufacturer": (r"\b(?:we manufacture|our factory|our factories|our own production|our paper mill|we produce|our production facility|tissue producer|tissue manufacturer|manufacturer of|we are a manufacturer|hersteller|herstellung|produzent|papierfabrik|produktionsstandort|wir produzieren|eigen(?:e|er) produktion)\b",),
    "Wholesaler": (r"\b(?:wholesale|wholesaler|distributor|distribution partner|wholesale supplier|großhandel|grosshandel|großhändler|grosshaendler|distribute wholesale)\b",),
}


def sr55_clean_company_name(value):
    s = _sr_re.sub(r"\s+", " ", str(value or "")).strip(" -|—–:·")
    # Strip generic SEO suffixes, retaining company at left where credible.
    s = _sr_re.split(r"\s+[|–—]\s+", s)[0].strip()
    if len(s) < 3 or len(s) > 105 or s.casefold() in _SR55_GENERIC_NAMES:
        return ""
    if _sr_re.search(r"(?i)^(?:toilet paper|top \d+|list of|find|products|hersteller|grosshandel|wholesale suppliers|supplier directory|directory of|supplier listings)\b", s):
        return ""
    return s[:105]


def sr55_hostname_safety(url):
    """DNS public-address preflight for external fetches; redirects remain disabled."""
    if not sr_public_website(url):
        return False
    host = _sr_urlparse(url).hostname
    try:
        # Reject private/reserved IPv4/IPv6 DNS responses, not only URL strings.
        addresses = _sr55_socket.getaddrinfo(host, 443, type=_sr55_socket.SOCK_STREAM)
        return bool(addresses) and all(_sr55_ipaddress.ip_address(x[4][0]).is_global for x in addresses)
    except (ValueError, OSError):
        return False


def sr55_parse_page(url, fetch_function=None):
    if not sr_public_website(url):
        raise ValueError("Unsafe URL")
    if fetch_function is not None:
        raw = str(fetch_function(url))
    else:
        if not sr55_hostname_safety(url):
            raise ValueError("Website DNS resolves to private/reserved IP or could not be checked")
        import requests
        requested_domain=sr_domain(url)
        active=url
        raw=None
        for _redirect in range(3):
            if not sr55_hostname_safety(active):
                raise ValueError("Redirect/website points to an unsafe or unresolvable address")
            with requests.get(active, timeout=(4, 8), allow_redirects=False,
                              headers={"User-Agent":"Mozilla/5.0 (compatible; Planogram-Supplier-Research/2.0; public business research)"},
                              stream=True) as response:
                if response.status_code in (301,302,303,307,308):
                    target=_sr_urljoin(active,response.headers.get("Location", ""))
                    if not sr_public_website(target) or sr_domain(target)!=requested_domain:
                        raise ValueError("Redirect outside supplier domain or to unsafe URL")
                    active=target
                    continue
                response.raise_for_status()
                if "html" not in response.headers.get("Content-Type", "").lower():
                    raise ValueError("Website did not provide HTML")
                buf=bytearray()
                for block in response.iter_content(8192):
                    buf.extend(block)
                    if len(buf)>=750000:
                        break
                raw=bytes(buf).decode(response.encoding or "utf-8",errors="replace")
                url=active # source URL reflects actual HTML page after safe same-domain redirect
                break
        if raw is None:
            raise ValueError("Too many redirects")
    from bs4 import BeautifulSoup
    soup=BeautifulSoup(raw, "html.parser")
    meta=soup.find("meta",attrs={"property":"og:site_name"})
    site_name=str(meta.get("content") or "").strip()[:125] if meta else ""
    organizations=[]
    for tag in soup.find_all("script", type="application/ld+json")[:12]:
        try:
            payload=_sr55_json.loads(tag.string or tag.get_text())
        except (TypeError, ValueError):
            continue
        def walk(item, depth=0):
            if depth>5: return
            if isinstance(item,list):
                for x in item[:20]: walk(x,depth+1)
            if isinstance(item,dict):
                types=str(item.get("@type","")).lower()
                if any(x in types for x in ("organization","corporation","localbusiness","manufacturer")):
                    organizations.append(item)
                if "@graph" in item: walk(item["@graph"],depth+1)
        walk(payload)
    title = (soup.title.get_text(" ",strip=True) if soup.title else "")[:240]
    # Contact addresses often appear in the footer (excluded from generic product text).
    # Capture them only as address evidence; do not count delivery-country lists as offices.
    footer_text = " ".join(x.get_text(" ",strip=True) for x in soup.find_all("footer")[:4])[:9000]
    address_blocks = [x.get_text(" ",strip=True)[:900] for x in soup.find_all("address")[:8]]
    for tag in soup(["head","title","script","style","noscript","nav","svg","footer"]):
        tag.decompose()
    text = " ".join(soup.stripped_strings)[:72000]
    emails=set(_sr_re.findall(r"\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b",text,flags=_sr_re.I))
    phones=set()
    related=[]
    for a in soup.find_all("a",href=True):
        href=str(a.get("href") or "").strip()
        if href.lower().startswith("mailto:"):
            emails.add(href[7:].split("?")[0].strip())
        if href.lower().startswith("tel:"):
            phones.add(href[4:].split("?")[0].strip())
        label=(a.get_text(" ",strip=True)+" "+href).casefold()
        if any(x in label for x in ("contact", "about", "impressum", "kontakt", "product", "produkte",
                                    "private-label", "private label", "eigenmarke", "privatelabel", "oem", "factory", "fabrik", "production", "fertigung", "certif", "zertifikat", "quality", "nachhaltig")):
            link=_sr_urljoin(url,href).split("#")[0]
            if sr_public_website(link) and sr_domain(link)==sr_domain(url) and link!=url:
                related.append(link)
    return {"url":url,"title":title,"site_name":site_name,"organizations":organizations,
            "text":text,"footer_text":footer_text,"address_blocks":address_blocks,
            "emails":sorted(emails)[:6],"phones":sorted(phones)[:6],
            "related":list(dict.fromkeys(related))[:20]}


def sr55_evidence(pages, terms, label, evidence):
    """Cite an exact first-party URL and a small contextual excerpt for every found claim."""
    for page in pages:
        text=page["text"]
        for pattern in terms:
            m=_sr_re.search(pattern,text,flags=_sr_re.I)
            if m:
                excerpt=text[max(0,m.start()-100):min(len(text),m.end()+160)]
                evidence.append({"Website_Domain":sr_domain(page["url"]),"Evidence_Type":"Website claim — not independently verified",
                                 "Source_URL":page["url"],"Page_Title":page["title"],"Evidence_Excerpt":excerpt,
                                 "Evidence_Claim":label,"Evidence_Confidence":"First-party claim"})
                return page["url"],excerpt
    return "",""


# V5.9.56 — country-of-establishment, never delivery-market matching.
# ISO recognition is optional (pycountry is NOT a required dependency).
_SR56_COUNTRIES = {
    "malta":("MT",("malta","gozo","repubblika ta' malta")),
    "germany":("DE",("germany","deutschland")),
    "deutschland":("DE",("germany","deutschland")),
    "united kingdom":("GB",("united kingdom","great britain","england","scotland","wales")),
    "uk":("GB",("united kingdom","great britain","england","scotland","wales")),
    "france":("FR",("france","frankreich")),
    "italy":("IT",("italy","italia")),
    "spain":("ES",("spain","españa","espana")),
    "turkey":("TR",("turkey","türkiye","turkiye")),
    "türkiye":("TR",("turkey","türkiye","turkiye")),
    "poland":("PL",("poland","polska")),
    "netherlands":("NL",("netherlands","nederland","holland")),
    "belgium":("BE",("belgium","belgië","belgie")),
    "ireland":("IE",("ireland","éire")),
    "cyprus":("CY",("cyprus","kıbrıs","kypros")),
    "portugal":("PT",("portugal",)),
    "sweden":("SE",("sweden","sverige")),
    "denmark":("DK",("denmark","danmark")),
    "norway":("NO",("norway","norge")),
    "austria":("AT",("austria","österreich")),
    "switzerland":("CH",("switzerland","schweiz")),
    "greece":("GR",("greece","hellas")),
    "romania":("RO",("romania",)),
    "czech republic":("CZ",("czech republic","czechia")),
    "united states":("US",("united states","usa","united states of america")),
    "usa":("US",("united states","usa","united states of america")),
    "united arab emirates":("AE",("united arab emirates","uae")),
    "india":("IN",("india",)),
    "china":("CN",("china",)),
}


def sr56_market_spec(market):
    value=" ".join(str(market or "").strip().casefold().split())
    if value in ("", "worldwide", "global", "all countries"):
        return "",(),value
    if value in _SR56_COUNTRIES:
        code, names=_SR56_COUNTRIES[value]
        return code,names,value
    try:
        import pycountry
        obj=pycountry.countries.lookup(value)
        return obj.alpha_2,tuple(dict.fromkeys((obj.name.casefold(),
                                                str(getattr(obj,'official_name',obj.name)).casefold()))),value
    except (ImportError, LookupError):
        return "",(value,),value


def sr56_country_code(value):
    v=" ".join(str(value or "").strip().casefold().split())
    if not v: return ""
    for _,(code,names) in _SR56_COUNTRIES.items():
        if v==code.casefold() or v in names:
            return code
    try:
        import pycountry
        return pycountry.countries.lookup(v).alpha_2
    except (ImportError,LookupError):
        return v.upper() if len(v)==2 and v.isalpha() else ""


def sr56_is_contact_page(url):
    return any(x in str(url).casefold() for x in
               ("contact","kontakt","impressum","legal","about","location","office","find-us","find_us","indirizz"))


def sr56_address_claim(pages,market):
    """First-party residence evidence only: postal/registered-office address.

    Structured addressCountry + a usable street/city/postcode or local contact
    address are necessary. A generic Malta mention or shipping region is NOT a base.
    Returns (address, source_url, country_code, address_type, evidence_basis).
    """
    wanted,aliases,_=sr56_market_spec(market)
    candidates=[]
    for page in pages:
        url=page.get('url','')
        for org in page.get('organizations',[]):
            orgtype=str(org.get('@type','')).casefold()
            raw=org.get('address',[])
            addrs=raw if isinstance(raw,list) else [raw]
            for a in addrs:
                if not isinstance(a,dict): continue
                rawcountry=str(a.get('addressCountry','')).strip()
                if isinstance(a.get('addressCountry'),dict):
                    rawcountry=str(a['addressCountry'].get('name','')).strip()
                cc=sr56_country_code(rawcountry)
                pieces=[str(a.get(k,'')).strip() for k in
                        ('streetAddress','postalCode','addressLocality','addressRegion','addressCountry')]
                has_address=bool(pieces[0] or (pieces[1] and pieces[2]))
                if cc and has_address:
                    kind=('Local branch/office' if any(x in orgtype for x in ('localbusiness','store','place'))
                          else 'Company location (registered HQ not proven)')
                    candidates.append((2 if wanted and cc==wanted else 1, ', '.join(x for x in pieces if x),url,cc,kind,
                                       'First-party structured postal address'))
        # For Malta we require a *local postal address*, e.g. BKR 3000 Malta.
        # Merely writing 'shipping to Malta' or Malta in a list never qualifies.
        chunks=[]
        if sr56_is_contact_page(url): chunks.append(page.get('text','')[:15000])
        chunks.extend(page.get('address_blocks',[]))
        chunks.append(page.get('footer_text','')[:9000])
        for chunk in chunks:
            if not chunk: continue
            if wanted=='MT':
                for match in _sr_re.finditer(r'\b[A-Z]{3}\s?\d{4}\b', chunk, _sr_re.I):
                    excerpt=chunk[max(0,match.start()-130):min(len(chunk),match.end()+130)]
                    if not _sr_re.search(r'\b(?:Malta|Gozo)\b',excerpt,_sr_re.I):
                        continue
                    # Exclude shipping/delivery contexts near the postal code.
                    if _sr_re.search(r'(?i)\b(?:ship(?:ping)? to|deliver(?:y)? to|serving|export to)\s+(?:malta|gozo)\b',excerpt):
                        continue
                    candidates.append((2,excerpt.strip(),url,'MT','Local postal address (HQ not proven)','First-party Malta postal/address text'))
                    break
                # Some Maltese companies publish a street address without a
                # postcode. Require an explicit Malta + street on a contact/legal
                # page or in an HTML address/footer block; simple market mentions
                # or delivery destinations alone are insufficient.
                if sr56_is_contact_page(url) or chunk in page.get('address_blocks',[]) or chunk==page.get('footer_text','')[:9000]:
                    street=_sr_re.search(r'(?i)\b(?:Triq\s+[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ .-]{3,55}|\d{1,4}\s*,?\s*(?:Street|Road|Avenue|Triq|Industrial Estate)\b[^,;]{2,65})',chunk)
                    if street:
                        near=chunk[max(0,street.start()-100):min(len(chunk),street.end()+185)]
                        if _sr_re.search(r'(?i)\b(?:Malta|Gozo)\b',near) and not _sr_re.search(r'(?i)\b(?:ship(?:ping)? to|deliver(?:y)? to|export to)\s+Malta\b',near):
                            candidates.append((2,near.strip(),url,'MT','Local street address (HQ not proven)','First-party Malta street/address text'))
            elif wanted:
                # Other markets: address keywords and country name in short range,
                # plus an actual street/postcode pattern. Country alone is insufficient.
                for alias in aliases:
                    for match in _sr_re.finditer(r'\b'+_sr_re.escape(alias)+r'\b',chunk,_sr_re.I):
                        excerpt=chunk[max(0,match.start()-145):min(len(chunk),match.end()+80)]
                        has_address=_sr_re.search(r'(?i)\b(?:address|registered office|head office|headquarters|street|strasse|straße|road|avenue|rue|via|office|contact|indirizzo|sede|postcode|post code)\b',excerpt)
                        has_street=_sr_re.search(r'\b\d{1,6}\s+[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ .-]{3,55}\b',excerpt) or _sr_re.search(r'\b\d{4,6}\b',excerpt)
                        if has_address and has_street and not _sr_re.search(r'(?i)\b(?:shipping to|deliver to|export to)\b',excerpt):
                            candidates.append((2,excerpt.strip(),url,wanted,'Local postal address (HQ not proven)','First-party address text'))
                            break
    if not candidates: return '','','','',''
    candidates.sort(key=lambda x:(x[0], 'contact' in x[2].casefold() or 'impressum' in x[2].casefold()),reverse=True)
    _,address,url,country,kind,basis=candidates[0]
    return address,url,country,kind,basis


def sr56_market_fit(market,address,country_code,pages):
    wanted,aliases,value=sr56_market_spec(market)
    if not value or value in ('worldwide','global','all countries'):
        return 'Market not restricted',''
    if address and country_code and ((wanted and country_code==wanted) or
                                     (not wanted and any(a in address.casefold() for a in aliases))):
        return 'Local establishment address claimed — registry not verified','address'
    if address and country_code and wanted and country_code!=wanted:
        return 'Outside target country — published address in '+country_code,'address'
    for page in pages:
        text=page.get('text','')
        if any(_sr_re.search(r'\b'+_sr_re.escape(alias)+r'\b',text,flags=_sr_re.I) for alias in aliases):
            return 'Target country mentioned — NO local business address',''
    return 'Local establishment NOT established by sources',''


def sr55_quality(lead, pages):
    identity=lead["Company_Name_Basis"]
    product=lead["Product_Relevance"]
    role=lead["Supplier_Type_Signal"]
    market=lead["Market_Fit"]
    inspected=bool(pages)
    if not inspected or product == "Not found on inspected pages":
        return 0,"Excluded — insufficient supplier/product evidence","Find a relevant company product page"
    score=0
    score += 20 if identity in ("Structured Organization data", "Site brand name") else 8 if identity == "Website title" else 0
    score += 25 if product == "Product confirmed on website (claim)" else 8
    if role in ("Manufacturer signal","Wholesaler/distributor signal","Manufacturer and wholesaler signals"):
        score+=20
    if market.startswith("Local establishment address claimed"):
        score+=15
    elif market=="Market not restricted":
        score+=15
    elif market.startswith("Target country mentioned"):
        score+=6
    if lead["Contact_Email"]!="Not published" or lead["Contact_Phone"]!="Not published":
        score+=10
    if lead["Private_Label_OEM"]!="Not verified":
        score+=5
    if lead["Independent_References"]:
        score+=5 # External references are not verification by themselves.
    score=min(score,100)
    if market.startswith("Outside target country"):
        return score,"Excluded — company established outside selected country","Exclude from local-country leads unless local office is shown"
    requested=lead.get("Requested_Supplier_Type", "Both")
    role_ok=(requested=="Both" or
             requested=="Manufacturer / Producer" and "Manufacturer" in role or
             requested=="Wholesaler / Distributor" and ("Wholesaler" in role or "wholesaler" in role))
    market_ok=market.startswith("Local establishment address claimed") or market=="Market not restricted"
    if identity in ("Site brand name","Structured Organization data") and product=="Product confirmed on website (claim)" and role!="Type not verified" and role_ok and market_ok and score>=65:
        return score,"Shortlist — buyer verification required","Verify legal entity, factory/trade role, product specs and request RFQ"
    return score,"Further verification — not yet qualified","Verify company identity, product/role and market fit"


def sr55_check_company(hit,product,market,supplier_type,fetch_function=None,max_extra_pages=6,extra_refs=None):
    domain=hit["domain"]
    website="https://"+domain
    pages=[]; issues=[]; evidence=[]; done=set()
    for url in [website,hit["url"]]:
        if url in done: continue
        done.add(url)
        try:
            pages.append(sr55_parse_page(url,fetch_function))
            break
        except Exception as exc:
            issues.append(f"{url}: {type(exc).__name__} {str(exc)[:80]}")
    if pages and max_extra_pages:
        def rank(url):
            path=url.casefold()
            scores=[(0,("impressum","contact","kontakt","legal")),(1,("about","company","über-uns","ueber-uns")),
                    (2,("product","produkte","tissue","toilet")),(3,("private-label","privatelabel","eigenmarke","oem")),
                    (4,("certif","zertifikat","quality")),(5,("manufactur","factory","production","fabrik"))]
            return min((order for order,words in scores if any(word in path for word in words)),default=8),len(path)
        extra_urls=sorted(pages[0]["related"],key=rank)[:int(max_extra_pages)]
        for url in extra_urls:
            if url in done: continue
            done.add(url)
            try:
                pages.append(sr55_parse_page(url,fetch_function))
            except Exception as exc:
                issues.append(f"{url}: {type(exc).__name__} {str(exc)[:70]}")

    lead=dict.fromkeys(_SR_COLUMNS,"")
    lead.update({"Product_Search":product,"Target_Market":market or "Worldwide",
                 "Requested_Supplier_Type":supplier_type,"Website":website,"Website_Domain":domain,
                 "Contact_Email":"Not published","Contact_Phone":"Not published",
                 "Products_Mentioned":"Not verified","Private_Label_OEM":"Not verified",
                 "MOQ":"Not published","Quoted_Price":"Not published","Lead_Time":"Not published",
                 "Payment_Terms":"Not published","Country_Verified":"Not independently verified",
                 "Address_As_Published":"Not published","Certifications_Claimed":"Not published",
                 "Outreach_Status":"Not contacted","Priority":"Unreviewed","Buyer_Notes":"",
                 "Search_Snippet":hit.get("snippet", ""),"Source_URLs":" | ".join([hit["url"]]+[p["url"] for p in pages]),
                 "Website_Pages_Checked":str(len(pages)),"Research_Depth":"Deep" if max_extra_pages>=4 else "Standard"})
    if not pages:
        lead.update({"Company_Candidate":domain,"Company_Name_Basis":"Domain only",
                     "Product_Relevance":"Not found on inspected pages", "Supplier_Type_Signal":"Type not verified",
                     "Market_Fit":"Local establishment NOT established by sources","Residence_Status":"Unverified — website inaccessible","Residence_Country":"Not proven","Qualification_Score":"0",
                     "Qualification_Status":"Excluded — website not accessible", "Suggested_Buyer_Action":"Check URL manually",
                     "Verification_Status":"Search result only","Evidence_Notes":" | ".join(issues[:5])})
        return lead,evidence
    orgname=""
    for p in pages:
        for org in p["organizations"]:
            orgname=sr55_clean_company_name(org.get("legalName") or org.get("name"))
            if orgname: break
        if orgname: break
    sitename=next((sr55_clean_company_name(p["site_name"]) for p in pages if sr55_clean_company_name(p["site_name"])),"")
    titlename=next((sr55_clean_company_name(p["title"]) for p in pages if sr55_clean_company_name(p["title"])),"")
    name=orgname or sitename or titlename
    basis="Structured Organization data" if orgname else "Site brand name" if sitename else "Website title" if titlename else "Domain only"
    if not name:
        name=domain.split(".")[0].replace("-"," ").title()
    lead["Company_Candidate"]=name
    lead["Company_Name_Basis"]=basis
    evidence.append({"Website_Domain":domain,"Evidence_Type":"Company identification source (unverified)","Source_URL":pages[0]["url"],
                     "Page_Title":pages[0]["title"],"Evidence_Excerpt":f"Company name: {name}; basis: {basis}",
                     "Evidence_Claim":"Identity","Evidence_Confidence":"First-party claim"})
    lower=" ".join(x["text"].lower() for x in pages)
    aliases=_SR55_PRODUCT_ALIASES.get(product.lower().strip(),(product.lower().strip(),))
    present, ex=sr55_evidence(pages,[_sr_re.escape(x) for x in aliases if len(x)>=3],"Product",evidence)
    if present:
        relevance="Product confirmed on website (claim)"
    else:
        present,ex=sr55_evidence(pages,[r"\b(?:tissue|tissue products|hygienepapier|paper hygiene)\b"] if "toilet" in product.lower() else [r"\b"+_sr_re.escape(product.split()[0])+r"\b"],"Related product category",evidence)
        relevance="Related category only — verify exact product" if present else "Not found on inspected pages"
    lead["Product_Relevance"]=relevance; lead["Product_Evidence_URL"]=present
    for label,patterns in _SR55_ROLE_PATTERNS.items():
        url,_=sr55_evidence(pages,patterns,label+" claim",evidence)
        if url:
            lead.setdefault("_role_hits",[]).append(label)
            if not lead["Supplier_Type_Evidence_URL"]:
                lead["Supplier_Type_Evidence_URL"]=url
    roles=lead.pop("_role_hits",[])
    lead["Supplier_Type_Signal"]=("Manufacturer and wholesaler signals" if len(roles)==2 else
                                  "Manufacturer signal" if "Manufacturer" in roles else
                                  "Wholesaler/distributor signal" if "Wholesaler" in roles else "Type not verified")
    label,private_excerpt=sr55_evidence(pages,[r"\bprivate[ -]?label\b",r"\bown[ -]?label\b",r"\bOEM\b",r"\bEigenmarke\b"],"Private label / OEM",evidence)
    lead["Private_Label_OEM"]="Mentioned on website (verify)" if label else "Not verified"
    lead["Private_Label_Evidence_URL"]=label
    certs=[]
    for name,pattern in (("FSC",r"\bFSC\b"),("PEFC",r"\bPEFC\b"),("ISO 9001",r"\bISO\s*9001\b"),("ISO 14001",r"\bISO\s*14001\b"),("BRC",r"\bBRC\b")):
        url,_=sr55_evidence(pages,[pattern],"Certification mention: "+name,evidence)
        if url: certs.append(name)
    lead["Certifications_Claimed"]="; ".join(certs)+" (claims only; issuer verification required)" if certs else "Not published"
    for page in pages:
        m=_sr_re.search(r"(?:minimum order quantity|\bMOQ\b|mindestbestellmenge)\s*[:\-=]\s*(\d[\d,.]*\s*(?:cartons|boxes|pallets|rolls|pcs|units|cases|kartons|paletten))\b",page["text"],flags=_sr_re.I)
        if m:
            lead["MOQ"]=m.group(1).strip()+" (website claim)"
            evidence.append({"Website_Domain":domain,"Evidence_Type":"Website claim — not independently verified","Source_URL":page["url"],
                            "Page_Title":page["title"],"Evidence_Excerpt":m.group(0),"Evidence_Claim":"MOQ","Evidence_Confidence":"First-party claim"})
            break
    emails=list(dict.fromkeys(e for p in pages for e in p["emails"] if "example." not in e.lower()))
    phones=list(dict.fromkeys(e for p in pages for e in p["phones"]))
    lead["Contact_Email"]="; ".join(emails[:3]) if emails else "Not published"
    lead["Contact_Phone"]="; ".join(phones[:3]) if phones else "Not published"
    lead["Contact_Page"]=next((p["url"] for p in pages if any(x in p["url"].lower() for x in ("contact","kontakt","impressum"))),"Not found")
    address,address_url,country_code,residence_type,residence_basis=sr56_address_claim(pages,market)
    for page in pages:
        registration=_sr_re.search(r"\b(?:HRB|HRA)\s*[-:]?\s*\d{3,8}\b|\bcompany (?:registration )?number\s*[:#-]?\s*\d{6,8}\b",page["text"],flags=_sr_re.I)
        if registration:
            lead["Registration_Claim"]=registration.group(0)+" (website claim, registry not checked)"
            evidence.append({"Website_Domain":domain,"Evidence_Type":"Company registration number claimed on website",
                             "Source_URL":page["url"],"Page_Title":page["title"],"Evidence_Excerpt":registration.group(0),
                             "Evidence_Claim":"Registration number","Evidence_Confidence":"Unverified company claim"})
            break
    if address:
        lead["Address_As_Published"]=address[:250]
        lead["Registered_Address_Claim"]=address[:250]
        evidence.append({"Website_Domain":domain,"Evidence_Type":"Website address claim — not registry verified",
                         "Source_URL":address_url,"Page_Title":"Contact / legal information","Evidence_Excerpt":address[:250],
                         "Evidence_Claim":"Address","Evidence_Confidence":"First-party claim"})
    market_status,market_url=sr56_market_fit(market,address,country_code,pages)
    lead["Residence_Status"] = market_status
    lead["Residence_Country"] = country_code or "Not proven"
    lead["Residence_Evidence_URL"] = address_url
    lead["Residence_Type"] = residence_type or "Not proven"
    if address and address_url:
        evidence.append({"Website_Domain":domain,"Evidence_Type":residence_basis,
                         "Source_URL":address_url,"Page_Title":"Local business address (unverified)",
                         "Evidence_Excerpt":address[:350],"Evidence_Claim":"Country of establishment",
                         "Evidence_Confidence":"First-party postal/address claim only"})
    lead["Market_Fit"]=market_status
    lead["Market_Evidence_URL"]=address_url if market_url=="address" else market_url
    lead["Verification_Status"]="First-party evidence only — legal entity and trading terms unverified"
    lead["Independent_References"]=" | ".join((extra_refs or [])[:4])
    lead["Evidence_Notes"]=" | ".join(issues[:4]) if issues else "Company website claims require buyer/legal verification"
    score,status,next_action=sr55_quality(lead,pages)
    if sr_is_recruitment_result(hit.get("url",""),hit.get("title",""),hit.get("snippet","")) or \
       sr_is_recruitment_result(website,name,""):
        status="Excluded — recruitment/employment agency, not a verified supplier"
        score=0
        next_action="Exclude: no direct product manufacturer/distributor evidence"
    # Never declare a company verified solely from its own website or search results.
    if basis=="Domain only" and lead["Supplier_Type_Signal"]=="Type not verified" and any(x in lower[:4500] for x in _SR55_EXCLUSION_TERMS):
        status="Excluded — supplier directory/listing, not a named company"
        score=0
    lead["Qualification_Score"]=str(score)
    lead["Qualification_Status"]=status
    lead["Suggested_Buyer_Action"]=next_action
    gaps=[]
    if basis=="Domain only": gaps.append("Legal company name")
    if relevance!="Product confirmed on website (claim)": gaps.append("Exact product")
    if lead["Supplier_Type_Signal"]=="Type not verified": gaps.append("Manufacturer/wholesaler proof")
    elif supplier_type=="Manufacturer / Producer" and "Manufacturer" not in lead["Supplier_Type_Signal"]:
        gaps.append("Requested manufacturer role")
    elif supplier_type=="Wholesaler / Distributor" and "Wholesaler" not in lead["Supplier_Type_Signal"] and "wholesaler" not in lead["Supplier_Type_Signal"]:
        gaps.append("Requested wholesaler role")
    if not market_status.startswith("Local establishment address claimed") and market_status!="Market not restricted": gaps.append("Registered/local office address in selected country")
    if not emails and not phones: gaps.append("Published contact")
    if not lead["Registration_Claim"]: gaps.append("Published registration number")
    gaps.append("Independent company registration check")
    gaps.extend(("MOQ","Pricing/RFQ","Production capacity","Lead time","Payment terms","Certificate validity"))
    lead["Unverified_Items"]="; ".join(gaps)
    evidence.extend({"Website_Domain":domain,"Evidence_Type":"Company webpage (source context)",
                     "Source_URL":p["url"],"Page_Title":p["title"],"Evidence_Excerpt":p["text"][:450],
                     "Evidence_Claim":"Page inspected","Evidence_Confidence":"First-party content"} for p in pages)
    return lead,evidence


def sr55_queries(product, market, supplier_type):
    baseline=sr_queries(product,market,supplier_type)
    if str(market).casefold().strip() in ("germany","deutschland"):
        term="Toilettenpapier" if "toilet paper" in product.lower() else product
        if supplier_type in ("Both","Manufacturer / Producer"):
            baseline.append(f'"{term}" Hersteller Fabrik Eigenmarke Deutschland')
        if supplier_type in ("Both","Wholesaler / Distributor"):
            baseline.append(f'"{term}" Großhandel Lieferant B2B Deutschland')
    code,_,country=sr56_market_spec(market)
    if country and country not in ("worldwide","global","all countries"):
        role_words=("manufacturer producer" if supplier_type=="Manufacturer / Producer"
                    else "wholesaler distributor" if supplier_type=="Wholesaler / Distributor"
                    else "manufacturer wholesaler")
        # These queries actively seek locally-established companies; a search snippet
        # still is NOT address proof. No hard site:.mt restriction (.com is valid).
        baseline = [f'"{product}" "{market}" "address" {role_words}',
                    f'"{product}" "{market}" "company" "contact" {role_words}',
                    f'"{product}" "{market}" "registered office" supplier',
                    *baseline]
        if code=="MT":
            baseline.insert(1,f'"{product}" malta local importer distributor wholesaler B2B')
    return list(dict.fromkeys(baseline))


def sr55_external_references(company, domain, market, search_function=None):
    """Independent *references* are leads to verify, not validated registry entries."""
    clean=sr55_clean_company_name(company)
    if not clean: return [],[]
    query=f'"{clean}" {market} company register manufacturing supplier'
    if search_function is None:
        try:
            from ddgs import DDGS
            with DDGS(timeout=10) as client:
                hits=list(client.text(query,max_results=5))
        except Exception:
            return [],[]
    else:
        try:
            hits=search_function(query,5) or []
        except Exception:
            return [],[]
    refs=[];ev=[]
    for hit in hits:
        url=str(hit.get("href") or hit.get("url") or "").strip()
        if not sr_public_website(url) or sr_domain(url)==domain or sr_domain(url) in ("google.com","bing.com"):
            continue
        refs.append(url)
        ev.append({"Website_Domain":domain,"Evidence_Type":"Independent search reference — not verified",
                   "Source_URL":url,"Page_Title":str(hit.get("title", ""))[:200],
                   "Evidence_Excerpt":str(hit.get("body") or hit.get("snippet") or "")[:450],
                   "Evidence_Claim":"Company cross-check lead","Evidence_Confidence":"External search snippet only"})
        if len(refs)>=3: break
    return refs,ev


def sr55_research(product,market,supplier_type,max_companies=12,search_function=None,fetch_function=None,max_extra_pages=6):
    search_queries=sr55_queries(product,market,supplier_type)
    if search_function is None:
        try:
            from ddgs import DDGS
        except ImportError as exc:
            raise RuntimeError("Search package missing: python -m pip install ddgs") from exc
        def search_function(q,limit):
            with DDGS(timeout=12) as client:
                return list(client.text(q,max_results=limit))
    hits=[]; sources=[]; warnings=[];seen=set();excluded=[]
    for q in search_queries:
        try:
            results=search_function(q,8) or []
        except Exception as exc:
            warnings.append(f"Search query failed: {q}: {type(exc).__name__} {str(exc)[:120]}")
            continue
        for r in results:
            url=str(r.get("href") or r.get("url") or "").strip()
            if not sr_public_website(url): continue
            dom=sr_domain(url)
            title=str(r.get("title") or "").strip()[:260]
            snippet=str(r.get("body") or r.get("snippet") or "").strip()[:650]
            if sr_is_directory(url) or sr_is_recruitment_result(url,title,snippet):
                if len(excluded)<90:
                    reason=("Recruitment/employment result — not a product supplier" if
                            sr_is_recruitment_result(url,title,snippet) else
                            "Known directory/marketplace — not a direct supplier")
                    excluded.append({"Candidate_Title":title,"Website":url,"Reason":reason,"Source_URL":url})
                continue
            sources.append({"Website_Domain":dom,"Evidence_Type":"Search result — not verified",
                            "Source_URL":url,"Page_Title":title,"Evidence_Excerpt":snippet,
                            "Evidence_Claim":"Discovery","Evidence_Confidence":"Search snippet only"})
            if dom not in seen:
                seen.add(dom)
                hits.append({"url":url,"domain":dom,"title":title,"snippet":snippet})
    # Collect a few extra candidates so unusable page titles don't consume the entire shortlist.
    # Search ranking: look at candidates with local-business hints first, but
    # do not treat domains/snippets as *proof* of a local registered company.
    code,aliases,market_key=sr56_market_spec(market)
    if code:
        hits.sort(key=lambda h: (
            int(sr_domain(h["url"]).endswith("."+code.lower())),
            int(any(_sr_re.search(r"\b"+_sr_re.escape(a)+r"\b",
                                  str(h.get("title", ""))+" "+str(h.get("snippet","")),_sr_re.I)
                    for a in aliases))),reverse=True)
    leads=[]; to_check=hits[:min(max(1,int(max_companies))+9,27)]
    with _sr_ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(sr55_check_company,h,product,market,supplier_type,fetch_function,max_extra_pages):h for h in to_check}
        for f in _sr_as_completed(jobs):
            hit=jobs[f]
            try:
                lead,ev=f.result()
                sources.extend(ev)
                if lead["Qualification_Status"].startswith("Excluded"):
                    excluded.append({"Candidate_Title":hit["title"],"Website":lead["Website"],
                                     "Reason":lead["Qualification_Status"],"Source_URL":hit["url"]})
                else:
                    leads.append(lead)
            except Exception as exc:
                warnings.append(f"Website {hit['domain']}: {type(exc).__name__} {str(exc)[:120]}")
    leads.sort(key=lambda r:(r["Qualification_Status"].startswith("Shortlist"),int(r["Qualification_Score"])),reverse=True)
    leads=leads[:max(1,int(max_companies))]
    # Deep option: collect outside-company cross-check leads for the top few candidates.
    if max_extra_pages>=4:
        for lead in leads[:min(5,len(leads))]:
            refs,ev=sr55_external_references(lead["Company_Candidate"],lead["Website_Domain"],market,search_function)
            if refs:
                lead["Independent_References"]=" | ".join(refs)
                sources.extend(ev)
                # Additional external references DO NOT change qualified / verified status.
                score,status,action=sr55_quality(lead,[1])
                lead["Qualification_Score"]=str(score)
                lead["Qualification_Status"]=status
                lead["Suggested_Buyer_Action"]=action
    return leads,sources,warnings,search_queries,excluded


def sr55_save_research(path,product,market,supplier_type,leads,sources,warnings,queries,excluded,depth="Deep",now=None):
    """Backward compatible log migration, append evidence/exclusions, preserve manual review."""
    now=now or _sr_datetime.now(_sr_timezone.utc).isoformat(timespec="seconds")
    run_id="SR-"+_sr_uuid.uuid4().hex[:12].upper()
    # Keep a one-time copy of the original V5.9.54 workbook before schema expansion.
    if path.exists():
        backup=path.with_name(path.stem+"_backup_before_V5956.xlsx")
        if not backup.exists():
            _sr55_shutil.copy2(path,backup)
    frames=sr_read_log(path)
    old=frames["Supplier Leads"].copy()
    # Old versions used 'market mentioned' as a possible signal. Never let an
    # un-researched legacy status look like a locally-established shortlist.
    legacy_mask=(old["Qualification_Status"].astype(str).str.startswith("Shortlist") &
                 old["Residence_Evidence_URL"].astype(str).str.strip().eq("") &
                 ~old["Target_Market"].astype(str).str.strip().str.casefold().isin(
                     ["", "worldwide", "global", "all countries"]))
    old.loc[legacy_mask,"Qualification_Status"]="Legacy — local address not checked; rerun research"
    # One company may be researched for multiple products/markets; preserve each commercial context.
    def context_key(row):
        domain=str(row.get("Website_Domain", "")).strip().lower()
        product_key=str(row.get("Product_Search", "")).strip().casefold()
        market_key=str(row.get("Target_Market", "")).strip().casefold() or "worldwide"
        return f"{domain}|{product_key}|{market_key}"
    index={context_key(row):idx for idx,row in old.iterrows() if str(row.get("Website_Domain","")).strip()}
    new_count=0
    for row in leads:
        clean={col:sr_clean_excel_cell(row.get(col,"")) for col in _SR_COLUMNS}
        domain=clean["Website_Domain"].lower()
        key=context_key(clean)
        clean["Research_Context_Key"]=key
        if key in index:
            idx=index[key]
            for col in _SR_COLUMNS:
                if col in _SR_MANUAL+["Lead_ID","First_Seen_UTC"]: continue
                # Keep prior substantive data if a later crawl is incomplete.
                if col in ("Contact_Email","Contact_Phone","Address_As_Published","MOQ","Certifications_Claimed") and clean[col] in ("", "Not published", "Not verified") and str(old.at[idx,col]) not in ("", "Not published", "Not verified"):
                    continue
                old.at[idx,col]=clean[col]
            old.at[idx,"Last_Seen_UTC"]=now
        else:
            clean["Lead_ID"]="SUP-"+_sr_uuid.uuid4().hex[:12].upper()
            clean["First_Seen_UTC"]=now
            clean["Last_Seen_UTC"]=now
            old=pd.concat([old,pd.DataFrame([clean])],ignore_index=True)
            index[key]=len(old)-1
            new_count+=1
    frames["Supplier Leads"]=old
    ev_rows=[{"Run_ID":run_id,"Collected_UTC":now,**{c:sr_clean_excel_cell(s.get(c,"")) for c in _SR_SOURCES if c not in ("Run_ID","Collected_UTC")}} for s in sources]
    if ev_rows:
        frames["Source Evidence"]=pd.concat([frames["Source Evidence"],pd.DataFrame(ev_rows)],ignore_index=True)
    excluded_rows=[{"Run_ID":run_id,"Collected_UTC":now,"Product_Search":product,"Target_Market":market,
                    **{c:sr_clean_excel_cell(e.get(c,"")) for c in _SR55_EXCLUDED_COLUMNS if c not in ("Run_ID","Collected_UTC","Product_Search","Target_Market")}} for e in excluded]
    if excluded_rows:
        frames["Excluded Results"]=pd.concat([frames["Excluded Results"],pd.DataFrame(excluded_rows)],ignore_index=True)
    shortlisted=sum(str(x.get("Qualification_Status","")).startswith("Shortlist") for x in leads)
    runrow={"Run_ID":run_id,"Started_UTC":now,"Product_Search":product,"Target_Market":market or "Worldwide",
            "Requested_Supplier_Type":supplier_type,"Queries_Used":" | ".join(queries),
            "Leads_Found":str(len(leads)),"Sources_Captured":str(len(sources)),
            "Search_Warnings":" | ".join(warnings)[:1600],"Shortlisted":str(shortlisted),
            "Further_Check":str(len(leads)-shortlisted),"Excluded":str(len(excluded)),"Depth":depth}
    frames["Research Runs"]=pd.concat([frames["Research Runs"],pd.DataFrame([runrow])],ignore_index=True)
    sr_write_log(path,frames)
    return run_id,new_count,len(old)


def render_supplier_deep_research():
    """Dedicated supplier discovery workspace, isolated from category master data.

    Supplier website research, evidence capture and buyer review data are saved
    to an on-disk workbook; no supplier/JBP calculations or local LLM required.
    """
    st.markdown("# Supplier Deep Research")
    st.caption("Country-resident supplier discovery · manufacturers, producers, wholesalers and distributors · evidence-linked Excel log")
    st.info("Independent workspace; no Planogram Excel upload required. Each supplier-product-market combination is saved separately. Shortlists are **provisional leads**, not legally verified or approved suppliers.")
    st.markdown("### Supplier Qualification & Deep Research")
    st.caption(
        "Multi-step discovery → company identity → product & supplier-role evidence → proof of local establishment "
        "→ published contacts, OEM and certifications → external cross-check leads → buyer shortlist. "
        "Each research finding is source-linked and unverified claims stay clearly labelled. No Ollama needed."
    )
    with st.form("supplier_research_form_v5954"):
        _sr_col1, _sr_col2, _sr_col3 = st.columns([2.2, 1.2, 1.4])
        with _sr_col1:
            _sr_product = st.text_input("Product / Supplier Search",value="toilet paper",key="sr_product_v5954",
                                        help="e.g. toilet paper, laundry detergent, household cleaning")
        with _sr_col2:
            _sr_market = st.text_input("Country where supplier is established",value="",placeholder="e.g. Malta / Germany / Turkey",key="sr_market_v5954",
                                        help="Returns companies with a local office/registered business address. Supplying or exporting to the country is NOT enough.")
        with _sr_col3:
            _sr_role = st.selectbox("Supplier Type",["Both","Manufacturer / Producer","Wholesaler / Distributor"],key="sr_role_v5954")
        _sr_url = st.text_input("Known supplier website (optional)",value="",placeholder="https://www.example.com",
                                help="If provided, inspect this site directly instead of doing a web search.",key="sr_url_v5954")
        _sr_col4,_sr_col5=st.columns([1,2])
        with _sr_col4:
            _sr_limit=st.slider("Maximum supplier leads to retain",min_value=3,max_value=20,value=10,step=1,key="sr_limit_v5954",
                                help="The engine may inspect a few extra websites to replace rejected directories or irrelevant results.")
        with _sr_col5:
            _sr_depth=st.selectbox("Research depth",["Standard — homepage + contact","Deep — up to 7 pages + company cross-check references"],index=1,
                                    key="sr_depth_v5954")
        _sr_submit=st.form_submit_button("🔎 Research suppliers and log to Excel",type="primary")

    _sr_path=sr_log_path()
    st.caption(f"Permanent Excel research log: `{_sr_path}`. A one-time backup is made before the first V5.9.56 update to an existing workbook.")
    st.info(
        "Country filter means **companies established in that country**, not foreign companies shipping there. "
        "A published local office/address is necessary for shortlisting; legal registration is still unverified. "
        "Supplier shortlists are **provisional**, not legally verified or approved suppliers. "
        "Unpublished prices, MOQ, certification validity and payment terms are **not invented**. "
        "Request an RFQ and verify company credentials before commercial decisions."
    )
    if _sr_submit:
        if len(_sr_product.strip())<3:
            st.warning("Enter a product or category with at least 3 characters.")
        elif _sr_url.strip() and not sr_public_website(_sr_url.strip()):
            st.error("Known supplier website must be a public HTTPS URL (for example https://www.supplier.com).")
        else:
            try:
                with st.spinner("Deep supplier research: searching, reviewing company/product/legal pages and writing source-linked Excel records. This can take a few minutes..."):
                    if _sr_url.strip():
                        _sr_direct=_sr_url.strip()
                        _sr_hit={"url":_sr_direct,"domain":sr_domain(_sr_direct),"title":sr_domain(_sr_direct),"snippet":"Supplied website for direct research"}
                        _sr_lead,_sr_ev=sr55_check_company(_sr_hit,_sr_product,_sr_market,_sr_role,
                                                            max_extra_pages=6 if _sr_depth.startswith("Deep") else 2)
                        _sr_leads=[_sr_lead] if not _sr_lead["Qualification_Status"].startswith("Excluded") else []
                        _sr_exclusions=[] if _sr_leads else [{"Candidate_Title":_sr_hit["title"],"Website":_sr_direct,
                                                               "Reason":_sr_lead["Qualification_Status"],"Source_URL":_sr_direct}]
                        _sr_sources=_sr_ev
                        _sr_warnings=[]
                        _sr_qs=["Manual website: "+_sr_direct]
                    else:
                        _sr_leads,_sr_sources,_sr_warnings,_sr_qs,_sr_exclusions=sr55_research(
                            _sr_product,_sr_market,_sr_role,max_companies=_sr_limit,
                            max_extra_pages=6 if _sr_depth.startswith("Deep") else 2)
                    _sr_run,_sr_new,_sr_total=sr55_save_research(
                        _sr_path,_sr_product,_sr_market,_sr_role,_sr_leads,_sr_sources,_sr_warnings,_sr_qs,
                        _sr_exclusions,depth="Deep" if _sr_depth.startswith("Deep") else "Standard")
                st.session_state["sr_last_run_v5954"]=_sr_run
                _sr_qualified=sum(str(r.get("Qualification_Status","")).startswith("Shortlist") for r in _sr_leads)
                st.success(f"Excel updated: {_sr_qualified} provisional shortlist; "
                           f"{len(_sr_leads)-_sr_qualified} need further checking; "
                           f"{len(_sr_exclusions)} excluded; {_sr_new} new leads. Run {_sr_run}.")
                if _sr_warnings:
                    with st.expander(f"Research warnings ({len(_sr_warnings)})"):
                        for _sr_warning in _sr_warnings:
                            st.warning(_sr_warning)
                if not _sr_leads:
                    st.warning("No qualifying supplier leads found. Check Excluded Results / Source Evidence and try a more specific query.")
            except PermissionError:
                st.error("Could not update Supplier_Research_Log.xlsx. Close the workbook in Excel and retry.")
            except Exception as _sr_exc:
                st.error(f"Research or Excel logging failed: {type(_sr_exc).__name__}: {_sr_exc}")

    try:
        _sr_saved=sr_read_log(_sr_path)
    except Exception as _sr_exc:
        st.error(f"Cannot read supplier research log. Please back up the file before repairing it: {_sr_exc}")
        _sr_saved=None
    if _sr_saved is not None:
        _sr_lead_df=_sr_saved["Supplier Leads"].copy()
        _sr_legacy=( _sr_lead_df["Qualification_Status"].astype(str).str.startswith("Shortlist") &
                     _sr_lead_df["Residence_Evidence_URL"].astype(str).str.strip().eq("") &
                     ~_sr_lead_df["Target_Market"].astype(str).str.strip().str.casefold().isin(
                         ["", "worldwide", "global", "all countries"]))
        if _sr_legacy.any():
            _sr_lead_df.loc[_sr_legacy,"Qualification_Status"]="Legacy — local address not checked; rerun research"
            st.warning(f"{int(_sr_legacy.sum())} historical lead(s) need a new country-of-establishment check. They are not treated as local supplier shortlists.")
        _sr_a,_sr_b,_sr_c,_sr_d=st.columns(4)
        _sr_a.metric("Supplier Leads",f"{len(_sr_lead_df)}")
        _sr_b.metric("Provisional Shortlist",str(_sr_lead_df["Qualification_Status"].astype(str).str.startswith("Shortlist").sum()))
        _sr_c.metric("Excluded Search Hits",f"{len(_sr_saved['Excluded Results'])}")
        _sr_d.metric("Source Evidence Records",f"{len(_sr_saved['Source Evidence'])}")
        st.caption(f"Research runs: {len(_sr_saved['Research Runs'])} · Old leads remain unreviewed until researched again. "
                   "A high score is a prioritisation aid, NOT a verified manufacturer or approved supplier.")
        if _sr_path.exists():
            st.download_button("⬇ Download Complete Supplier Research Log (.xlsx)",
                               data=_sr_path.read_bytes(),file_name="Supplier_Research_Log.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               key="sr_download_log_v5954")
        if not _sr_lead_df.empty:
            st.markdown("#### Supplier Shortlist / Research Log")
            _sr_search_filter=st.text_input("Filter logged suppliers",value="",placeholder="Name, product, country, website...",
                                            key="sr_filter_v5954")
            _sr_show=_sr_lead_df.copy()
            if _sr_search_filter.strip():
                _sr_pattern=_sr_search_filter.strip().casefold()
                _sr_mask=_sr_show.apply(lambda col:col.astype(str).str.casefold().str.contains(_sr_pattern,regex=False)).any(axis=1)
                _sr_show=_sr_show.loc[_sr_mask].copy()
            _sr_visible_cols=["Company_Candidate","Qualification_Status","Qualification_Score",
                              "Company_Name_Basis","Product_Relevance","Supplier_Type_Signal","Market_Fit",
                              "Residence_Country","Residence_Type","Residence_Evidence_URL",
                              "Website","Contact_Email","Private_Label_OEM","MOQ","Unverified_Items",
                              "Suggested_Buyer_Action","Outreach_Status","Lead_ID"]
            _sr_tabs=st.tabs(["Provisional Shortlist", "Further Verification", "All Leads", "Excluded Results", "Source Evidence"])
            _sr_verified_mask=_sr_show["Qualification_Status"].astype(str).str.startswith("Shortlist")
            with _sr_tabs[0]:
                st.caption("Candidates with stronger first-party evidence; still require business registration, factory capacity, certificates and RFQ verification.")
                st.dataframe(_sr_show.loc[_sr_verified_mask,_sr_visible_cols],width="stretch",hide_index=True,
                             column_config={"Website":st.column_config.LinkColumn("Website")})
            with _sr_tabs[1]:
                st.caption("These candidates lack sufficient product, role, identity or target-market evidence; not confirmed suppliers.")
                st.dataframe(_sr_show.loc[~_sr_verified_mask,_sr_visible_cols],width="stretch",hide_index=True,
                             column_config={"Website":st.column_config.LinkColumn("Website")})
            with _sr_tabs[2]:
                st.dataframe(_sr_show[_sr_visible_cols],width="stretch",hide_index=True,
                             column_config={"Website":st.column_config.LinkColumn("Website")})
            with _sr_tabs[3]:
                st.caption("Directories, inaccessible sites, and websites with no relevant product evidence are excluded from supplier leads.")
                st.dataframe(_sr_saved["Excluded Results"],width="stretch",hide_index=True,
                             column_config={"Website":st.column_config.LinkColumn("Website")})
            with _sr_tabs[4]:
                st.caption("Each finding carries the source link and text excerpt. External search snippets are pointers for manual checking, NOT independent supplier verification.")
                _sr_src_df=_sr_saved["Source Evidence"]
                st.dataframe(_sr_src_df,width="stretch",hide_index=True,
                             column_config={"Source_URL":st.column_config.LinkColumn("Source URL")})
            with st.expander("Research run history and audit trail"):
                st.dataframe(_sr_saved["Research Runs"],width="stretch",hide_index=True)
            with st.expander("Edit outreach status, priority and buyer notes"):
                _sr_review_cols=["Lead_ID","Company_Candidate","Outreach_Status","Priority","Buyer_Notes"]
                _sr_review=st.data_editor(_sr_lead_df[_sr_review_cols],width="stretch",hide_index=True,
                                           disabled=["Lead_ID","Company_Candidate"],num_rows="fixed",
                                           key="sr_review_editor_v5954",
                                           column_config={
                                               "Outreach_Status":st.column_config.SelectboxColumn(
                                                   "Outreach Status",options=["Not contacted","Contact planned","Contacted","RFQ sent","Quote received","Qualified","Rejected"]),
                                               "Priority":st.column_config.SelectboxColumn(
                                                   "Priority",options=["Unreviewed","High","Medium","Low"]),
                                           })
                if st.button("💾 Save supplier review notes to Excel",key="sr_save_review_v5954"):
                    try:
                        sr_save_review_changes(_sr_path,_sr_review)
                        st.success("Buyer notes and statuses saved to the same Excel workbook.")
                    except PermissionError:
                        st.error("Excel workbook appears to be open/locked. Close it and try again.")
                    except Exception as _sr_exc:
                        st.error(f"Could not save review changes: {_sr_exc}")
        else:
            st.caption("No research logged yet. Run the search above or inspect a known supplier website.")


st.set_page_config(
    page_title="Planogram Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)




# Desktop / native-look cleanup.
# This only removes Streamlit browser chrome; it does not change application logic.
st.markdown(
    """
    <style>
    /* Hide Streamlit cloud/browser controls */
    #MainMenu {visibility: hidden !important;}
    footer {visibility: hidden !important;}
    [data-testid="stToolbar"] {display: none !important;}
    [data-testid="stDecoration"] {display: none !important;}
    [data-testid="stStatusWidget"] {display: none !important;}
    .stDeployButton {display: none !important;}
    button[kind="header"] {display: none !important;}

    /* Collapse the empty Streamlit header area */
    [data-testid="stHeader"] {
        height: 0 !important;
        min-height: 0 !important;
        background: transparent !important;
    }

    /* Make the content start like a normal desktop application */
    .block-container {
        padding-top: 1.35rem !important;
        padding-bottom: 2rem !important;
    }

    /* Cleaner desktop sidebar */
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(49, 51, 63, 0.12);
    }
    [data-testid="stSidebarContent"] {
        padding-top: 1rem !important;
    }

    /* Remove excessive top whitespace sometimes left by Streamlit */
    [data-testid="stAppViewContainer"] > .main {
        padding-top: 0 !important;
    }

    /* V5.9.22 Premium Category Dashboard */
    .po-section-shell {background:linear-gradient(180deg,#ffffff,#f8fafc);border:1px solid rgba(15,23,42,.08);border-radius:18px;padding:16px 18px 10px 18px;box-shadow:0 8px 24px rgba(15,23,42,.05);margin:12px 0 14px 0;}
    .po-card {background:linear-gradient(145deg,#ffffff 0%,#f8fbff 100%);border:1px solid rgba(15,23,42,.08);border-radius:16px;padding:18px;min-height:126px;box-shadow:0 8px 20px rgba(15,23,42,.055);}
    .po-card-label {font-size:.82rem;color:#64748b;font-weight:700;}
    .po-card-value {font-size:1.72rem;line-height:1.2;color:#0f172a;font-weight:800;margin-top:10px;}
    .po-chip {display:inline-block;margin-top:10px;padding:5px 9px;border-radius:999px;font-size:.78rem;font-weight:700;}
    .po-pos {background:#eaf8ef;color:#16803c;} .po-neg {background:#fff0f0;color:#c62828;} .po-neu {background:#eef2f7;color:#64748b;}
    .po-growth {border-radius:16px;padding:16px 18px;min-height:142px;border:1px solid rgba(15,23,42,.08);background:#fff;box-shadow:0 7px 18px rgba(15,23,42,.045);}
    .po-growth-title {font-weight:800;color:#0f172a;font-size:1.02rem;margin-bottom:10px;}
    .po-growth-grid {display:grid;grid-template-columns:repeat(3,1fr);gap:10px;}
    .po-growth-item {background:#f8fafc;border-radius:11px;padding:10px;}
    .po-growth-name {font-size:.72rem;color:#64748b;font-weight:700;} .po-growth-val {font-size:1.12rem;font-weight:800;margin-top:4px;}
    .po-section-title {font-size:1.18rem;font-weight:800;color:#0f172a;margin:0;} .po-section-sub {font-size:.80rem;color:#64748b;margin-top:4px;}
    div[data-testid="stDataFrame"] {border-radius:14px;overflow:hidden;border:1px solid rgba(15,23,42,.08);box-shadow:0 6px 18px rgba(15,23,42,.04);}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Planogram Optimizer V5.9.78")
st.caption("V5.9.78 · PLANOGRAM / JBP SOURCE ISOLATION · ASSORTMENT + JBP TARGET DRAFTS · EXCEL / SQL / VALIDATED SQLITE CACHE")
st.success("BUILD V5.9.78 AUTOMATIC DATA SYNC + SQLITE CACHE ACTIVE · PLANOGRAM AND JBP FILES STAY INDEPENDENT")
st.info("Download Excel (.xlsx) reports from the relevant page or the Promo Intelligence menu.")
st.caption("Current planogram + historical sales + forecasting + range review + shelf-master architecture, live drag-and-drop simulation, inventory and supplier analysis")


# =========================================================
# VISUAL PLANOGRAM COMPONENT (Streamlit bidirectional component)
# =========================================================
HAS_VISUAL_COMPONENT = (
    hasattr(st, "components")
    and hasattr(st.components, "v2")
    and hasattr(st.components.v2, "component")
)

if HAS_VISUAL_COMPONENT:
    VISUAL_PLANOGRAM_HTML = """
    <div id="visual-planogram-root" class="planogram-root"></div>
    """

    VISUAL_PLANOGRAM_CSS = """
    .planogram-root {
        width: 100%;
        height: 100%;
        font-family: var(--st-font);
        color: var(--st-text-color);
        box-sizing: border-box;
        overflow: auto;
        padding: 2px 2px 10px 2px;
    }
    .planogram-note {
        font-size: 12px;
        color: var(--st-text-color);
        opacity: .68;
        margin: 0 0 8px 2px;
    }
    .shelf-wrap {
        margin: 0 0 18px 0;
        min-width: 640px;
    }
    .shelf-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        padding: 0 4px 5px 4px;
        font-size: 13px;
        font-weight: 700;
    }
    .shelf-head .capacity.bad {
        color: #c62828;
        font-weight: 800;
    }
    .shelf-head .capacity.ok {
        opacity: .72;
    }
    .shelf-body {
        position: relative;
        display: flex;
        align-items: flex-end;
        gap: 2px;
        min-height: 112px;
        padding: 10px 8px 6px 8px;
        border: 1px solid #d7dce2;
        border-bottom: 6px solid #505863;
        border-radius: 7px 7px 2px 2px;
        background: linear-gradient(180deg, #ffffff 0%, #fafbfc 100%);
        overflow-x: auto;
        box-sizing: border-box;
    }
    .shelf-body.drag-over {
        outline: 3px solid var(--st-primary-color);
        outline-offset: -3px;
        background: color-mix(in srgb, var(--st-primary-color) 7%, white);
    }
    .product-card {
        position: relative;
        flex: 0 0 auto;
        height: 84px;
        min-width: 76px;
        border: 2px solid rgba(20, 28, 38, .75);
        border-radius: 5px 5px 1px 1px;
        box-sizing: border-box;
        cursor: grab;
        user-select: none;
        overflow: hidden;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .product-card:active { cursor: grabbing; }
    .product-card.dragging { opacity: .35; }
    .product-main {
        position: relative;
        display: flex;
        flex: 1;
        min-height: 0;
    }
    .facing-segment {
        flex: 1 1 0;
        min-width: 0;
        border-right: 1px solid rgba(20,28,38,.35);
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 4px 2px;
        text-align: center;
        box-sizing: border-box;
        overflow: hidden;
    }
    .facing-segment:last-child { border-right: none; }
    .product-label {
        font-size: 11px;
        line-height: 1.08;
        font-weight: 800;
        color: #17202a;
        overflow: hidden;
        display: -webkit-box;
        -webkit-line-clamp: 4;
        -webkit-box-orient: vertical;
        word-break: break-word;
    }
    .product-controls {
        display: flex;
        justify-content: space-between;
        align-items: center;
        height: 24px;
        padding: 0 4px;
        background: rgba(255,255,255,.78);
        border-top: 1px solid rgba(20,28,38,.22);
        gap: 3px;
        box-sizing: border-box;
    }
    .product-controls button {
        width: 24px;
        height: 20px;
        border: 1px solid rgba(20,28,38,.30);
        border-radius: 4px;
        background: rgba(255,255,255,.86);
        color: #17202a;
        font-size: 14px;
        font-weight: 800;
        line-height: 16px;
        cursor: pointer;
        padding: 0;
    }
    .product-controls button:disabled {
        opacity: .35;
        cursor: not-allowed;
    }
    .facing-count {
        font-size: 10px;
        font-weight: 800;
        white-space: nowrap;
        color: #17202a;
    }
    .empty-hint {
        width: 100%;
        height: 72px;
        border: 2px dashed #c7ccd3;
        border-radius: 6px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #8a929d;
        font-size: 12px;
        box-sizing: border-box;
    }
    .drop-marker {
        width: 4px;
        height: 82px;
        background: var(--st-primary-color);
        border-radius: 3px;
        flex: 0 0 4px;
    }
    """

    VISUAL_PLANOGRAM_JS = r"""
    export default function({ parentElement, data, setStateValue }) {
        const root = parentElement.querySelector("#visual-planogram-root");
        if (!root) return;

        const deepCopy = (x) => JSON.parse(JSON.stringify(x ?? []));
        let items = deepCopy(data?.items);
        const shelfCount = Number(data?.shelf_count ?? 1);
        const defaultShelfWidth = Number(data?.shelf_width ?? 120);
        const shelfWidths = data?.shelf_widths ?? {};
        const widthForShelf = (shelfNo) => {
            const v = Number(shelfWidths[String(shelfNo)] ?? shelfWidths[shelfNo] ?? defaultShelfWidth);
            return Number.isFinite(v) && v > 0 ? v : defaultShelfWidth;
        };

        let draggedBlockId = null;
        let marker = null;
        let splitCounter = 0;

        const normalize = () => {
            for (let s = 1; s <= shelfCount; s++) {
                items
                    .filter(x => Number(x.shelf) === s)
                    .sort((a,b) => Number(a.order) - Number(b.order))
                    .forEach((x, idx) => x.order = idx + 1);
            }
        };

        const commit = () => {
            normalize();
            const payload = items.map(x => ({
                block_id: String(x.block_id),
                sku: String(x.sku),
                shelf: Number(x.shelf),
                order: Number(x.order),
                facings: Number(x.facings)
            }));
            setStateValue("layout", payload);
        };

        const usedCm = (shelfNo) => items
            .filter(x => Number(x.shelf) === shelfNo)
            .reduce((sum, x) => sum + Number(x.width_cm) * Number(x.facings), 0);

        const totalSkuFacings = (sku) => items
            .filter(x => String(x.sku) === String(sku))
            .reduce((sum, x) => sum + Number(x.facings), 0);

        const cardWidthPx = (item) => {
            const cm = Number(item.width_cm) * Number(item.facings);
            const shelfWidth = widthForShelf(Number(item.shelf));
            const scaled = 70 + (cm / Math.max(1, shelfWidth)) * 720;
            return Math.max(82, Math.min(330, scaled));
        };

        const removeMarker = () => {
            if (marker?.parentNode) marker.parentNode.removeChild(marker);
            marker = null;
        };

        const render = () => {
            root.replaceChildren();

            const note = document.createElement("div");
            note.className = "planogram-note";
            note.textContent = "Drag product blocks between shelves. Use − / + for facings. Use ↗ to split one facing into a separate movable block.";
            root.appendChild(note);

            for (let shelfNo = 1; shelfNo <= shelfCount; shelfNo++) {
                const wrap = document.createElement("div");
                wrap.className = "shelf-wrap";

                const head = document.createElement("div");
                head.className = "shelf-head";

                const title = document.createElement("span");
                title.textContent = `Shelf ${shelfNo}`;

                const used = usedCm(shelfNo);
                const shelfWidth = widthForShelf(shelfNo);
                const cap = document.createElement("span");
                cap.className = `capacity ${used > shelfWidth ? "bad" : "ok"}`;
                cap.textContent = `${used.toFixed(0)} / ${shelfWidth.toFixed(0)} cm · ${(used / Math.max(1,shelfWidth) * 100).toFixed(0)}%`;

                head.append(title, cap);

                const body = document.createElement("div");
                body.className = "shelf-body";
                body.dataset.shelf = String(shelfNo);

                const shelfItems = items
                    .filter(x => Number(x.shelf) === shelfNo)
                    .sort((a,b) => Number(a.order) - Number(b.order));

                if (shelfItems.length === 0) {
                    const empty = document.createElement("div");
                    empty.className = "empty-hint";
                    empty.textContent = "Drop products here";
                    body.appendChild(empty);
                }

                shelfItems.forEach(item => {
                    const card = document.createElement("div");
                    card.className = "product-card";
                    card.draggable = true;
                    card.dataset.blockId = String(item.block_id);
                    card.style.width = `${cardWidthPx(item)}px`;
                    card.style.background = String(item.color || "#d9e2ec");
                    card.title = `${item.sku} · ${item.product} · ${item.brand} · Block ${item.block_id}`;

                    const main = document.createElement("div");
                    main.className = "product-main";

                    const facingCount = Math.max(1, Number(item.facings));
                    for (let f = 0; f < facingCount; f++) {
                        const seg = document.createElement("div");
                        seg.className = "facing-segment";

                        const label = document.createElement("div");
                        label.className = "product-label";
                        label.textContent = `${item.sku}\n${item.product}\n${item.brand}`;
                        seg.appendChild(label);
                        main.appendChild(seg);
                    }

                    const controls = document.createElement("div");
                    controls.className = "product-controls";

                    const minus = document.createElement("button");
                    minus.type = "button";
                    minus.textContent = "−";
                    minus.title = "Decrease this block by one facing";
                    minus.disabled = Number(item.facings) <= 1 || totalSkuFacings(item.sku) <= Number(item.min_facings);
                    minus.addEventListener("pointerdown", e => e.stopPropagation());
                    minus.addEventListener("click", e => {
                        e.stopPropagation();
                        if (Number(item.facings) > 1 && totalSkuFacings(item.sku) > Number(item.min_facings)) {
                            item.facings = Number(item.facings) - 1;
                            commit();
                        }
                    });

                    const count = document.createElement("span");
                    count.className = "facing-count";
                    count.textContent = `${item.facings}F`;

                    const split = document.createElement("button");
                    split.type = "button";
                    split.textContent = "↗";
                    split.title = "Split one facing into a separate block";
                    split.disabled = Number(item.facings) <= 1;
                    split.addEventListener("pointerdown", e => e.stopPropagation());
                    split.addEventListener("click", e => {
                        e.stopPropagation();
                        if (Number(item.facings) <= 1) return;
                        item.facings = Number(item.facings) - 1;
                        splitCounter += 1;
                        const clone = deepCopy(item);
                        clone.block_id = `M|${item.sku}|${Date.now()}|${splitCounter}`;
                        clone.facings = 1;
                        clone.order = Number(item.order) + 0.5;
                        items.push(clone);
                        commit();
                    });

                    const plus = document.createElement("button");
                    plus.type = "button";
                    plus.textContent = "+";
                    plus.title = "Increase SKU total facings";
                    plus.disabled = totalSkuFacings(item.sku) >= Number(item.max_facings);
                    plus.addEventListener("pointerdown", e => e.stopPropagation());
                    plus.addEventListener("click", e => {
                        e.stopPropagation();
                        if (totalSkuFacings(item.sku) < Number(item.max_facings)) {
                            item.facings = Number(item.facings) + 1;
                            commit();
                        }
                    });

                    controls.append(minus, count, split, plus);
                    card.append(main, controls);

                    card.addEventListener("dragstart", e => {
                        draggedBlockId = String(item.block_id);
                        card.classList.add("dragging");
                        e.dataTransfer.effectAllowed = "move";
                        e.dataTransfer.setData("text/plain", draggedBlockId);
                    });

                    card.addEventListener("dragend", () => {
                        card.classList.remove("dragging");
                        document.querySelectorAll(".shelf-body.drag-over").forEach(x => x.classList.remove("drag-over"));
                        removeMarker();
                        draggedBlockId = null;
                    });

                    body.appendChild(card);
                });

                body.addEventListener("dragover", e => {
                    e.preventDefault();
                    body.classList.add("drag-over");
                    if (!draggedBlockId) return;

                    const cards = [...body.querySelectorAll(".product-card:not(.dragging)")];
                    const after = cards.find(card => {
                        const r = card.getBoundingClientRect();
                        return e.clientX < r.left + r.width / 2;
                    });

                    removeMarker();
                    marker = document.createElement("div");
                    marker.className = "drop-marker";
                    if (after) body.insertBefore(marker, after);
                    else body.appendChild(marker);
                });

                body.addEventListener("dragleave", e => {
                    if (!body.contains(e.relatedTarget)) {
                        body.classList.remove("drag-over");
                        removeMarker();
                    }
                });

                body.addEventListener("drop", e => {
                    e.preventDefault();
                    body.classList.remove("drag-over");

                    const blockId = draggedBlockId || e.dataTransfer.getData("text/plain");
                    const moving = items.find(x => String(x.block_id) === String(blockId));
                    if (!moving) return;

                    const visibleCards = [...body.querySelectorAll(".product-card:not(.dragging)")];
                    let targetIndex = visibleCards.length;

                    if (marker) {
                        const siblings = [...body.children];
                        const markerIndex = siblings.indexOf(marker);
                        targetIndex = siblings
                            .slice(0, markerIndex)
                            .filter(x => x.classList?.contains("product-card"))
                            .length;
                    }

                    const targetShelfItems = items
                        .filter(x => Number(x.shelf) === shelfNo && String(x.block_id) !== String(blockId))
                        .sort((a,b) => Number(a.order) - Number(b.order));

                    moving.shelf = shelfNo;
                    targetShelfItems.splice(targetIndex, 0, moving);
                    targetShelfItems.forEach((x, idx) => x.order = idx + 1);

                    removeMarker();
                    commit();
                });

                wrap.append(head, body);
                root.appendChild(wrap);
            }
        };

        render();
    }
    """

    visual_planogram_component = st.components.v2.component(
        "colored_visual_planogram_v57_multishelf",
        html=VISUAL_PLANOGRAM_HTML,
        css=VISUAL_PLANOGRAM_CSS,
        js=VISUAL_PLANOGRAM_JS,
    )

# =========================================================
# V5.9.78 — DATA PREPARATION STUDIO
# The separate studio works before the legacy Excel data gate so SQL/Excel can
# be mapped, cleaned and validated even with no existing planogram upload.
# =========================================================
from data_prep_studio_v5977 import render_data_studio, get_prepared_uploads
from data_sync_v5978 import (refresh_all as _sync_sources_on_start,
    hydrate_published as _sync_hydrate, get_jbp_upload as _sync_jbp_upload,
    source_details as _sync_source_details, snapshot_details as _sync_snapshot_details)

# One automatic check per NEW Streamlit session; no repeated SQL calls on every widget rerun.
# Failed refreshes NEVER overwrite the last validated SQLite snapshot.
if not st.session_state.get('_v5978_checked_on_open'):
    st.session_state['_v5978_sync_results'] = _sync_sources_on_start()
    st.session_state['_v5978_checked_on_open'] = True
_sync_hydrate(st)


st.sidebar.markdown("### Workspace")
workspace = st.sidebar.radio(
    "Workspace",
    ["Planogram", "Commercial Intelligence", "Promo Intelligence",
     "Range Review", "Product Lifecycle / NPD", "Supplier / JBP",
     "Supplier Research", "Data Preparation Studio"],
    index=0,
    key="workspace_v596",
    label_visibility="collapsed",
)
if workspace == "Data Preparation Studio":
    render_data_studio()
    st.stop()

# =========================================================
# SIDEBAR / DATA LOAD
# V5.8.1 separates CURRENT snapshot data from HISTORICAL sales
# and SHELF MASTER dimensions. Historical rows never become
# duplicate products on the physical planogram.
# =========================================================
# V5.8.1 — pinned Excel download area at the TOP of the sidebar.
excel_download_placeholder = st.sidebar.empty()

st.sidebar.header("Data")
st.sidebar.caption("⚡ Performance cache active: unchanged Excel files and historical metrics are reused across reruns.")

current_files = st.sidebar.file_uploader(
    "1) Current store data",
    type=["xlsx", "xls", "csv"],
    accept_multiple_files=True,
    key="current_store_files",
    help="Current snapshot only: one row per Store / Category / SKU. This data builds the physical planogram."
)

supplier_master_upload = st.sidebar.file_uploader(
    "2) Supplier / JBP Master Excel (independent JBP source)",
    type=["xlsx"],
    accept_multiple_files=False,
    key="sjb_annual_excel_5959",
    help="Independent supplier and JBP annual workbook. Does not overwrite Current Store Data; used as a planogram fallback only if no Current Store Data is uploaded.",
)

historical_files = st.sidebar.file_uploader(
    "3) Historical sales (optional)",
    type=["xlsx", "xls", "csv"],
    accept_multiple_files=True,
    key="historical_sales_files",
    help="Weekly history such as 2025 and 2026. Repeated SKU rows are expected here and are used for analysis only."
)

# Validated, locally cached JBP Master is only a fallback to an explicit JBP upload.
# It is never substituted for Current Store Data.
if supplier_master_upload is None:
    supplier_master_upload = _sync_jbp_upload()
    if supplier_master_upload is not None:
        st.sidebar.success('Supplier/JBP Master: locally saved validated workbook')

shelf_master_file = st.sidebar.file_uploader(
    "4) Shelf Master (optional)",
    type=["xlsx", "xls", "csv"],
    accept_multiple_files=False,
    key="shelf_master_file",
    help="Columns: Store, Category, Shelf, Width_cm, Depth_cm, Height_cm. If omitted, fallback shelf dimensions below are used."
)

# V5.9.78 — Switch input transport, not business calculations.
# Prepared datasets remain in Streamlit session state, while JBP annual Master
# retains its independent multi-sheet workbook path and legacy readers.
_saved_validated = _sync_snapshot_details()
_dps_input_mode = st.sidebar.radio(
    "Current / History data source",
    ["Original Excel uploads", "Prepared Data (Data Preparation Studio)"],
    index=1 if any(key in _saved_validated for key in ('current','history')) else 0,
    key="dps_active_source", horizontal=False,
)
for _ds,_src in _sync_source_details().items():
    if _src.get('last_error'):
        st.sidebar.warning(f'{_ds}: refresh failed; last validated data retained. Check Studio details.')
    elif _src.get('last_success'):
        st.sidebar.caption(f'{_ds}: last validated sync {_src["last_success"]} (UTC)')
if _dps_input_mode.startswith("Prepared Data"):
    _dps_available = get_prepared_uploads(st)
    if _dps_available.get("current") is not None:
        current_files = [_dps_available["current"]]
        st.sidebar.success("Current Store Data: validated Data Preparation Studio snapshot")
    else:
        st.sidebar.warning("No prepared Current Store Data. The original Excel upload remains active, if supplied.")
    if _dps_available.get("history") is not None:
        historical_files = [_dps_available["history"]]
        st.sidebar.success("Historical Sales: validated Data Preparation Studio history")
    else:
        st.sidebar.caption("No prepared Historical Sales: original history uploads remain active, if supplied.")

# V5.9.73 DATA SOURCE ISOLATION — JBP upload must never override an explicitly
# uploaded live planogram snapshot. The independent annual JBP reader below
# still receives supplier_master_upload directly and keeps all targets/funding.
# If no Current Store Data is provided, maintain legacy explicit Master fallback.
def _resolve_planogram_snapshot_files(snapshot_uploads, jbp_master_upload):
    """Return (uploads, origin); current snapshot always wins over JBP Master.

    Pure decision function so simultaneous uploads and fallback can be regression-tested.
    It does not read, mutate, or write either workbook.
    """
    if snapshot_uploads:
        return list(snapshot_uploads), "current"
    if jbp_master_upload is not None:
        return [jbp_master_upload], "master_fallback"
    return [], "none"

current_files, _planogram_source_origin = _resolve_planogram_snapshot_files(
    current_files, supplier_master_upload)
if _planogram_source_origin == "current":
    st.sidebar.success("Planogram / Assortment source: Current Store Data (independent of JBP Master)")
    if supplier_master_upload is not None:
        st.sidebar.info("JBP Master is available for Supplier / JBP only. Uploading or changing it will NOT replace the Planogram source.")
elif _planogram_source_origin == "master_fallback":
    st.sidebar.warning("No Current Store Data was uploaded: using Supplier/JBP Master as the explicit Planogram fallback. Upload Current Store Data to keep shelf decisions independent.")
    st.sidebar.caption(f"Planogram fallback: {supplier_master_upload.name}")

if not current_files:
    st.sidebar.info("NO ACTIVE DATA — upload an Excel/CSV snapshot or Supplier/JBP Master above.")
    st.markdown("## Waiting for data — calculations are disabled")
    st.info("No sales, costs, gross profit, inventory, invoices, supplier funding, or JBP figures will be displayed until you upload a valid file. To begin, upload an Excel/CSV file using **Current store data**, or upload a workbook using **Supplier / JBP Master Excel** in the sidebar.")
    st.caption("Only explicitly linked and validated source files are restored automatically. To configure a link, open Data Preparation Studio.")
    st.stop()

@st.cache_data(show_spinner=False, max_entries=24)
def _read_upload_bytes(file_bytes, file_name, preferred_sheets=()):
    """Cached parser: same uploaded bytes are parsed only once across Streamlit reruns."""
    buffer = BytesIO(file_bytes)
    if str(file_name).lower().endswith(".csv"):
        return pd.read_csv(buffer)
    xls = pd.ExcelFile(buffer)
    sheet = next((s for s in preferred_sheets if s in xls.sheet_names), xls.sheet_names[0])
    return pd.read_excel(xls, sheet_name=sheet)

@st.cache_data(show_spinner=False, max_entries=12)
def _read_current_workbook_bytes(file_bytes, file_name):
    """Open a current workbook once and parse Planogram Data + Weekly Sales from the same Excel handle."""
    buffer = BytesIO(file_bytes)
    xls = pd.ExcelFile(buffer)
    plan_sheet = "Planogram Data" if "Planogram Data" in xls.sheet_names else xls.sheet_names[0]
    plan = pd.read_excel(xls, sheet_name=plan_sheet)
    weekly = pd.read_excel(xls, sheet_name="Weekly Sales") if "Weekly Sales" in xls.sheet_names else None
    return plan, weekly

def _read_upload(uploaded, preferred_sheets=None):
    return _read_upload_bytes(uploaded.getvalue(), uploaded.name, tuple(preferred_sheets or ()))

@st.cache_data(show_spinner=False, max_entries=32)
def _cached_history_metrics(history_df, store_value, category_value, sku_values):
    """Compute SKU weekly trend metrics once per data/store/category combination. Business formulas match V5.8.3."""
    empty = pd.DataFrame()
    if history_df is None or history_df.empty or not {"Store","Category","SKU"}.issubset(history_df.columns):
        return empty

    hist = history_df.copy()
    hist["Store"] = hist["Store"].astype(str)
    hist["Category"] = hist["Category"].astype(str)
    hist["SKU"] = hist["SKU"].astype(str)
    hist = hist[(hist["Store"] == str(store_value)) & (hist["Category"] == str(category_value))].copy()
    units_col = "Units_Sold" if "Units_Sold" in hist.columns else ("Weekly_Units" if "Weekly_Units" in hist.columns else None)
    date_col = "Week_Start" if "Week_Start" in hist.columns else None
    revenue_col = "Revenue" if "Revenue" in hist.columns else None
    if not units_col or not date_col or hist.empty:
        return empty

    hist[units_col] = pd.to_numeric(hist[units_col], errors="coerce")
    if revenue_col:
        hist[revenue_col] = pd.to_numeric(hist[revenue_col], errors="coerce")
    hist[date_col] = pd.to_datetime(hist[date_col], errors="coerce")
    hist = hist.dropna(subset=[units_col, date_col]).copy()
    if hist.empty:
        return empty

    hist["_Year"] = hist["Year"] if "Year" in hist.columns else hist[date_col].dt.year
    hist["_Year"] = pd.to_numeric(hist["_Year"], errors="coerce")
    hist["_Week"] = hist["Week_No"] if "Week_No" in hist.columns else hist[date_col].dt.isocalendar().week.astype(int)
    hist["_Week"] = pd.to_numeric(hist["_Week"], errors="coerce")
    if hist["_Year"].dropna().empty:
        return empty

    current_hist_year = int(hist["_Year"].dropna().max())
    prior_hist_year = current_hist_year - 1
    current_hist = hist[hist["_Year"] == current_hist_year].copy()
    current_max_week = int(current_hist["_Week"].dropna().max()) if not current_hist.empty else None
    current_min_week = int(current_hist["_Week"].dropna().min()) if not current_hist.empty else None

    def _safe_growth(a, b):
        if pd.isna(a) or pd.isna(b) or float(b) == 0:
            return np.nan
        return float(a) / float(b) - 1.0

    def _window_stats(sku_frame, n):
        x = sku_frame.sort_values(date_col)
        vals = x[units_col].astype(float).dropna().tolist()
        if not vals:
            return np.nan, np.nan
        recent = vals[-n:]
        recent_avg = float(np.mean(recent)) if recent else np.nan
        if len(vals) >= 2 * n:
            previous = vals[-2*n:-n]
            g = _safe_growth(np.mean(recent), np.mean(previous))
        else:
            g = np.nan
        return recent_avg, g

    metric_rows = []
    for _sku in tuple(str(x) for x in sku_values):
        cur = current_hist[current_hist["SKU"] == _sku].sort_values(date_col).copy()
        prior = hist[(hist["_Year"] == prior_hist_year) & (hist["SKU"] == _sku)].copy()
        if current_min_week is not None and current_max_week is not None:
            prior_comp = prior[(prior["_Week"] >= current_min_week) & (prior["_Week"] <= current_max_week)].copy()
        else:
            prior_comp = prior.iloc[0:0].copy()

        vals = cur[units_col].astype(float).dropna().tolist()
        wow = _safe_growth(vals[-1], vals[-2]) if len(vals) >= 2 else np.nan
        avg4, g4 = _window_stats(cur, 4)
        avg8, g8 = _window_stats(cur, 8)
        avg13, g13 = _window_stats(cur, 13)
        cur_period_units = cur[units_col].mean() if len(cur) else np.nan
        prior_period_units = prior_comp[units_col].mean() if len(prior_comp) else np.nan
        yoy_units = _safe_growth(cur_period_units, prior_period_units)
        if revenue_col:
            cur_rev = cur[revenue_col].mean() if len(cur) else np.nan
            prior_rev = prior_comp[revenue_col].mean() if len(prior_comp) else np.nan
            yoy_revenue = _safe_growth(cur_rev, prior_rev)
        else:
            yoy_revenue = np.nan
        volatility = float(cur.tail(13)[units_col].std(ddof=1)) if len(cur.tail(13)) >= 2 else np.nan
        cweeks = int(cur["_Week"].nunique()) if len(cur) else 0
        pweeks = int(prior_comp["_Week"].nunique()) if len(prior_comp) else 0
        if cweeks >= 13 and pweeks >= max(8, int(round(cweeks * 0.75))):
            coverage = "Full"
        elif cweeks >= 4:
            coverage = "Partial"
        else:
            coverage = "Missing"
        metric_rows.append({
            "SKU": _sku, "WoW_Growth": wow, "Growth_4W": g4, "Growth_8W": g8, "Growth_13W": g13,
            "YoY_Units_Growth": yoy_units, "YoY_Revenue_Growth": yoy_revenue,
            "Avg_4W_Units": avg4, "Avg_8W_Units": avg8, "Avg_13W_Units": avg13,
            "Demand_Volatility_13W": volatility, "History_Current_Weeks": cweeks, "History_Prior_Weeks": pweeks,
            "History_Coverage": coverage, "Historical_Recent_8W_Units": avg8,
            "Historical_2025_Comparable_Units": prior_period_units,
        })

    metric_df = pd.DataFrame(metric_rows).set_index("SKU") if metric_rows else empty
    if not metric_df.empty and "Promo_Flag" in hist.columns:
        hist["Promo_Flag"] = pd.to_numeric(hist["Promo_Flag"], errors="coerce").fillna(0)
        promo_avg = hist[hist["Promo_Flag"] == 1].groupby("SKU")[units_col].mean()
        base_avg = hist[hist["Promo_Flag"] == 0].groupby("SKU")[units_col].mean()
        promo_uplift = (promo_avg / base_avg.replace(0, np.nan)) - 1
        metric_df["Historical_Promo_Uplift_Pct"] = promo_uplift.reindex(metric_df.index)
    return metric_df

@st.cache_data(show_spinner=False, max_entries=32)
def _cached_network_history_metrics(history_df, category_value, sku_values):
    """Network-level growth from aggregated weekly units/revenue across all stores.
    Growth is calculated after aggregation, never as an average of store percentages.
    """
    empty = pd.DataFrame()
    if history_df is None or history_df.empty or not {"Category","SKU"}.issubset(history_df.columns):
        return empty
    hist = history_df.copy()
    hist["Category"] = hist["Category"].astype(str)
    hist["SKU"] = hist["SKU"].astype(str)
    hist = hist[hist["Category"] == str(category_value)].copy()
    units_col = "Units_Sold" if "Units_Sold" in hist.columns else ("Weekly_Units" if "Weekly_Units" in hist.columns else None)
    date_col = "Week_Start" if "Week_Start" in hist.columns else None
    revenue_col = "Revenue" if "Revenue" in hist.columns else None
    if not units_col or not date_col or hist.empty:
        return empty
    hist[units_col] = pd.to_numeric(hist[units_col], errors="coerce")
    if revenue_col:
        hist[revenue_col] = pd.to_numeric(hist[revenue_col], errors="coerce")
    hist[date_col] = pd.to_datetime(hist[date_col], errors="coerce")
    hist = hist.dropna(subset=[units_col, date_col]).copy()
    hist["_Year"] = pd.to_numeric(hist["Year"] if "Year" in hist.columns else hist[date_col].dt.year, errors="coerce")
    hist["_Week"] = pd.to_numeric(hist["Week_No"] if "Week_No" in hist.columns else hist[date_col].dt.isocalendar().week.astype(int), errors="coerce")
    if hist["_Year"].dropna().empty:
        return empty

    agg_map = {units_col: "sum", date_col: "min"}
    if revenue_col:
        agg_map[revenue_col] = "sum"
    weekly = hist.groupby(["SKU","_Year","_Week"], as_index=False).agg(agg_map)
    current_year = int(weekly["_Year"].dropna().max())
    prior_year = current_year - 1
    current_hist = weekly[weekly["_Year"] == current_year].copy()
    current_min_week = int(current_hist["_Week"].min()) if not current_hist.empty else None
    current_max_week = int(current_hist["_Week"].max()) if not current_hist.empty else None

    def _safe_growth(a, b):
        if pd.isna(a) or pd.isna(b) or float(b) == 0:
            return np.nan
        return float(a) / float(b) - 1.0

    def _window(vals, n):
        vals = list(vals)
        if not vals:
            return np.nan, np.nan
        recent = vals[-n:]
        recent_avg = float(np.mean(recent))
        prev = vals[-2*n:-n] if len(vals) >= 2*n else []
        return recent_avg, (_safe_growth(np.mean(recent), np.mean(prev)) if prev else np.nan)

    rows=[]
    for sku in tuple(str(x) for x in sku_values):
        cur=current_hist[current_hist["SKU"]==sku].sort_values("_Week")
        prior=weekly[(weekly["_Year"]==prior_year)&(weekly["SKU"]==sku)].copy()
        prior_comp=prior[(prior["_Week"]>=current_min_week)&(prior["_Week"]<=current_max_week)] if current_min_week is not None else prior.iloc[0:0]
        vals=cur[units_col].astype(float).tolist()
        wow=_safe_growth(vals[-1], vals[-2]) if len(vals)>=2 else np.nan
        avg4,g4=_window(vals,4); avg8,g8=_window(vals,8); avg13,g13=_window(vals,13)
        cur_units=cur[units_col].mean() if len(cur) else np.nan
        prior_units=prior_comp[units_col].mean() if len(prior_comp) else np.nan
        yoy_units=_safe_growth(cur_units, prior_units)
        if revenue_col:
            yoy_rev=_safe_growth(cur[revenue_col].mean() if len(cur) else np.nan, prior_comp[revenue_col].mean() if len(prior_comp) else np.nan)
        else:
            yoy_rev=np.nan
        vol=float(cur.tail(13)[units_col].std(ddof=1)) if len(cur.tail(13))>=2 else np.nan
        cweeks=int(cur["_Week"].nunique()) if len(cur) else 0
        pweeks=int(prior_comp["_Week"].nunique()) if len(prior_comp) else 0
        coverage="Full" if cweeks>=13 and pweeks>=max(8,int(round(cweeks*0.75))) else ("Partial" if cweeks>=4 else "Missing")
        rows.append({"SKU":sku,"WoW_Growth":wow,"Growth_4W":g4,"Growth_8W":g8,"Growth_13W":g13,
                     "YoY_Units_Growth":yoy_units,"YoY_Revenue_Growth":yoy_rev,"Avg_4W_Units":avg4,
                     "Avg_8W_Units":avg8,"Avg_13W_Units":avg13,"Demand_Volatility_13W":vol,
                     "History_Current_Weeks":cweeks,"History_Prior_Weeks":pweeks,"History_Coverage":coverage})
    return pd.DataFrame(rows).set_index("SKU") if rows else empty


def _build_network_commercial_df(raw_df, history_df, category_value):
    """Build store-SKU commercial calculations, then aggregate to network SKU level."""
    base = raw_df[raw_df["Category"].astype(str) == str(category_value)].copy()
    if base.empty:
        return pd.DataFrame()
    numcols=["Weekly_Units","Unit_Price","Gross_Margin_Pct","Unit_Cost","Current_Stock_Units","Safety_Stock_Units","Lead_Time_Days","Target_Stock_Weeks"]
    for c in numcols:
        base[c]=pd.to_numeric(base[c], errors="coerce").fillna(0)
    base["On_Order_Qty"]=pd.to_numeric(base.get("On_Order_Qty",0), errors="coerce").fillna(0).clip(lower=0)
    base["ETA_Date"]=pd.to_datetime(base.get("ETA_Date",pd.NaT), errors="coerce")
    base["Weekly_Revenue"]=base["Weekly_Units"]*base["Unit_Price"]
    base["Weekly_Margin"]=base["Weekly_Revenue"]*base["Gross_Margin_Pct"]

    # Per-store history drives each store's demand / stock policy.
    metric_blocks=[]
    for s, grp in base.groupby("Store", sort=False):
        m=_cached_history_metrics(history_df, str(s), str(category_value), tuple(grp["SKU"].astype(str).tolist()))
        if not m.empty:
            m=m.reset_index(); m["Store"]=str(s); metric_blocks.append(m)
    if metric_blocks:
        metrics=pd.concat(metric_blocks, ignore_index=True)
        base["SKU"]=base["SKU"].astype(str); base["Store"]=base["Store"].astype(str)
        base=base.merge(metrics, on=["Store","SKU"], how="left")
    for c in ["WoW_Growth","Growth_4W","Growth_8W","Growth_13W","YoY_Units_Growth","YoY_Revenue_Growth","Avg_4W_Units","Avg_8W_Units","Avg_13W_Units","Demand_Volatility_13W"]:
        if c not in base: base[c]=np.nan
    if "History_Coverage" not in base: base["History_Coverage"]="Missing"

    def _baseline(r):
        if forecast_method=="4W Average": v=r.get("Avg_4W_Units",np.nan)
        elif forecast_method=="8W Average": v=r.get("Avg_8W_Units",np.nan)
        elif forecast_method=="13W Average": v=r.get("Avg_13W_Units",np.nan)
        elif forecast_method=="Current Snapshot": return float(r["Weekly_Units"])
        else:
            vals=[]; weights=[]
            for c,w in [("Avg_4W_Units",.40),("Avg_8W_Units",.35),("Avg_13W_Units",.25)]:
                if pd.notna(r.get(c,np.nan)): vals.append(float(r[c])); weights.append(w)
            return float(np.average(vals, weights=weights)) if vals else float(r["Weekly_Units"])
        return float(v) if pd.notna(v) else float(r["Weekly_Units"])
    base["Baseline_Weekly_Demand"]=base.apply(_baseline,axis=1)
    _cap=max(float(growth_cap_pct)/100.0,.01); _influence=float(trend_influence_pct)/100.0
    def _growth(r):
        parts=[]
        if use_wow_growth and pd.notna(r.get("WoW_Growth",np.nan)): parts.append((float(r["WoW_Growth"]),.10))
        if use_multiweek_trend:
            for c,w in [("Growth_4W",.25),("Growth_8W",.20),("Growth_13W",.20)]:
                if pd.notna(r.get(c,np.nan)): parts.append((float(r[c]),w))
        if use_yoy_growth and pd.notna(r.get("YoY_Units_Growth",np.nan)): parts.append((float(r["YoY_Units_Growth"]),.25))
        if not parts: return 0.0
        return float(np.clip(sum(np.clip(v,-_cap,_cap)*w for v,w in parts)/sum(w for _,w in parts),-_cap,_cap))
    base["Composite_Sales_Growth"]=base.apply(_growth,axis=1)
    base["Expected_Weekly_Demand"]=(base["Baseline_Weekly_Demand"]*(1+base["Composite_Sales_Growth"]*_influence).clip(.25,2)).clip(lower=0)
    base["Expected_Daily_Demand"]=base["Expected_Weekly_Demand"]/7
    base["Expected_Revenue"]=base["Expected_Weekly_Demand"]*base["Unit_Price"]
    base["Expected_Gross_Margin"]=base["Expected_Revenue"]*base["Gross_Margin_Pct"]
    z=NormalDist().inv_cdf(float(service_level_target)/100.0)
    scaled=base["Safety_Stock_Units"]*(base["Expected_Weekly_Demand"]/base["Weekly_Units"].replace(0,np.nan)).fillna(1)
    vol=z*base["Demand_Volatility_13W"].fillna(0)*np.sqrt(base["Lead_Time_Days"].clip(lower=1)/7)
    base["Dynamic_Safety_Stock"]=np.maximum(scaled,vol) if safety_stock_method=="Std. dev. based" else scaled
    base["Planning_Lead_Time_Weeks"]=np.maximum(1.0,base["Lead_Time_Days"].clip(lower=0)/7)
    base["Lead_Time_Demand"]=base["Expected_Weekly_Demand"]*base["Planning_Lead_Time_Weeks"]
    base["Dynamic_Reorder_Point"]=base["Lead_Time_Demand"]+base["Dynamic_Safety_Stock"]
    base["Dynamic_Min_Stock"]=base["Expected_Weekly_Demand"]*(float(planning_min_stock_weeks)+base["Planning_Lead_Time_Weeks"])+base["Dynamic_Safety_Stock"]
    base["Dynamic_Target_Stock"]=base["Expected_Weekly_Demand"]*(float(planning_target_stock_weeks)+base["Planning_Lead_Time_Weeks"])+base["Dynamic_Safety_Stock"]
    base["Dynamic_Max_Stock"]=base["Expected_Weekly_Demand"]*(float(planning_max_stock_weeks)+base["Planning_Lead_Time_Weeks"])+base["Dynamic_Safety_Stock"]
    base["Dynamic_Min_Stock"]=np.maximum(base["Dynamic_Min_Stock"],base["Dynamic_Reorder_Point"])
    base["Dynamic_Target_Stock"]=np.maximum(base["Dynamic_Target_Stock"],base["Dynamic_Min_Stock"])
    base["Dynamic_Max_Stock"]=np.maximum(base["Dynamic_Max_Stock"],base["Dynamic_Target_Stock"])
    _today=pd.Timestamp(date.today())
    has=(base["On_Order_Qty"]>0)&base["ETA_Date"].notna()&bool(use_inbound_planning)
    days=(base["ETA_Date"]-_today).dt.days.clip(lower=0)
    base["CI_Days_To_ETA"]=np.where(has,days,np.nan)
    base["CI_Expected_Units_Until_ETA"]=np.where(has,base["Expected_Daily_Demand"]*days.fillna(0),0.0)
    base["CI_Projected_Stock_Before_ETA"]=base["Current_Stock_Units"]-base["CI_Expected_Units_Until_ETA"]
    base["CI_Projected_Stock_After_ETA"]=np.where(has,base["CI_Projected_Stock_Before_ETA"]+base["On_Order_Qty"],base["Current_Stock_Units"])
    base["Stock_Gap_to_Target"]=(base["Dynamic_Target_Stock"]-base["CI_Projected_Stock_After_ETA"]).clip(lower=0)
    base["Excess_Above_Max"]=(base["CI_Projected_Stock_After_ETA"]-base["Dynamic_Max_Stock"]).clip(lower=0)
    base["Order_Now_Flag"]=base["CI_Projected_Stock_After_ETA"]<=base["Dynamic_Reorder_Point"]
    base["Recommended_Order_Qty"]=np.where(base["Order_Now_Flag"],np.ceil(base["Stock_Gap_to_Target"]),0.0)
    base["OOS_Before_ETA_Flag"]=has&(base["CI_Projected_Stock_Before_ETA"]<0)
    base["Inbound_Covered_Flag"]=(base["Current_Stock_Units"]<=base["Dynamic_Reorder_Point"])&has&(base["CI_Projected_Stock_After_ETA"]>base["Dynamic_Reorder_Point"])
    base["Excess_Flag"]=base["CI_Projected_Stock_After_ETA"]>base["Dynamic_Max_Stock"]
    base["Below_Target_Flag"]=base["CI_Projected_Stock_After_ETA"]<base["Dynamic_Target_Stock"]

    net=base.groupby("SKU",as_index=False).agg(
        Product=("Product","first"), Brand=("Brand","first"), Stores_Carrying=("Store","nunique"),
        Weekly_Units=("Weekly_Units","sum"), Expected_Weekly_Demand=("Expected_Weekly_Demand","sum"),
        Weekly_Revenue=("Weekly_Revenue","sum"), Weekly_Margin=("Weekly_Margin","sum"),
        Expected_Revenue=("Expected_Revenue","sum"), Expected_Gross_Margin=("Expected_Gross_Margin","sum"),
        Current_Stock_Units=("Current_Stock_Units","sum"), On_Order_Qty=("On_Order_Qty","sum"),
        Dynamic_Reorder_Point=("Dynamic_Reorder_Point","sum"), Dynamic_Min_Stock=("Dynamic_Min_Stock","sum"),
        Dynamic_Target_Stock=("Dynamic_Target_Stock","sum"), Dynamic_Max_Stock=("Dynamic_Max_Stock","sum"),
        Projected_Stock_After_ETA=("CI_Projected_Stock_After_ETA","sum"), Stock_Gap_to_Target=("Stock_Gap_to_Target","sum"),
        Recommended_Order_Qty=("Recommended_Order_Qty","sum"), Excess_Above_Max=("Excess_Above_Max","sum"),
        Stores_Needing_Order=("Order_Now_Flag","sum"), Stores_OOS_Before_ETA=("OOS_Before_ETA_Flag","sum"),
        Stores_Inbound_Covered=("Inbound_Covered_Flag","sum"), Stores_Excess=("Excess_Flag","sum"),
        Stores_Below_Target=("Below_Target_Flag","sum"),
    )
    net["Projected_Stock_Cover_Weeks"]=net["Projected_Stock_After_ETA"].clip(lower=0)/net["Expected_Weekly_Demand"].replace(0,np.nan)

    nh=_cached_network_history_metrics(history_df,str(category_value),tuple(net["SKU"].astype(str).tolist()))
    if not nh.empty:
        nh=nh.reset_index()
        net=net.merge(nh,on="SKU",how="left")
    else:
        for c in ["WoW_Growth","Growth_4W","Growth_8W","Growth_13W","YoY_Units_Growth","YoY_Revenue_Growth"]: net[c]=np.nan
        net["History_Coverage"]="Missing"
    return net




def ci_build_forward_growth_outlook(forecast_summary, future_frame, history_frame, horizons=(2, 4, 6, 8, 13)):
    """Forward SKU demand outlook based on the SAME Forecast Foundation output.

    Compare each cumulative future N-week P50 demand with the preceding N
    calendar weeks of OOS-corrected demand (not another forecast engine).
    Keep observed actual units for transparency. If either period is incomplete,
    leave the comparison undefined rather than inventing an estimate.
    """
    columns = ["SKU", "Forecast_Method", "Forecast_Accuracy", "History_Weeks"]
    for n in horizons:
        tag = f"{int(n)}W"
        columns += [
            f"Past_{tag}_Actual_Units", f"Past_{tag}_Corrected_Demand",
            f"Next_{tag}_Forecast_Units", f"Change_{tag}_Units",
            f"Change_{tag}_Pct", f"Direction_{tag}",
        ]
    empty = pd.DataFrame(columns=columns)
    if any(f is None or f.empty for f in (forecast_summary, future_frame, history_frame)):
        return empty
    if any("SKU" not in f.columns for f in (forecast_summary, future_frame, history_frame)):
        return empty
    if "Week_Start" not in future_frame or "Week_Start" not in history_frame:
        return empty
    if not {"Forecast_P50"}.issubset(future_frame.columns):
        return empty
    if not {"Actual_Units", "Corrected_Demand"}.issubset(history_frame.columns):
        return empty
    f = future_frame.copy()
    h = history_frame.copy()
    f["Week_Start"] = pd.to_datetime(f["Week_Start"], errors="coerce")
    h["Week_Start"] = pd.to_datetime(h["Week_Start"], errors="coerce")
    f["Forecast_P50"] = pd.to_numeric(f["Forecast_P50"], errors="coerce")
    for c in ["Actual_Units", "Corrected_Demand"]:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    f = f.dropna(subset=["Week_Start", "Forecast_P50"])
    h = h.dropna(subset=["Week_Start"])
    rows=[]
    for _, r in forecast_summary.drop_duplicates("SKU").iterrows():
        sku = str(r["SKU"])
        hg = (h[h["SKU"].astype(str).eq(sku)]
                .groupby("Week_Start", as_index=True)[["Actual_Units", "Corrected_Demand"]]
                .sum(min_count=1).sort_index())
        fg = (f[f["SKU"].astype(str).eq(sku)]
                .groupby("Week_Start", as_index=True)["Forecast_P50"]
                .sum(min_count=1).sort_index())
        if hg.empty or fg.empty:
            continue
        last_hist = hg.index.max()
        fg = fg[fg.index > last_hist]
        row = {
            "SKU":sku,
            "Forecast_Method":str(r.get("Best_Model", "—")),
            "Forecast_Accuracy":pd.to_numeric(r.get("Forecast_Accuracy", np.nan), errors="coerce"),
            "History_Weeks":pd.to_numeric(r.get("History_Weeks", np.nan), errors="coerce"),
        }
        for n in horizons:
            n = int(n)
            tag = f"{n}W"
            historical_dates = [last_hist - pd.Timedelta(weeks=i) for i in range(n - 1, -1, -1)]
            future_dates = [last_hist + pd.Timedelta(weeks=i) for i in range(1, n + 1)]
            hh = hg.reindex(historical_dates)
            ff = fg.reindex(future_dates)
            ok_hist = hh.notna().all().all()
            ok_future = ff.notna().all()
            row[f"Past_{tag}_Actual_Units"] = float(hh["Actual_Units"].sum()) if ok_hist else np.nan
            row[f"Past_{tag}_Corrected_Demand"] = float(hh["Corrected_Demand"].sum()) if ok_hist else np.nan
            row[f"Next_{tag}_Forecast_Units"] = float(ff.sum()) if ok_future else np.nan
            if ok_hist and ok_future:
                baseline = row[f"Past_{tag}_Corrected_Demand"]
                next_units = row[f"Next_{tag}_Forecast_Units"]
                delta = next_units - baseline
                pct = delta / baseline if baseline > 0 else np.nan
                if baseline <= 0 and next_units > 0:
                    direction = "New demand (no base)"
                elif not np.isfinite(pct):
                    direction = "No comparable base"
                elif pct >= 0.02:
                    direction = "Growing"
                elif pct <= -0.02:
                    direction = "Declining"
                else:
                    direction = "Stable"
                row[f"Change_{tag}_Units"] = delta
                row[f"Change_{tag}_Pct"] = pct
                row[f"Direction_{tag}"] = direction
            else:
                row[f"Change_{tag}_Units"] = np.nan
                row[f"Change_{tag}_Pct"] = np.nan
                row[f"Direction_{tag}"] = "Insufficient weeks"
        rows.append(row)
    return pd.DataFrame(rows, columns=columns) if rows else empty

# =========================================================
# FORECAST FOUNDATION — V5.9.22
# Forecast foundation shared by Commercial Intelligence, Inventory Bridge, Promo base demand and Planogram stock-impact scenarios.
# Flow: Historical Sales -> OOS Demand Correction -> Model Backtest -> Best Model -> P50/P80/P95
# =========================================================
def _forecast_oos_correct_units(frame, units_col="Units_Sold"):
    """Correct observed weekly sales for OOS suppression.
    Uses available-day scaling with a conservative 2.0x cap. A full OOS week
    falls back to the recent non-zero median. This is deliberately transparent
    and is a demand-correction layer, not a machine-learning forecast.
    """
    x = frame.copy().sort_values("_Date")
    units = pd.to_numeric(x[units_col], errors="coerce").fillna(0.0).clip(lower=0)
    oos = pd.to_numeric(x.get("OOS_Days", 0), errors="coerce").fillna(0.0).clip(lower=0, upper=7)
    avail = (7.0 - oos) / 7.0
    corrected = []
    history_nonzero = []
    for u, a in zip(units.to_numpy(dtype=float), avail.to_numpy(dtype=float)):
        if a > 0:
            c = min(u / max(a, 1e-6), u * 2.0 if u > 0 else 0.0)
        else:
            c = float(np.median(history_nonzero[-4:])) if history_nonzero else u
        c = max(float(c), float(u))
        corrected.append(c)
        if c > 0:
            history_nonzero.append(c)
    x["Actual_Units"] = units.to_numpy(dtype=float)
    x["Corrected_Demand"] = corrected
    x["Lost_Demand_Est"] = x["Corrected_Demand"] - x["Actual_Units"]
    return x


def _forecast_predict(train_values, model_name, horizon=1):
    arr = np.asarray(train_values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.full(horizon, np.nan)
    if model_name == "Naive":
        return np.full(horizon, arr[-1], dtype=float)
    if model_name == "MA4":
        return np.full(horizon, float(np.mean(arr[-min(4, len(arr)):])), dtype=float)
    if model_name == "MA8":
        return np.full(horizon, float(np.mean(arr[-min(8, len(arr)):])), dtype=float)
    if model_name == "Seasonal Naive":
        if len(arr) < 52:
            return np.full(horizon, np.nan)
        vals=[]
        for h in range(horizon):
            idx = len(arr) - 52 + (h % 52)
            vals.append(float(arr[idx]) if 0 <= idx < len(arr) else float(arr[-52 + (h % 52)]))
        return np.asarray(vals, dtype=float)
    if model_name == "Holt-Winters":
        if not _STATSMODELS_AVAILABLE or len(arr) < 6:
            return np.full(horizon, np.nan)
        try:
            # Full 52-week seasonality requires at least two seasonal cycles.
            if len(arr) >= 104:
                fit = ExponentialSmoothing(
                    arr, trend="add", damped_trend=True, seasonal="add", seasonal_periods=52,
                    initialization_method="estimated"
                ).fit(optimized=True, use_brute=False)
            else:
                # Transparent fallback when only ~1–2 years are available.
                fit = ExponentialSmoothing(
                    arr, trend="add", damped_trend=True, seasonal=None,
                    initialization_method="estimated"
                ).fit(optimized=True, use_brute=False)
            return np.maximum(np.asarray(fit.forecast(horizon), dtype=float), 0.0)
        except Exception:
            return np.full(horizon, np.nan)
    return np.full(horizon, np.nan)


def _forecast_backtest_one(series, test_weeks=8):
    y = np.asarray(series, dtype=float)
    y = y[np.isfinite(y)]
    models = ["Naive", "MA4", "MA8", "Seasonal Naive", "Holt-Winters"]
    rows=[]
    residual_map={}
    if len(y) < 10:
        return pd.DataFrame(), residual_map
    ntest=min(int(test_weeks), max(4, len(y)//4))
    start=len(y)-ntest
    for model in models:
        actual=[]; pred=[]
        for i in range(start, len(y)):
            train=y[:i]
            p=_forecast_predict(train, model, 1)[0]
            if np.isfinite(p):
                actual.append(float(y[i])); pred.append(float(max(p,0.0)))
        if len(actual) < 3:
            continue
        a=np.asarray(actual); f=np.asarray(pred)
        err=f-a
        denom=float(np.sum(np.abs(a)))
        wape=float(np.sum(np.abs(err))/denom) if denom>0 else np.nan
        mae=float(np.mean(np.abs(err)))
        bias=float(np.sum(err)/denom) if denom>0 else np.nan
        accuracy=float(np.clip(1.0-wape, 0.0, 1.0)) if np.isfinite(wape) else np.nan
        rows.append({"Model":model,"WAPE":wape,"MAE":mae,"Bias":bias,"Forecast_Accuracy":accuracy,"Backtest_Weeks":len(actual)})
        residual_map[model]=err
    return pd.DataFrame(rows), residual_map


@st.cache_data(show_spinner=False, max_entries=24)
def _cached_forecast_foundation(history_df, store_value, category_value, sku_values, horizon_weeks=13, backtest_weeks=8):
    """SKU x Store forecast foundation for Commercial Intelligence.
    Returns summary, model metrics, future forecast points, and corrected history.
    Forecast outputs can feed the V5.9.22 Inventory Bridge validation preview.
    Physical Planogram layout optimization remains isolated; Planogram Stock Impact may reuse the forecast inventory outputs as a scenario baseline.
    """
    empty = pd.DataFrame()
    if history_df is None or history_df.empty:
        return empty, empty, empty, empty
    req={"Store","Category","SKU"}
    if not req.issubset(history_df.columns):
        return empty, empty, empty, empty
    hist=history_df.copy()
    hist["Store"]=hist["Store"].astype(str)
    hist["Category"]=hist["Category"].astype(str)
    hist["SKU"]=hist["SKU"].astype(str)
    hist=hist[(hist["Store"]==str(store_value))&(hist["Category"]==str(category_value))&hist["SKU"].isin([str(x) for x in sku_values])].copy()
    units_col="Units_Sold" if "Units_Sold" in hist.columns else ("Weekly_Units" if "Weekly_Units" in hist.columns else None)
    date_col="Week_Start" if "Week_Start" in hist.columns else None
    if units_col is None or date_col is None or hist.empty:
        return empty, empty, empty, empty
    hist["_Date"]=pd.to_datetime(hist[date_col], errors="coerce")
    hist[units_col]=pd.to_numeric(hist[units_col], errors="coerce")
    hist=hist.dropna(subset=["_Date",units_col]).copy()
    if hist.empty:
        return empty, empty, empty, empty

    # Overlapping weekly Excel files must NEVER inflate demand through summing.
    # Exact re-uploads are removed; conflicting weekly values quarantine that SKU.
    hist, _overlap_audit = forecast_resolve_duplicate_weeks(hist, units_col)
    if hist.empty:
        return empty, empty, empty, empty
    fields = [units_col] + [c for c in (
        "Revenue", "Promo_Flag", "OOS_Days", "Actual_Unit_Price",
        "Base_Unit_Price", "Ending_Stock_Units") if c in hist.columns and c != units_col]
    weekly=hist[["Store","Category","SKU","_Date"] + fields].sort_values(["SKU","_Date"]).copy()

    # Store status / LFL proxy from available history when Store_Open_Date is absent.
    weekly["_Year"]=weekly["_Date"].dt.year
    max_year=int(weekly["_Year"].max())
    prior_year=max_year-1
    store_year=weekly.groupby("_Year")["_Date"].nunique().to_dict()
    cur_weeks=int(store_year.get(max_year,0)); prior_weeks=int(store_year.get(prior_year,0))
    if prior_weeks==0 and cur_weeks>0:
        store_status="New Store"
    elif prior_weeks>=26 and cur_weeks>=13:
        store_status="LFL Eligible"
    else:
        store_status="Existing Store"

    summaries=[]; model_rows=[]; future_rows=[]; history_rows=[]
    z80=NormalDist().inv_cdf(0.80); z95=NormalDist().inv_cdf(0.95)
    for sku, g in weekly.groupby("SKU", sort=False):
        g=g.sort_values("_Date").copy()
        # Weekly algorithms treat each row as one consecutive week; do not
        # interpret missing weeks as if they were observed consecutive weeks.
        gap=g["_Date"].diff().dt.days.ne(7)
        if len(g):
            gap.iloc[0] = False
        if bool(gap.any()):
            last_segment=int(gap.cumsum().iloc[-1])
            g=g.loc[gap.cumsum().eq(last_segment)].copy()
        g=_forecast_oos_correct_units(g, units_col=units_col)
        y=g["Corrected_Demand"].to_numpy(dtype=float)
        if len(y)<10:
            continue
        metrics,resids=_forecast_backtest_one(y, test_weeks=backtest_weeks)
        if metrics.empty:
            continue
        metrics=metrics.sort_values(["WAPE","Bias","MAE"], key=lambda col: col.abs() if col.name=="Bias" else col, na_position="last")
        best=str(metrics.iloc[0]["Model"])
        best_metrics=metrics.iloc[0]
        fc=_forecast_predict(y,best,int(horizon_weeks))
        if not np.isfinite(fc).any():
            continue
        fc=np.nan_to_num(fc, nan=float(np.nanmean(y[-4:])))
        resid=np.asarray(resids.get(best,[]),dtype=float)
        sigma=float(np.std(resid,ddof=1)) if len(resid)>=2 else float(np.std(y[-min(13,len(y)):],ddof=1) if len(y)>=2 else 0.0)
        p50=float(max(fc[0],0.0)); p80=float(max(p50+z80*sigma,p50)); p95=float(max(p50+z95*sigma,p80))
        last4=float(np.mean(y[-min(4,len(y)):]))
        oos_weeks=int((pd.to_numeric(g.get("OOS_Days",0),errors="coerce").fillna(0)>0).sum())
        lost=float(g["Lost_Demand_Est"].sum())
        promo_weeks=int((pd.to_numeric(g.get("Promo_Flag",0),errors="coerce").fillna(0)>0).sum()) if "Promo_Flag" in g.columns else 0
        summaries.append({
            "SKU":str(sku),"History_Weeks":int(len(g)),"Store_Status":store_status,
            "Actual_Recent_4W":float(g["Actual_Units"].tail(4).mean()),"Corrected_Demand_Recent_4W":last4,
            "Lost_Demand_Est_Total":lost,"OOS_Weeks":oos_weeks,"Promo_Weeks":promo_weeks,
            "Best_Model":best,"Forecast_P50":p50,"Forecast_P80":p80,"Forecast_P95":p95,
            "Forecast_4W_Avg":float(np.mean(fc[:min(4,len(fc))])),"Forecast_13W_Avg":float(np.mean(fc)),
            "WAPE":float(best_metrics["WAPE"]),"MAE":float(best_metrics["MAE"]),"Bias":float(best_metrics["Bias"]),
            "Forecast_Accuracy":float(best_metrics["Forecast_Accuracy"]),"Backtest_Weeks":int(best_metrics["Backtest_Weeks"]),
            "Residual_Sigma":sigma,
        })
        for _,mr in metrics.iterrows():
            model_rows.append({"SKU":str(sku),**mr.to_dict()})
        last_date=pd.Timestamp(g["_Date"].max())
        for i,val in enumerate(fc, start=1):
            fdate=last_date+pd.Timedelta(days=7*i)
            fv=float(max(val,0.0))
            future_rows.append({"SKU":str(sku),"Week_Start":fdate,"Forecast_P50":fv,
                                "Forecast_P80":float(max(fv+z80*sigma,fv)),"Forecast_P95":float(max(fv+z95*sigma,fv))})
        hist_out=g[["SKU","_Date","Actual_Units","Corrected_Demand","Lost_Demand_Est"]].copy()
        hist_out=hist_out.rename(columns={"_Date":"Week_Start"})
        history_rows.extend(hist_out.to_dict("records"))
    return pd.DataFrame(summaries),pd.DataFrame(model_rows),pd.DataFrame(future_rows),pd.DataFrame(history_rows)


def _build_scope_forecast(history_df, current_raw, store_scope, category_scope,
                          horizon_weeks=13, backtest_weeks=8):
    """Build one forecast view across any Store / Category scope.

    The forecasting engine remains SKU x Store. Category / Brand / Network views
    are aggregation layers over those same SKU x Store forecasts.
    """
    empty=pd.DataFrame()
    if current_raw is None or current_raw.empty:
        return empty,empty,empty,empty
    base=current_raw.copy()
    for c in ["Store","Category","SKU","Product","Brand"]:
        if c not in base.columns:
            if c in ["Product","Brand"]:
                base[c]=""
            else:
                return empty,empty,empty,empty
        base[c]=base[c].fillna("").astype(str)

    if str(store_scope)!="All Stores":
        base=base[base["Store"].eq(str(store_scope))].copy()
    if str(category_scope)!="All Categories":
        base=base[base["Category"].eq(str(category_scope))].copy()
    if base.empty:
        return empty,empty,empty,empty

    summaries=[]; models=[]; futures=[]; histories=[]
    for (_st,_cat), sg in base.groupby(["Store","Category"], sort=True):
        skus=tuple(sg["SKU"].drop_duplicates().tolist())
        sm,mm,fu,hi=_cached_forecast_foundation(
            history_df,str(_st),str(_cat),skus,
            horizon_weeks=int(horizon_weeks),backtest_weeks=int(backtest_weeks)
        )
        meta=sg[["SKU","Product","Brand"]].drop_duplicates("SKU")

        def _decorate(frame):
            if frame is None or frame.empty:
                return pd.DataFrame()
            x=frame.copy()
            x["SKU"]=x["SKU"].astype(str)
            x["Store"]=str(_st)
            x["Category"]=str(_cat)
            x=x.merge(meta,on="SKU",how="left")
            return x

        sm=_decorate(sm); mm=_decorate(mm); fu=_decorate(fu); hi=_decorate(hi)
        if not sm.empty: summaries.append(sm)
        if not mm.empty: models.append(mm)
        if not fu.empty: futures.append(fu)
        if not hi.empty: histories.append(hi)

    return (
        pd.concat(summaries,ignore_index=True,sort=False) if summaries else empty,
        pd.concat(models,ignore_index=True,sort=False) if models else empty,
        pd.concat(futures,ignore_index=True,sort=False) if futures else empty,
        pd.concat(histories,ignore_index=True,sort=False) if histories else empty,
    )


def _scope_forecast_backtest_series(summary_df, history_df):
    """Rebuild one-step backtests for the active aggregate scope.

    Forecast Accuracy at Category / Brand / multi-store level is therefore
    calculated from aggregate forecast vs aggregate corrected demand, rather
    than averaging SKU accuracy percentages.
    """
    if summary_df is None or summary_df.empty or history_df is None or history_df.empty:
        return pd.DataFrame(), {"WAPE":np.nan,"Bias":np.nan,"Accuracy":np.nan}

    keys=["Store","Category","SKU"]
    s=summary_df.copy()
    h=history_df.copy()
    for c in keys:
        if c not in s.columns or c not in h.columns:
            return pd.DataFrame(), {"WAPE":np.nan,"Bias":np.nan,"Accuracy":np.nan}
        s[c]=s[c].astype(str); h[c]=h[c].astype(str)

    allowed=pd.MultiIndex.from_frame(s[keys].drop_duplicates())
    h_idx=pd.MultiIndex.from_frame(h[keys])
    h=h[h_idx.isin(allowed)].copy()
    if h.empty:
        return pd.DataFrame(), {"WAPE":np.nan,"Bias":np.nan,"Accuracy":np.nan}

    lookup={}
    for _,r in s.drop_duplicates(keys).iterrows():
        lookup[(str(r["Store"]),str(r["Category"]),str(r["SKU"]))]={
            "model":str(r.get("Best_Model","Naive")),
            "ntest":int(pd.to_numeric(pd.Series([r.get("Backtest_Weeks",8)]),errors="coerce").fillna(8).iloc[0]),
        }

    rows=[]
    for key,g in h.groupby(keys,sort=False):
        info=lookup.get(tuple(map(str,key)))
        if not info:
            continue
        g=g.copy().sort_values("Week_Start")
        y=pd.to_numeric(g["Corrected_Demand"],errors="coerce").to_numpy(dtype=float)
        actual_units=pd.to_numeric(g["Actual_Units"],errors="coerce").fillna(0).to_numpy(dtype=float)
        dates=pd.to_datetime(g["Week_Start"],errors="coerce").to_numpy()
        valid=np.isfinite(y)
        y=y[valid]; actual_units=actual_units[valid]; dates=dates[valid]
        if len(y)<10:
            continue
        ntest=min(max(int(info["ntest"]),3),len(y)-1)
        start=len(y)-ntest
        for i in range(start,len(y)):
            pred=_forecast_predict(y[:i],info["model"],1)[0]
            if not np.isfinite(pred):
                continue
            rows.append({
                "Week_Start":pd.Timestamp(dates[i]),
                "Actual_Units":float(actual_units[i]),
                "Corrected_Demand":float(y[i]),
                "Backtest_Forecast":float(max(pred,0.0)),
            })

    if not rows:
        return pd.DataFrame(), {"WAPE":np.nan,"Bias":np.nan,"Accuracy":np.nan}

    bt=pd.DataFrame(rows).groupby("Week_Start",as_index=False).agg(
        Actual_Units=("Actual_Units","sum"),
        Corrected_Demand=("Corrected_Demand","sum"),
        Backtest_Forecast=("Backtest_Forecast","sum"),
    ).sort_values("Week_Start")

    a=bt["Corrected_Demand"].to_numpy(dtype=float)
    f=bt["Backtest_Forecast"].to_numpy(dtype=float)
    denom=float(np.sum(np.abs(a)))
    wape=float(np.sum(np.abs(f-a))/denom) if denom>0 else np.nan
    bias=float(np.sum(f-a)/denom) if denom>0 else np.nan
    acc=float(np.clip(1.0-wape,0.0,1.0)) if np.isfinite(wape) else np.nan
    return bt, {"WAPE":wape,"Bias":bias,"Accuracy":acc}


def _forecast_sum_for_weeks(values, weeks, fallback_weekly=0.0):
    """Sum a weekly forecast vector over a fractional number of weeks.
    If the requested horizon extends beyond the 13-week forecast, the final forecast week is carried forward.
    """
    try:
        horizon=max(float(weeks),0.0)
    except Exception:
        horizon=0.0
    vals=np.asarray(values,dtype=float)
    vals=vals[np.isfinite(vals)]
    fallback=max(float(fallback_weekly or 0.0),0.0)
    if len(vals)==0:
        return fallback*horizon
    full=int(np.floor(horizon))
    frac=float(horizon-full)
    total=0.0
    for i in range(full):
        total += float(vals[i]) if i < len(vals) else float(vals[-1])
    if frac>0:
        idx=full
        total += frac*(float(vals[idx]) if idx < len(vals) else float(vals[-1]))
    return max(total,0.0)


def _build_forecast_inventory_bridge(current_df, history_df, store_value, category_value, forecast_level,
                                     service_level_pct, safety_method, min_weeks, target_weeks, max_weeks,
                                     use_inbound=True, protect_oos_flag=True):
    """Parallel forecast-driven inventory calculation for validation.

    Important: returns separate Forecast_* inventory fields and never overwrites the legacy Dynamic_* fields.
    Therefore V5.9.22 does not change Planogram optimization behavior.
    """
    if current_df is None or current_df.empty:
        return pd.DataFrame()
    base=current_df.copy()
    base["SKU"]=base["SKU"].astype(str)
    skus=tuple(base["SKU"].tolist())
    summary,_models,future,_history=_cached_forecast_foundation(
        history_df, str(store_value), str(category_value), skus, horizon_weeks=13, backtest_weeks=8
    )

    level_map={"P50 - Base":"Forecast_P50","P80 - Safer":"Forecast_P80","P95 - High Coverage":"Forecast_P95"}
    level_col=level_map.get(str(forecast_level),"Forecast_P50")

    smap={}
    if summary is not None and not summary.empty:
        ss=summary.copy(); ss["SKU"]=ss["SKU"].astype(str)
        smap=ss.set_index("SKU").to_dict("index")
    fmap={}
    if future is not None and not future.empty and level_col in future.columns:
        ff=future.copy(); ff["SKU"]=ff["SKU"].astype(str)
        ff["Week_Start"]=pd.to_datetime(ff["Week_Start"],errors="coerce")
        for sku,g in ff.sort_values("Week_Start").groupby("SKU",sort=False):
            fmap[str(sku)]=pd.to_numeric(g[level_col],errors="coerce").dropna().to_numpy(dtype=float)

    z=NormalDist().inv_cdf(float(service_level_pct)/100.0)
    today=pd.Timestamp(date.today())
    rows=[]
    for _,r in base.iterrows():
        sku=str(r["SKU"])
        legacy=max(float(pd.to_numeric(pd.Series([r.get("Expected_Weekly_Demand",r.get("Weekly_Units",0))]),errors="coerce").fillna(0).iloc[0]),0.0)
        vals=fmap.get(sku,np.asarray([],dtype=float))
        sinfo=smap.get(sku,{})
        forecast_ok=len(vals)>0
        if forecast_ok:
            weekly=float(np.mean(vals[:min(4,len(vals))]))
            accuracy=float(sinfo.get("Forecast_Accuracy",np.nan))
            method=str(sinfo.get("Best_Model",""))
        else:
            weekly=legacy
            accuracy=np.nan
            method="Legacy fallback"
            vals=np.asarray([legacy],dtype=float)

        weekly=max(weekly,0.0)
        lead_days=max(float(r.get("Lead_Time_Days",0) or 0),0.0)
        planning_lead=max(1.0,lead_days/7.0)
        current_stock=max(float(r.get("Current_Stock_Units",0) or 0),0.0)
        on_order=max(float(r.get("On_Order_Qty",0) or 0),0.0)
        current_weekly=max(float(r.get("Weekly_Units",0) or 0),0.0)
        current_safety=max(float(r.get("Safety_Stock_Units",0) or 0),0.0)
        volatility=float(r.get("Demand_Volatility_13W",0) or 0) if pd.notna(r.get("Demand_Volatility_13W",np.nan)) else 0.0

        lead_demand=_forecast_sum_for_weeks(vals,planning_lead,weekly)
        scaled_safety=current_safety*(weekly/current_weekly) if current_weekly>0 else current_safety
        vol_safety=z*max(volatility,0.0)*np.sqrt(max(lead_days,1.0)/7.0)
        dyn_safety=max(scaled_safety,vol_safety) if str(safety_method)=="Std. dev. based" else scaled_safety

        reorder=lead_demand+dyn_safety
        min_stock=_forecast_sum_for_weeks(vals,planning_lead+float(min_weeks),weekly)+dyn_safety
        target_stock=_forecast_sum_for_weeks(vals,planning_lead+float(target_weeks),weekly)+dyn_safety
        max_stock=_forecast_sum_for_weeks(vals,planning_lead+float(max_weeks),weekly)+dyn_safety
        min_stock=max(min_stock,reorder)
        target_stock=max(target_stock,min_stock)
        max_stock=max(max_stock,target_stock)

        eta=r.get("ETA_Date",pd.NaT)
        eta=pd.to_datetime(eta,errors="coerce")
        has_inbound=bool(use_inbound and on_order>0 and pd.notna(eta))
        if has_inbound:
            days_eta=max((eta-today).days,0)
            eta_weeks=float(days_eta)/7.0
            demand_to_eta=_forecast_sum_for_weeks(vals,eta_weeks,weekly)
            before_eta=current_stock-demand_to_eta
            after_eta=before_eta+on_order
        else:
            days_eta=np.nan
            demand_to_eta=0.0
            before_eta=current_stock
            after_eta=current_stock

        gap=max(target_stock-after_eta,0.0)
        excess=max(after_eta-max_stock,0.0)
        order_now=after_eta<=reorder
        rec_order=float(np.ceil(gap)) if order_now else 0.0
        cover=(max(after_eta,0.0)/weekly) if weekly>0 else np.nan

        if bool(protect_oos_flag) and has_inbound and before_eta<0:
            action="Urgent — OOS Before ETA"
        elif after_eta>max_stock:
            action="Excess — Reduce / Delay Order"
        elif current_stock<=reorder and has_inbound and after_eta>reorder:
            action="Inbound Covered"
        elif after_eta<=reorder:
            action="Order Now / Expedite"
        elif after_eta<target_stock:
            action="Monitor — Below Target"
        else:
            action="Healthy"

        rows.append({
            "SKU":sku,"Product":r.get("Product",""),"Brand":r.get("Brand",""),
            "Forecast_Level":str(forecast_level),"Forecast_Available":forecast_ok,"Forecast_Method":method,
            "Forecast_Accuracy":accuracy,
            "Forecast_History_Weeks":int(sinfo.get("History_Weeks",0) or 0) if forecast_ok else 0,
            "Legacy_Expected_Weekly_Demand":legacy,
            "Forecast_Weekly_Demand":weekly,
            "Forecast_Demand_Change_vs_Legacy":(weekly/legacy-1.0) if legacy>0 else np.nan,
            "Planning_Lead_Time_Weeks":planning_lead,"Lead_Time_Forecast_Demand":lead_demand,
            "Forecast_Safety_Stock":dyn_safety,"Forecast_Reorder_Point":reorder,
            "Forecast_Min_Stock":min_stock,"Forecast_Target_Stock":target_stock,"Forecast_Max_Stock":max_stock,
            "Current_Stock_Units":current_stock,"On_Order_Qty":on_order,"Forecast_Days_To_ETA":days_eta,
            "Forecast_Demand_Until_ETA":demand_to_eta,"Forecast_Projected_Stock_Before_ETA":before_eta,
            "Forecast_Projected_Stock_After_ETA":after_eta,"Forecast_Stock_Cover_Weeks":cover,
            "Forecast_Stock_Gap_to_Target":gap,"Forecast_Recommended_Order_Qty":rec_order,
            "Forecast_Excess_Above_Max":excess,"Forecast_Order_Now_Flag":bool(order_now),
            "Forecast_Supply_Action":action,
        })
    return pd.DataFrame(rows)


def _validate_forecast_inventory_bridge(bridge_df, current_df, history_df, store_value, category_value,
                                        forecast_level, min_weeks, target_weeks):
    """Independent validation of the Forecast -> Inventory bridge.

    This does NOT reuse the bridge's calculated reorder/target/order outputs as the expected answer.
    It rebuilds the selected future forecast vector and independently recomputes:
      1) Reorder Point
      2) Target Stock
      3) Recommended Order
    """
    if bridge_df is None or bridge_df.empty:
        return {
            "reorder_status":"WARNING","reorder_diff":np.nan,
            "target_status":"WARNING","target_diff":np.nan,
            "order_status":"WARNING","order_diff":np.nan,
            "legacy_delta":0.0,"changed_skus":0,
        }

    b = bridge_df.copy()
    b["SKU"] = b["SKU"].astype(str)

    # Same forecast INPUT, independent inventory arithmetic.
    skus = tuple(b["SKU"].tolist())
    _summary, _models, future, _history = _cached_forecast_foundation(
        history_df, str(store_value), str(category_value), skus, horizon_weeks=13, backtest_weeks=8
    )
    level_map = {
        "P50 - Base":"Forecast_P50",
        "P80 - Safer":"Forecast_P80",
        "P95 - High Coverage":"Forecast_P95",
    }
    level_col = level_map.get(str(forecast_level), "Forecast_P50")

    fmap = {}
    if future is not None and not future.empty and level_col in future.columns:
        ff = future.copy()
        ff["SKU"] = ff["SKU"].astype(str)
        ff["Week_Start"] = pd.to_datetime(ff["Week_Start"], errors="coerce")
        for sku, g in ff.sort_values("Week_Start").groupby("SKU", sort=False):
            fmap[str(sku)] = pd.to_numeric(g[level_col], errors="coerce").dropna().to_numpy(dtype=float)

    def _independent_horizon_sum(values, weeks, fallback_weekly):
        """Independent horizon calculation; does not call _forecast_sum_for_weeks."""
        try:
            horizon = max(float(weeks), 0.0)
        except Exception:
            horizon = 0.0
        vals = np.asarray(values, dtype=float)
        vals = vals[np.isfinite(vals)]
        fallback = max(float(fallback_weekly or 0.0), 0.0)
        if len(vals) == 0:
            return fallback * horizon
        whole = int(np.floor(horizon))
        fraction = float(horizon - whole)
        total = 0.0
        if whole > 0:
            usable = min(whole, len(vals))
            total += float(np.sum(vals[:usable]))
            if whole > len(vals):
                total += float(whole - len(vals)) * float(vals[-1])
        if fraction > 0:
            idx = whole
            frac_value = float(vals[idx]) if idx < len(vals) else float(vals[-1])
            total += fraction * frac_value
        return max(float(total), 0.0)

    reorder_expected = []
    target_expected = []
    order_expected = []

    for _, r in b.iterrows():
        sku = str(r["SKU"])
        vals = fmap.get(sku, np.asarray([], dtype=float))
        weekly = max(float(r.get("Forecast_Weekly_Demand", 0) or 0), 0.0)
        lead_weeks = max(float(r.get("Planning_Lead_Time_Weeks", 1.0) or 1.0), 1.0)
        safety = max(float(r.get("Forecast_Safety_Stock", 0) or 0), 0.0)

        independent_lead = _independent_horizon_sum(vals, lead_weeks, weekly)
        expected_reorder = independent_lead + safety

        independent_min = _independent_horizon_sum(vals, lead_weeks + float(min_weeks), weekly) + safety
        independent_min = max(independent_min, expected_reorder)

        independent_target = _independent_horizon_sum(vals, lead_weeks + float(target_weeks), weekly) + safety
        independent_target = max(independent_target, independent_min)

        projected_after = max(float(r.get("Forecast_Projected_Stock_After_ETA", 0) or 0), 0.0)
        expected_gap = max(independent_target - projected_after, 0.0)
        expected_order = float(np.ceil(expected_gap)) if projected_after <= expected_reorder else 0.0

        reorder_expected.append(expected_reorder)
        target_expected.append(independent_target)
        order_expected.append(expected_order)

    reorder_actual = pd.to_numeric(b["Forecast_Reorder_Point"], errors="coerce").fillna(0).to_numpy(dtype=float)
    target_actual = pd.to_numeric(b["Forecast_Target_Stock"], errors="coerce").fillna(0).to_numpy(dtype=float)
    order_actual = pd.to_numeric(b["Forecast_Recommended_Order_Qty"], errors="coerce").fillna(0).to_numpy(dtype=float)

    reorder_diff = float(np.max(np.abs(reorder_actual - np.asarray(reorder_expected)))) if len(b) else 0.0
    target_diff = float(np.max(np.abs(target_actual - np.asarray(target_expected)))) if len(b) else 0.0
    order_diff = float(np.max(np.abs(order_actual - np.asarray(order_expected)))) if len(b) else 0.0

    def _status(diff, pass_tol=0.01, warn_tol=0.10):
        if not np.isfinite(diff):
            return "WARNING"
        if diff <= pass_tol:
            return "PASS"
        if diff <= warn_tol:
            return "WARNING"
        return "FAIL"

    # Legacy vs Forecast is diagnostic, not pass/fail.
    legacy_total = 0.0
    changed_skus = 0
    if current_df is not None and not current_df.empty:
        c = current_df.copy()
        c["SKU"] = c["SKU"].astype(str)
        if "Recommended_Order_Qty" in c.columns:
            legacy_map = dict(zip(
                c["SKU"],
                pd.to_numeric(c["Recommended_Order_Qty"], errors="coerce").fillna(0.0)
            ))
            legacy_total = float(sum(legacy_map.get(str(s), 0.0) for s in b["SKU"]))
            changed_skus = int(sum(
                abs(float(order_actual[i]) - float(legacy_map.get(str(sku), 0.0))) > 0.5
                for i, sku in enumerate(b["SKU"].tolist())
            ))

    return {
        "reorder_status": _status(reorder_diff),
        "reorder_diff": reorder_diff,
        "target_status": _status(target_diff),
        "target_diff": target_diff,
        "order_status": _status(order_diff, pass_tol=0.01, warn_tol=0.50),
        "order_diff": order_diff,
        "legacy_delta": float(np.sum(order_actual)) - legacy_total,
        "changed_skus": changed_skus,
    }



def _build_planogram_stock_impact(current_df, bridge_df, optimized_df, manual_df):
    """Translate planogram demand changes into inventory consequences.

    The validated Forecast -> Inventory bridge remains the inventory baseline.
    Planogram does not build a second forecast model. Instead, the same commercial
    demand response used for Current / Optimized / Manual is applied as a scenario
    multiplier to the selected P50/P80/P95 forecast inventory baseline.
    """
    if current_df is None or current_df.empty or bridge_df is None or bridge_df.empty:
        return pd.DataFrame()

    cur=current_df.copy(); cur["SKU"]=cur["SKU"].astype(str)
    b=bridge_df.copy(); b["SKU"]=b["SKU"].astype(str)
    cur_map=cur.set_index("SKU").to_dict("index")

    opt=optimized_df.copy() if optimized_df is not None else pd.DataFrame()
    if not opt.empty:
        opt["SKU"]=opt["SKU"].astype(str)
        opt_units=dict(zip(opt["SKU"],pd.to_numeric(opt.get("Projected_Units",0),errors="coerce").fillna(0)))
        opt_facings=dict(zip(opt["SKU"],pd.to_numeric(opt.get("Suggested_Facings",0),errors="coerce").fillna(0)))
    else:
        opt_units={}; opt_facings={}

    man=manual_df.copy() if manual_df is not None else pd.DataFrame()
    if not man.empty:
        man["SKU"]=man["SKU"].astype(str)
        man_units=dict(zip(man["SKU"],pd.to_numeric(man.get("Manual_Projected_Units",0),errors="coerce").fillna(0)))
        man_facings=dict(zip(man["SKU"],pd.to_numeric(man.get("Manual_Facings",0),errors="coerce").fillna(0)))
    else:
        man_units={}; man_facings={}

    rows=[]
    for _,r in b.iterrows():
        sku=str(r["SKU"]); c=cur_map.get(sku,{})
        current_units=max(float(c.get("Weekly_Units",0) or 0),0.0)
        current_facings=float(c.get("Current_Facings",0) or 0)
        base_order=max(float(r.get("Forecast_Recommended_Order_Qty",0) or 0),0.0)
        base_target=max(float(r.get("Forecast_Target_Stock",0) or 0),0.0)
        base_reorder=max(float(r.get("Forecast_Reorder_Point",0) or 0),0.0)
        base_safety=max(float(r.get("Forecast_Safety_Stock",0) or 0),0.0)
        base_lead=max(float(r.get("Lead_Time_Forecast_Demand",0) or 0),0.0)
        base_eta_demand=max(float(r.get("Forecast_Demand_Until_ETA",0) or 0),0.0)
        forecast_weekly=max(float(r.get("Forecast_Weekly_Demand",0) or 0),0.0)
        current_stock=max(float(r.get("Current_Stock_Units",0) or 0),0.0)
        on_order=max(float(r.get("On_Order_Qty",0) or 0),0.0)
        has_inbound=bool(on_order>0 and pd.notna(r.get("Forecast_Days_To_ETA",np.nan)))

        plans=[
            ("Current",current_units,current_facings),
            ("Optimized",float(opt_units.get(sku,current_units)),float(opt_facings.get(sku,current_facings))),
            ("Manual",float(man_units.get(sku,current_units)),float(man_facings.get(sku,current_facings))),
        ]
        for plan,projected_units,plan_facings in plans:
            if current_units>0:
                factor=max(float(projected_units)/current_units,0.0)
            else:
                factor=1.0
            plan_weekly=forecast_weekly*factor
            plan_lead=base_lead*factor
            plan_safety=base_safety*factor
            plan_reorder=base_reorder*factor
            plan_target=base_target*factor
            plan_eta_demand=base_eta_demand*factor
            if has_inbound:
                projected_after=current_stock-plan_eta_demand+on_order
            else:
                projected_after=current_stock
            gap=max(plan_target-projected_after,0.0)
            order=float(np.ceil(gap)) if projected_after<=plan_reorder else 0.0
            order_delta=order-base_order
            target_delta=plan_target-base_target

            if plan=="Current":
                support=str(r.get("Forecast_Supply_Action","Baseline"))
            elif factor>1.001 and order_delta>0.5:
                support="Additional Order Required"
            elif factor>1.001 and projected_after<=plan_reorder:
                support="Stock Risk"
            elif factor>1.001 and has_inbound:
                support="Supported by Inbound"
            elif factor<0.999 and projected_after>plan_target:
                support="Potential Excess Review"
            elif abs(factor-1.0)<=0.001:
                support="No Stock Change"
            else:
                support="Stock Supported"

            rows.append({
                "Plan":plan,"SKU":sku,"Product":r.get("Product",""),"Brand":r.get("Brand",""),
                "Current_Facings":current_facings,"Plan_Facings":plan_facings,
                "Planogram_Demand_Factor":factor,"Forecast_Weekly_Demand":plan_weekly,
                "Forecast_Demand_Delta":plan_weekly-forecast_weekly,
                "Lead_Time_Demand":plan_lead,"Safety_Stock":plan_safety,
                "Reorder_Point":plan_reorder,"Target_Stock":plan_target,
                "Target_Stock_Delta":target_delta,"Projected_Stock_After_ETA":projected_after,
                "Recommended_Order":order,"Order_Delta_vs_Current":order_delta,
                "Stock_Support":support,
            })
    return pd.DataFrame(rows)


# =========================================================
# CATEGORY GROWTH INTELLIGENCE — V5.9.22
# All Stores / Network category-level commercial performance.
# WoW = latest complete week vs prior week.
# MoM = latest 4 weeks vs previous 4 weeks (weekly retail data basis).
# YoY = latest 4 weeks vs comparable weeks 52 weeks earlier.
# Annual table uses full-year comparison for completed years and YTD-vs-LY-YTD
# for the latest partial year.
# =========================================================
def _prepare_category_weekly_history(history_df, category_value, store_value="All Stores", sku_values=()):

    if history_df is None or history_df.empty:
        return pd.DataFrame()
    h=history_df.copy()
    if "Category" not in h.columns or "Week_Start" not in h.columns:
        return pd.DataFrame()
    if str(category_value)!="All Categories":
        h=h[h["Category"].astype(str).eq(str(category_value))].copy()
    if str(store_value)!="All Stores":
        if "Store" not in h.columns:
            return pd.DataFrame()
        h=h[h["Store"].astype(str).eq(str(store_value))].copy()
    if sku_values:
        if "SKU" not in h.columns:
            return pd.DataFrame()
        h = h[h["SKU"].astype(str).isin(set(map(str, sku_values)))].copy()
    if h.empty:
        return pd.DataFrame()
    h["Week_Start"]=pd.to_datetime(h["Week_Start"], errors="coerce")
    h=h.dropna(subset=["Week_Start"]).copy()
    if h.empty:
        return pd.DataFrame()
    units_col="Units_Sold" if "Units_Sold" in h.columns else ("Weekly_Units" if "Weekly_Units" in h.columns else None)
    if units_col is None:
        return pd.DataFrame()
    h["Units"] = pd.to_numeric(h[units_col], errors="coerce").fillna(0.0)
    if "Revenue" in h.columns:
        h["Sales"] = pd.to_numeric(h["Revenue"], errors="coerce").fillna(0.0)
    elif "Actual_Unit_Price" in h.columns:
        h["Sales"] = h["Units"] * pd.to_numeric(h["Actual_Unit_Price"], errors="coerce").fillna(0.0)
    elif "Unit_Price" in h.columns:
        h["Sales"] = h["Units"] * pd.to_numeric(h["Unit_Price"], errors="coerce").fillna(0.0)
    else:
        h["Sales"] = 0.0
    if "Gross_Margin" in h.columns:
        h["Gross_Margin"] = pd.to_numeric(h["Gross_Margin"], errors="coerce").fillna(0.0)
    elif "Gross_Margin_Pct" in h.columns:
        h["Gross_Margin"] = h["Sales"] * pd.to_numeric(h["Gross_Margin_Pct"], errors="coerce").fillna(0.0)
    elif "Unit_Cost" in h.columns:
        h["Gross_Margin"] = h["Sales"] - h["Units"] * pd.to_numeric(h["Unit_Cost"], errors="coerce").fillna(0.0)
    else:
        h["Gross_Margin"] = 0.0
    # Defensive de-duplication: one row per Store/SKU/week, then aggregate category.
    group_keys=[c for c in ["Store","SKU","Week_Start"] if c in h.columns]
    if group_keys:
        h=h.groupby(group_keys, as_index=False).agg(Units=("Units","sum"), Sales=("Sales","sum"), Gross_Margin=("Gross_Margin","sum"))
    w=h.groupby("Week_Start", as_index=False).agg(Units=("Units","sum"), Sales=("Sales","sum"), Gross_Margin=("Gross_Margin","sum")).sort_values("Week_Start")
    w["Margin_Pct"]=np.where(w["Sales"]!=0, w["Gross_Margin"]/w["Sales"], np.nan)
    return w


def _growth_rate(cur, prev):
    cur=float(cur) if pd.notna(cur) else 0.0
    prev=float(prev) if pd.notna(prev) else 0.0
    return (cur/prev-1.0) if prev else np.nan


def _category_growth_metrics(weekly):
    if weekly is None or weekly.empty:
        return {}
    w=weekly.sort_values("Week_Start").copy()
    def sums(frame):
        return {
            "Sales":float(frame["Sales"].sum()),
            "Units":float(frame["Units"].sum()),
            "Gross_Margin":float(frame["Gross_Margin"].sum()),
        }
    latest1=w.tail(1); prev1=w.iloc[-2:-1] if len(w)>=2 else w.iloc[0:0]
    latest4=w.tail(4); prev4=w.iloc[-8:-4] if len(w)>=8 else w.iloc[0:0]
    latest4_s=sums(latest4); prev4_s=sums(prev4)
    latest_date=pd.Timestamp(w["Week_Start"].max())
    yoy_start=latest_date-pd.Timedelta(weeks=55)
    yoy_end=latest_date-pd.Timedelta(weeks=52)
    prior4=w[(w["Week_Start"]>=yoy_start)&(w["Week_Start"]<=yoy_end)]
    if len(prior4)>4:
        prior4=prior4.tail(4)
    cur1=sums(latest1); p1=sums(prev1); py4=sums(prior4)
    out={"Latest_Date":latest_date}
    for metric in ["Sales","Units","Gross_Margin"]:
        out[f"WoW_{metric}"]=_growth_rate(cur1[metric],p1[metric])
        out[f"MoM_{metric}"]=_growth_rate(latest4_s[metric],prev4_s[metric])
        out[f"YoY_{metric}"]=_growth_rate(latest4_s[metric],py4[metric])
        out[f"Recent4_{metric}"]=latest4_s[metric]
    out["Recent4_Margin_Pct"]=(latest4_s["Gross_Margin"]/latest4_s["Sales"]) if latest4_s["Sales"] else np.nan
    return out


def _category_period_snapshot(weekly, period_label):
    """Return category performance for a selectable operating window.

    Fixed windows compare against the same weeks one year earlier for YoY.
    YTD compares the latest year through the latest observed ISO week against
    the prior year through the same ISO week.
    """
    if weekly is None or weekly.empty:
        return {}
    w=weekly.sort_values("Week_Start").copy()
    w["Week_Start"]=pd.to_datetime(w["Week_Start"], errors="coerce")
    w=w.dropna(subset=["Week_Start"]).copy()
    if w.empty:
        return {}

    def _sums(frame):
        return {
            "Sales":float(pd.to_numeric(frame["Sales"],errors="coerce").fillna(0).sum()),
            "Units":float(pd.to_numeric(frame["Units"],errors="coerce").fillna(0).sum()),
            "Gross_Margin":float(pd.to_numeric(frame["Gross_Margin"],errors="coerce").fillna(0).sum()),
        }

    latest_date=pd.Timestamp(w["Week_Start"].max())
    label=str(period_label)

    if label=="YTD":
        latest_year=int(latest_date.year)
        latest_iso_week=int(latest_date.isocalendar().week)
        iso_weeks=w["Week_Start"].dt.isocalendar().week.astype(int)
        years=w["Week_Start"].dt.year.astype(int)
        cur=w[(years==latest_year)&(iso_weeks<=latest_iso_week)].copy()
        prev=w[(years==latest_year-1)&(iso_weeks<=latest_iso_week)].copy()
        display_label="YTD"
    else:
        weeks_map={"1W":1,"4W":4,"13W":13,"26W":26,"52W":52}
        n=int(weeks_map.get(label,4))
        cur=w.tail(n).copy()
        cur_dates=set((cur["Week_Start"]-pd.Timedelta(weeks=52)).dt.normalize().tolist())
        prev=w[w["Week_Start"].dt.normalize().isin(cur_dates)].copy()
        # Range fallback for datasets whose weekly dates moved by a few days.
        if len(prev)<max(1, min(n, len(cur))//2) and not cur.empty:
            py_end=pd.Timestamp(cur["Week_Start"].max())-pd.Timedelta(weeks=52)
            py_start=pd.Timestamp(cur["Week_Start"].min())-pd.Timedelta(weeks=52)-pd.Timedelta(days=3)
            prev=w[(w["Week_Start"]>=py_start)&(w["Week_Start"]<=py_end+pd.Timedelta(days=3))].tail(n).copy()
        display_label=label

    cs=_sums(cur); ps=_sums(prev)
    out={"Label":display_label,"Weeks":int(len(cur))}
    for metric in ["Sales","Units","Gross_Margin"]:
        out[metric]=cs[metric]
        out[f"YoY_{metric}"]=_growth_rate(cs[metric],ps[metric])
    out["Margin_Pct"]=(cs["Gross_Margin"]/cs["Sales"]) if cs["Sales"] else np.nan
    out["YoY_Margin_Pct"]=(
        out["Margin_Pct"] - (ps["Gross_Margin"]/ps["Sales"])
        if ps["Sales"] else np.nan
    )
    return out


def _category_year_table(weekly):
    if weekly is None or weekly.empty:
        return pd.DataFrame()
    w=weekly.copy().sort_values("Week_Start")
    w["Year"]=w["Week_Start"].dt.year.astype(int)
    years=sorted(w["Year"].dropna().unique())
    if not years:
        return pd.DataFrame()
    latest_year=max(years)
    latest_date=pd.Timestamp(w["Week_Start"].max())
    latest_iso_week=int(latest_date.isocalendar().week)
    rows=[]
    for year in years:
        yw=w[w["Year"]==year].copy()
        # Latest year is YTD. For its YoY, compare prior year through same ISO week.
        if year==latest_year:
            label=f"{year} YTD"
            comp_cur=yw[yw["Week_Start"].dt.isocalendar().week.astype(int)<=latest_iso_week]
            py=w[w["Year"]==year-1].copy()
            comp_prev=py[py["Week_Start"].dt.isocalendar().week.astype(int)<=latest_iso_week]
        else:
            label=str(year)
            comp_cur=yw
            comp_prev=w[w["Year"]==year-1].copy()
        sales=float(comp_cur["Sales"].sum()); units=float(comp_cur["Units"].sum()); gm=float(comp_cur["Gross_Margin"].sum())
        ps=float(comp_prev["Sales"].sum()); pu=float(comp_prev["Units"].sum()); pgm=float(comp_prev["Gross_Margin"].sum())
        rows.append({
            "Year":label,
            "Sales":sales,
            "Units":units,
            "Gross_Margin":gm,
            "Margin_Pct":(gm/sales if sales else np.nan),
            "YoY_Sales":_growth_rate(sales,ps),
            "YoY_Units":_growth_rate(units,pu),
            "YoY_Gross_Margin":_growth_rate(gm,pgm),
            "Weeks":int(comp_cur["Week_Start"].nunique()),
        })
    return pd.DataFrame(rows)


def _build_network_forecast(history_df, current_raw, category_value, horizon_weeks=13, backtest_weeks=8):
    if history_df is None or history_df.empty or current_raw is None or current_raw.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    cat=current_raw[current_raw["Category"].astype(str).eq(str(category_value))].copy() if "Category" in current_raw.columns else pd.DataFrame()
    if cat.empty or "Store" not in cat.columns or "SKU" not in cat.columns:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    summaries=[]; futures=[]; histories=[]
    for store_value, sg in cat.groupby("Store", sort=False):
        skus=tuple(sg["SKU"].astype(str).drop_duplicates().tolist())
        sm, _mm, fu, hi=_cached_forecast_foundation(history_df, str(store_value), str(category_value), skus, horizon_weeks=horizon_weeks, backtest_weeks=backtest_weeks)
        if not sm.empty:
            sm=sm.copy(); sm["Store"]=str(store_value); summaries.append(sm)
        if not fu.empty:
            fu=fu.copy(); fu["Store"]=str(store_value); futures.append(fu)
        if not hi.empty:
            hi=hi.copy(); hi["Store"]=str(store_value); histories.append(hi)
    if not summaries:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    s=pd.concat(summaries,ignore_index=True,sort=False)
    f=pd.concat(futures,ignore_index=True,sort=False) if futures else pd.DataFrame()
    h=pd.concat(histories,ignore_index=True,sort=False) if histories else pd.DataFrame()
    return s,f,h

# V5.9.73 — Excel serial date normalization.
# Some Supplier/JBP Master versions store Planogram Data date cells as raw Excel
# day numbers rather than datetime cells. pd.to_datetime(47000) is near 1970,
# leading to false "Expired" flags and suppression of commercial reallocations.
def _parse_planogram_excel_dates(values):
    """Parse timestamps/date text plus Excel 1900 date-system day serials safely.

    Missing dates stay missing. Unrecognised short integers are not guessed to be
    dates; serials within 1954–2119 are handled with Excel's 1899-12-30 origin.
    """
    series = pd.Series(values, copy=True)
    numeric = pd.to_numeric(series, errors="coerce")
    excel_serial = numeric.ge(20000) & numeric.le(80000)
    parsed = pd.to_datetime(series.where(~excel_serial), errors="coerce")
    if excel_serial.any():
        parsed.loc[excel_serial] = pd.to_datetime(
            numeric.loc[excel_serial], unit="D", origin="1899-12-30",
            errors="coerce")
    parsed.index = series.index
    return parsed

# CURRENT SNAPSHOT -------------------------------------------------
# V5.8.0: identify the active current upload itself so Manual can be reset
# whenever the Current source is newly loaded/replaced.
current_weekly_frames = []
if current_files:
    frames = []
    load_errors = []
    for uploaded in current_files:
        try:
            if uploaded.name.lower().endswith(".csv"):
                part = _read_upload(uploaded, preferred_sheets=["Planogram Data"])
                _wk = None
            else:
                part, _wk = _read_current_workbook_bytes(uploaded.getvalue(), uploaded.name)
            part = part.copy()
            _required_input = ["Store", "Category", "SKU", "Weekly_Units", "Unit_Price", "Unit_Cost"]
            _absent = [col for col in _required_input if col not in part.columns]
            if _absent:
                raise ValueError("Planogram Data must contain: " + ", ".join(_absent))
            part = part.dropna(subset=["Store", "Category", "SKU"], how="any")
            if part.empty:
                raise ValueError("Planogram Data has no valid Store / Category / SKU rows")
            part["Source_File"] = uploaded.name
            frames.append(part)
            # Current weekly series is parsed from the same cached workbook open.
            if _wk is not None:
                _wk = _wk.copy()
                _wk["Source_File"] = uploaded.name
                current_weekly_frames.append(_wk)
        except Exception as exc:
            load_errors.append(f"{uploaded.name}: {exc}")

    if load_errors:
        st.sidebar.error("Some current-data files could not be read:\n" + "\n".join(load_errors))
    if not frames:
        st.error("None of the current-data files could be loaded.")
        st.stop()

    raw = pd.concat(frames, ignore_index=True, sort=False)
    # Normalize before expiry and inbound-planning guardrails are calculated.
    for _date_field in ("Best_Before_Date", "ETA_Date", "Launch_Date"):
        if _date_field in raw.columns:
            raw[_date_field] = _parse_planogram_excel_dates(raw[_date_field])
    dup_count = int(raw.duplicated(subset=["Store","Category","SKU"], keep=False).sum())
    if dup_count:
        raw = raw.sort_index().drop_duplicates(subset=["Store","Category","SKU"], keep="last").reset_index(drop=True)
        st.sidebar.warning(
            f"{dup_count} overlapping current rows were detected. Current planogram keeps one row per Store / Category / SKU."
        )
    st.sidebar.success(f"Current: {len(frames)} file(s) · {len(raw):,} unique SKU rows")

    # Fingerprint content, not merely filename/size; replacements with equal
    # names/sizes must invalidate Manual/JBP state and derived calculations.
    _current_upload_identity_parts = [
        f"{_f.name}|{hashlib.sha256(_f.getvalue()).hexdigest()[:16]}"
        for _f in current_files
    ]
    current_upload_identity = "UPLOAD|" + "||".join(_current_upload_identity_parts)
else:
    # Defensive guard; the earlier strict data gate should already have stopped.
    st.error("No explicit data source provided.")
    st.stop()

# HISTORICAL SALES -------------------------------------------------
history_raw = pd.DataFrame()
if historical_files:
    hist_frames = []
    hist_errors = []
    for uploaded in historical_files:
        try:
            part = _read_upload(uploaded, preferred_sheets=["Weekly Sales", "Sales History"])
            # Reject static SKU Planogram Data as genuine weekly history.
            if not {"Store","Category","SKU"}.issubset(part.columns) or not (
                ("Week_Start" in part.columns) or ("Week" in part.columns and "Year" in part.columns)
            ):
                raise ValueError("Not weekly historical sales data. Upload a file with Week_Start, Store, Category and SKU.")
            part["Source_File"] = uploaded.name
            hist_frames.append(part)
        except Exception as exc:
            hist_errors.append(f"{uploaded.name}: {exc}")
    if hist_errors:
        st.sidebar.error("Some historical files could not be read:\n" + "\n".join(hist_errors))
    if hist_frames:
        history_raw = pd.concat(hist_frames, ignore_index=True, sort=False)
        st.sidebar.success(f"History: {len(hist_frames)} file(s) · {len(history_raw):,} weekly rows (not added to shelves)")

# V5.8.1: Current workbooks may carry the current-year Weekly Sales sheet.
# Combine it with separately uploaded prior-year history for same-period YoY.
if current_weekly_frames:
    _current_weekly_raw = pd.concat(current_weekly_frames, ignore_index=True, sort=False)
    history_raw = pd.concat([history_raw, _current_weekly_raw], ignore_index=True, sort=False) if not history_raw.empty else _current_weekly_raw
    st.sidebar.caption(f"Current weekly series detected: {len(_current_weekly_raw):,} rows")

# Backward compatibility for old files
if "Current_Stock_Units" not in raw.columns and "Stock_Units" in raw.columns:
    raw["Current_Stock_Units"] = raw["Stock_Units"]

# V5.8.0 — optional inbound supply fields.
if "On_Order_Qty" not in raw.columns:
    raw["On_Order_Qty"] = 0
if "ETA_Date" not in raw.columns:
    raw["ETA_Date"] = pd.NaT

supplier_defaults_used = False
if "Supplier" not in raw.columns:
    raw["Supplier"] = raw["Brand"].astype(str) + " Supplier"
    supplier_defaults_used = True
if "Payment_Term_Days" not in raw.columns:
    raw["Payment_Term_Days"] = 30
    supplier_defaults_used = True

# V5.8.1 graceful data readiness: commercial calculations can still run when
# physical dimensions or strategic priority are absent. Placeholder dimensions
# keep legacy planogram code executable, but the UI clearly marks physical
# optimization as not ready so those shelf results should not be relied on.
physical_input_columns = ["Width_cm", "Depth_cm", "Height_cm"]
physical_data_available = all(c in raw.columns and pd.to_numeric(raw[c], errors="coerce").notna().any() for c in physical_input_columns)
if "Width_cm" not in raw.columns:
    raw["Width_cm"] = 10.0
if "Depth_cm" not in raw.columns:
    raw["Depth_cm"] = 1.0
if "Height_cm" not in raw.columns:
    raw["Height_cm"] = 1.0

strategic_data_available = "Strategic_Priority" in raw.columns and pd.to_numeric(raw.get("Strategic_Priority"), errors="coerce").notna().any()
if "Strategic_Priority" not in raw.columns:
    raw["Strategic_Priority"] = 0.5
else:
    raw["Strategic_Priority"] = pd.to_numeric(raw["Strategic_Priority"], errors="coerce").fillna(0.5)
if "Eye_Level_Eligible" not in raw.columns:
    raw["Eye_Level_Eligible"] = 0
else:
    raw["Eye_Level_Eligible"] = pd.to_numeric(raw["Eye_Level_Eligible"], errors="coerce").fillna(0)
for _dim, _fallback in [("Width_cm", 10.0), ("Depth_cm", 1.0), ("Height_cm", 1.0)]:
    raw[_dim] = pd.to_numeric(raw[_dim], errors="coerce").fillna(_fallback)

required_cols = [
    "Store","Category","SKU","Product","Brand",
    "Weekly_Units","Unit_Price","Gross_Margin_Pct","Unit_Cost",
    "Current_Stock_Units","Safety_Stock_Units","Lead_Time_Days","Target_Stock_Weeks","Best_Before_Date",
    "Current_Facings","Min_Facings","Max_Facings","Current_Shelf"
]
missing = [c for c in required_cols if c not in raw.columns]
if missing:
    st.error("Missing required current-data columns: " + ", ".join(missing))
    st.stop()

if supplier_defaults_used:
    st.sidebar.warning("Supplier/payment-term fields were missing. Defaults were used: 30 days and Brand-based supplier names.")

# Workspace selector was already rendered before the data upload gate so the
# Data Preparation Studio can run without any uploaded Excel file.

# Supplier Research remains computationally independent of store/category metrics.
# In STRICT EXCEL-ONLY mode, access also requires the user to upload a workbook
# before opening any workspace (the gate above).
if workspace == "Supplier Research":
    render_supplier_deep_research()
    st.stop()

store = st.sidebar.selectbox("Store", sorted(raw["Store"].dropna().astype(str).unique()), key="store_filter_v54")
category = st.sidebar.selectbox(
    "Category",
    sorted(raw.loc[raw["Store"].astype(str) == str(store), "Category"].dropna().astype(str).unique()),
    key=f"category_filter_v54_{store}"
)

# V5.9.38 — Always-visible lightweight Excel export.
# The old full planogram workbook is generated at the end of the Planogram
# workspace and cannot be rendered by workspaces that call st.stop().
_quick_export = raw.loc[
    raw["Store"].astype(str).eq(str(store))
    & raw["Category"].astype(str).eq(str(category))
].copy()
with st.sidebar:
    st.markdown("### Excel Downloads")
    st.download_button(
        "⬇ Current Store Data (.xlsx)",
        data=dataframe_to_xlsx_bytes(_quick_export, "Current Store Data"),
        file_name=f"{store}_{category}_current_data.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"v5938_quick_data_{store}_{category}", use_container_width=True,
        help="Available in EVERY workspace. Promo-specific and full Planogram exports are available in their own workspaces.",
    )

commercial_scope = "Selected Store"
if workspace == "Commercial Intelligence":
    commercial_scope = st.sidebar.radio(
        "Commercial scope",
        ["Selected Store", "All Stores / Network"],
        index=0,
        key="commercial_scope_v585",
        help="All Stores / Network aggregates commercial and stock planning by SKU across stores. It never changes the physical planogram.",
    )

# SHELF MASTER -----------------------------------------------------
st.sidebar.header("Shelf Setup")
fallback_shelf_width = st.sidebar.number_input("Fallback shelf width (cm)", 50, 500, 120, 10)
fallback_shelf_count = st.sidebar.number_input("Fallback number of shelves", 1, 10, 4, 1)
fallback_shelf_depth = st.sidebar.number_input("Fallback shelf depth (cm)", 10, 150, 45, 5)
fallback_shelf_height = st.sidebar.number_input("Fallback shelf height clearance (cm)", 10, 120, 30, 1)

shelf_master = pd.DataFrame()
if shelf_master_file is not None:
    try:
        shelf_master = _read_upload(shelf_master_file, preferred_sheets=["Shelf Master"])
        required_shelf_cols = ["Store","Category","Shelf","Width_cm","Depth_cm","Height_cm"]
        shelf_missing = [c for c in required_shelf_cols if c not in shelf_master.columns]
        if shelf_missing:
            st.sidebar.error("Shelf Master missing columns: " + ", ".join(shelf_missing))
            shelf_master = pd.DataFrame()
        else:
            for c in ["Shelf","Width_cm","Depth_cm","Height_cm"]:
                shelf_master[c] = pd.to_numeric(shelf_master[c], errors="coerce")
            shelf_master = shelf_master.dropna(subset=required_shelf_cols)
            shelf_master["Shelf"] = shelf_master["Shelf"].astype(int)
            shelf_master = shelf_master.drop_duplicates(["Store","Category","Shelf"], keep="last")
    except Exception as exc:
        st.sidebar.error(f"Shelf Master could not be read: {exc}")
        shelf_master = pd.DataFrame()

selected_shelf_master = pd.DataFrame()
if not shelf_master.empty:
    selected_shelf_master = shelf_master[
        (shelf_master["Store"].astype(str) == str(store)) &
        (shelf_master["Category"].astype(str) == str(category))
    ].copy()

shelf_master_active = not selected_shelf_master.empty
strict_dimension_validation = shelf_master_active

if shelf_master_active:
    shelf_count = int(selected_shelf_master["Shelf"].max())
    shelf_specs = {
        int(r["Shelf"]): {
            "width": float(r["Width_cm"]),
            "depth": float(r["Depth_cm"]),
            "height": float(r["Height_cm"]),
        }
        for _, r in selected_shelf_master.iterrows()
    }
    for s in range(1, shelf_count + 1):
        shelf_specs.setdefault(s, {
            "width": float(fallback_shelf_width),
            "depth": float(fallback_shelf_depth),
            "height": float(fallback_shelf_height),
        })
    st.sidebar.success(f"Shelf Master active · {shelf_count} shelves for selected store/category")
else:
    shelf_count = int(fallback_shelf_count)
    shelf_specs = {}
    st.sidebar.caption(
        "No Shelf Master loaded. Fallback dimensions apply to all shelves by default. "
        "Width/capacity is strict; fallback depth/height are advisory only."
    )

    use_individual_shelf_dimensions = st.sidebar.checkbox(
        "Use individual shelf dimensions",
        value=False,
        key=f"use_individual_dims_{store}_{category}",
        help="Off: the fallback width/depth/height above are applied immediately to every shelf. "
             "On: each shelf can be overridden separately."
    )

    if not use_individual_shelf_dimensions:
        # V5.8.0: fallback controls are authoritative and update every shelf immediately.
        for s in range(1, shelf_count + 1):
            shelf_specs[s] = {
                "width": float(fallback_shelf_width),
                "depth": float(fallback_shelf_depth),
                "height": float(fallback_shelf_height),
            }
    else:
        with st.sidebar.expander("Manual shelf dimensions", expanded=True):
            st.caption("Individual overrides are active. These values override the fallback controls above.")
            for s in range(1, shelf_count + 1):
                st.markdown(f"**Shelf {s}**")
                c1, c2, c3 = st.columns(3)
                with c1:
                    w = st.number_input(
                        f"S{s} W", 30, 500, int(fallback_shelf_width), 5,
                        key=f"individual_w_{store}_{category}_{s}",
                        label_visibility="visible"
                    )
                with c2:
                    d = st.number_input(
                        f"S{s} D", 10, 150, int(fallback_shelf_depth), 5,
                        key=f"individual_d_{store}_{category}_{s}",
                        label_visibility="visible"
                    )
                with c3:
                    h = st.number_input(
                        f"S{s} H", 10, 120, int(fallback_shelf_height), 1,
                        key=f"individual_h_{store}_{category}_{s}",
                        label_visibility="visible"
                    )
                shelf_specs[s] = {"width": float(w), "depth": float(d), "height": float(h)}

def shelf_width_for(shelf_no):
    return float(shelf_specs[int(shelf_no)]["width"])

def shelf_depth_for(shelf_no):
    return float(shelf_specs[int(shelf_no)]["depth"])

def shelf_height_for(shelf_no):
    return float(shelf_specs[int(shelf_no)]["height"])

shelf_width = max(v["width"] for v in shelf_specs.values())
shelf_depth = max(v["depth"] for v in shelf_specs.values())
shelf_height_clearance = max(v["height"] for v in shelf_specs.values())
total_capacity_cm = sum(v["width"] for v in shelf_specs.values())

with st.sidebar.expander("Active shelf dimensions"):
    for s in range(1, shelf_count + 1):
        spec = shelf_specs[s]
        st.write(f"Shelf {s}: {spec['width']:.0f}W × {spec['depth']:.0f}D × {spec['height']:.0f}H cm")

st.sidebar.header("Planogram Rules")
brand_blocking = st.sidebar.checkbox("Enable brand blocking", value=True)
eye_level_priority = st.sidebar.checkbox("Enable eye-level priority", value=True)
prefer_fuller_shelves = st.sidebar.checkbox("Prefer fuller shelves", value=True)

with st.sidebar.expander("Demand & Stock Planning", expanded=(workspace in ["Commercial Intelligence", "Range Review", "Product Lifecycle / NPD"])):
    forecast_method = st.selectbox(
        "Forecast Method",
        ["Weighted (4W/8W/13W)", "4W Average", "8W Average", "13W Average", "Current Snapshot"],
        index=0,
        key="ci_forecast_method_v581",
    )
    use_wow_growth = st.checkbox("Use WoW Growth", value=True, key="ci_use_wow_v581")
    use_yoy_growth = st.checkbox("Use YoY Growth", value=True, key="ci_use_yoy_v581")
    use_multiweek_trend = st.checkbox("Use 4W / 8W / 13W Trend", value=True, key="ci_use_multi_v581")
    growth_cap_pct = st.number_input("Growth Cap %", min_value=10, max_value=200, value=50, step=5, key="ci_growth_cap_v581")
    trend_influence_pct = st.slider("Trend Influence %", 0, 100, 25, 5, key="ci_trend_influence_v581")
    service_level_target = st.slider("Service Level Target %", 80, 99, 95, 1, key="ci_service_level_v581")
    inventory_forecast_level = st.selectbox(
        "Forecast Level for Inventory",
        ["P50 - Base", "P80 - Safer", "P95 - High Coverage"],
        index=0,
        key="ci_inventory_forecast_level_v597",
        help=(
            "V5.9.22 validation bridge. P50 is the base forecast. P80/P95 add more demand-risk coverage. "
            "The existing safety-stock policy still applies, so P50 is the recommended validation starting point."
        ),
    )
    safety_stock_method = st.selectbox("Safety Stock Method", ["Std. dev. based", "Scale current safety stock"], key="ci_safety_method_v581")
    planning_target_stock_weeks = st.number_input("Target Stock Weeks", min_value=0.5, max_value=12.0, value=4.0, step=0.5, key="ci_target_weeks_v581")
    planning_min_stock_weeks = st.number_input("Min Stock Weeks", min_value=0.0, max_value=8.0, value=2.0, step=0.5, key="ci_min_weeks_v581")
    planning_max_stock_weeks = st.number_input("Max Stock Weeks", min_value=1.0, max_value=20.0, value=8.0, step=0.5, key="ci_max_weeks_v581")
    st.caption("Lead-time buffer: at least 1.0 week is added automatically to Min / Target / Max stock policies and the Reorder Point.")
    use_inbound_planning = st.checkbox("Use Inbound / ETA", value=True, key="ci_use_inbound_v581")
    protect_from_oos = st.checkbox("Protect from OOS", value=True, key="ci_protect_oos_v581")
    enable_promo_opportunity = st.checkbox("Calculate Promo Opportunity", value=True, key="ci_promo_v581")

st.sidebar.header("Optimization Goal")
optimization_goal = st.sidebar.selectbox(
    "Goal",
    ["Balanced Full Shelf", "Profitability First", "Full Shelf"],
    index=0,
    help=(
        "Balanced Full Shelf first allocates commercially productive facings, then uses a smart-fill "
        "phase to approach the utilization target without ignoring stock, assortment or shelf-share limits."
    )
)
target_utilization_pct = st.sidebar.slider(
    "Target utilization (%)", 80, 100, 97, 1,
    help="Target utilization for the optimized plan. Physical pack widths can prevent an exact match."
)
max_sku_shelf_share_pct = st.sidebar.slider(
    "Max SKU share of one shelf (%)", 10, 60, 25, 5,
    help="Prevents one SKU from dominating a single shelf. The same SKU may be split across shelves."
)
min_incremental_margin_cm = st.sidebar.number_input(
    "Minimum incremental margin / cm (€)", 0.0, 25.0, 0.25, 0.05,
    help=(
        "Commercial allocation phase: an extra facing should generate at least this estimated weekly "
        "incremental gross margin per added shelf cm. Balanced/Full Shelf may relax this threshold only "
        "during smart fill to reach the utilization target."
    )
)
protect_low_stock = st.sidebar.checkbox(
    "Protect low-stock SKUs from extra facings", value=True,
    help="Below-safety-stock SKUs keep their minimum required presence but are deprioritized for extra facings."
)
minimum_active_facing = st.sidebar.checkbox(
    "Keep at least 1 facing for every active fitting SKU", value=True,
    help="Protects assortment breadth for active SKUs that physically fit the fixture."
)

hard_fill_enabled = st.sidebar.checkbox(
    "Enable controlled hard fill", value=True,
    help=(
        "If shelves are still below target after normal optimization, allow controlled extra facings "
        "beyond Preferred Max Facings so shelves can reach the target utilization."
    )
)
hard_fill_extra_facings = st.sidebar.slider(
    "Hard max extra facings per SKU", 0, 6, 3, 1,
    help="Emergency upper limit = Excel Max_Facings + this value."
)
hard_fill_max_sku_share_pct = st.sidebar.slider(
    "Emergency max SKU shelf share (%)", 25, 80, 60, 5,
    help=(
        "Only used during controlled hard fill. A higher value is necessary when a shelf has only "
        "two or three SKUs; otherwise the optimizer can be mathematically unable to reach 95%+ fill."
    )
)
minimum_shelf_utilization_pct = st.sidebar.slider(
    "Minimum utilization per shelf (%)", 85, 100, 95, 1,
    help="Each shelf is individually targeted to reach at least this utilization where pack widths allow."
)

st.sidebar.header("Merchandising Guardrails")
prefer_single_shelf_sku = st.sidebar.checkbox(
    "Prefer single-shelf SKU", value=True,
    help=(
        "Keep all facings of a SKU on one shelf whenever physically feasible. "
        "A second shelf is opened only when needed for capacity, utilization or commercial value."
    )
)
max_shelves_per_sku = st.sidebar.slider(
    "Max shelves per SKU", 1, 3, 2, 1,
    help="Hard limit on how many different shelves one SKU may occupy in the optimized plan."
)
strong_brand_blocking = st.sidebar.checkbox(
    "Strong brand blocking", value=True,
    help="Prefer shelves already containing the same brand, while keeping capacity and utilization constraints hard."
)

st.sidebar.header("Recommendation Weights")
sales_weight = st.sidebar.slider("Sales productivity", 0.0, 1.0, 0.35, 0.05)
margin_weight = st.sidebar.slider("Margin productivity", 0.0, 1.0, 0.30, 0.05)
oos_weight = st.sidebar.slider("OOS / reorder pressure", 0.0, 1.0, 0.15, 0.05)
stock_weight = st.sidebar.slider("Stock support", 0.0, 1.0, 0.10, 0.05)
strategic_weight = st.sidebar.slider("Strategic priority", 0.0, 1.0, 0.10, 0.05)
weight_sum = sales_weight + margin_weight + oos_weight + stock_weight + strategic_weight
if weight_sum <= 0:
    st.error("At least one recommendation weight must be greater than zero.")
    st.stop()

scenario = st.sidebar.selectbox("Scenario", ["Conservative", "Base", "Aggressive"])
elasticity = {"Conservative":0.035, "Base":0.065, "Aggressive":0.10}[scenario]

st.sidebar.header("Manual Simulation Assumptions")
shelf_position_penalty = st.sidebar.slider(
    "Shelf distance effect per level", 0.00, 0.10, 0.04, 0.01,
    help="Planning assumption. Each shelf level farther from eye-level reduces relative sales potential by this percentage."
)

# =========================================================
# PREPARE DATA
# =========================================================
df = raw[(raw["Store"] == store) & (raw["Category"] == category)].copy()
if df.empty:
    st.warning("No data for selected store/category.")
    st.stop()

numeric_cols = [
    "Width_cm","Depth_cm","Height_cm","Weekly_Units","Unit_Price","Gross_Margin_Pct","Unit_Cost","Payment_Term_Days",
    "Current_Stock_Units","Safety_Stock_Units","Lead_Time_Days","Target_Stock_Weeks",
    "Current_Facings","Min_Facings","Max_Facings","Strategic_Priority","Eye_Level_Eligible","Current_Shelf"
]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")
if df[numeric_cols].isna().any().any():
    st.error("Some numeric fields contain invalid or missing values.")
    st.stop()

df["On_Order_Qty"] = pd.to_numeric(df["On_Order_Qty"], errors="coerce").fillna(0).clip(lower=0)
df["ETA_Date"] = pd.to_datetime(df["ETA_Date"], errors="coerce")

# V5.9.22 — Launch_Date is optional. If absent, Lifecycle/NPD uses First Observed Week.
if "Launch_Date" in df.columns:
    df["Launch_Date"] = pd.to_datetime(df["Launch_Date"], errors="coerce")

# V5.8.0: Excel Max_Facings is the preferred commercial maximum.
# Controlled hard fill may use a higher executable ceiling.
df["Hard_Max_Facings"] = (
    df["Max_Facings"].astype(int) + int(hard_fill_extra_facings)
).clip(lower=df["Max_Facings"].astype(int))

# Optional historical enrichment: history informs demand, but never creates physical shelf duplicates.
# V5.8.1 adds WoW, 4W/8W/13W momentum, same-period YoY and history coverage.
_hist_default_cols = {
    "Historical_Recent_8W_Units": np.nan,
    "Historical_2025_Comparable_Units": np.nan,
    "Historical_Promo_Uplift_Pct": np.nan,
    "WoW_Growth": np.nan,
    "Growth_4W": np.nan,
    "Growth_8W": np.nan,
    "Growth_13W": np.nan,
    "YoY_Units_Growth": np.nan,
    "YoY_Revenue_Growth": np.nan,
    "Avg_4W_Units": np.nan,
    "Avg_8W_Units": np.nan,
    "Avg_13W_Units": np.nan,
    "Demand_Volatility_13W": np.nan,
    "History_Current_Weeks": 0,
    "History_Prior_Weeks": 0,
    "History_Coverage": "Missing",
}
# Add historical placeholders in one block to reduce DataFrame fragmentation on large datasets.
_hist_defaults_frame = pd.DataFrame(
    {k: [v] * len(df) for k, v in _hist_default_cols.items()},
    index=df.index,
)
df = pd.concat([df, _hist_defaults_frame], axis=1)

if not history_raw.empty and {"Store","Category","SKU"}.issubset(history_raw.columns):
    metric_df = _cached_history_metrics(
        history_raw, str(store), str(category), tuple(df["SKU"].astype(str).tolist())
    )
    if not metric_df.empty:
        _mapped_metrics = metric_df.reindex(df["SKU"].astype(str).values).reset_index(drop=True)
        _mapped_metrics.index = df.index
        for _c in _mapped_metrics.columns:
            df[_c] = _mapped_metrics[_c]

    use_history_runrate = st.sidebar.checkbox(
        "Use historical recent 8W average as Weekly Units",
        value=False,
        help="Optional legacy switch. Commercial Intelligence calculates its own baseline demand independently.",
        key="legacy_history_runrate_v581",
    )
    if use_history_runrate:
        df["Weekly_Units"] = df["Historical_Recent_8W_Units"].where(df["Historical_Recent_8W_Units"].notna(), df["Weekly_Units"])

df["Best_Before_Date"] = pd.to_datetime(df["Best_Before_Date"], errors="coerce")
df["Current_Shelf"] = df["Current_Shelf"].astype(int).clip(lower=1, upper=int(shelf_count))

def raw_dimension_fits_on_shelf(row, shelf_no):
    """Advisory depth/height comparison using the configured dimensions."""
    shelf_no = int(shelf_no)
    return (
        float(row["Depth_cm"]) <= shelf_depth_for(shelf_no)
        and float(row["Height_cm"]) <= shelf_height_for(shelf_no)
    )

def fits_on_shelf(row, shelf_no):
    """
    V5.8.0:
    - Shelf width/capacity is always enforced by placement/capacity logic.
    - Depth/height are strict only when a real Shelf Master is loaded.
    - Without Shelf Master, fallback depth/height are advisory and do not
      invalidate Current/Manual or remove an active SKU from optimization.
    """
    if not strict_dimension_validation:
        return True
    return raw_dimension_fits_on_shelf(row, shelf_no)

# Keep the advisory diagnostics visible in the data model.
df["Current_Depth_Fits_Advisory"] = df.apply(
    lambda r: float(r["Depth_cm"]) <= shelf_depth_for(int(r["Current_Shelf"])), axis=1
)
df["Current_Height_Fits_Advisory"] = df.apply(
    lambda r: float(r["Height_cm"]) <= shelf_height_for(int(r["Current_Shelf"])), axis=1
)
df["Current_Dimension_Warning"] = ~(
    df["Current_Depth_Fits_Advisory"] & df["Current_Height_Fits_Advisory"]
)

# Strict executable fit only applies when Shelf Master is active.
df["Current_Depth_Fits"] = np.where(
    strict_dimension_validation,
    df["Current_Depth_Fits_Advisory"],
    True
)
df["Current_Height_Fits"] = np.where(
    strict_dimension_validation,
    df["Current_Height_Fits_Advisory"],
    True
)
df["Current_Physically_Fits"] = df["Current_Depth_Fits"] & df["Current_Height_Fits"]
df["Physically_Fits"] = df.apply(
    lambda r: any(fits_on_shelf(r, s) for s in range(1, int(shelf_count) + 1)),
    axis=1
)

df["Current_Space_cm"] = df["Width_cm"] * df["Current_Facings"]
df["Weekly_Revenue"] = df["Weekly_Units"] * df["Unit_Price"]
df["Weekly_Margin"] = df["Weekly_Revenue"] * df["Gross_Margin_Pct"]
df["Sales_per_cm"] = df["Weekly_Units"] / df["Current_Space_cm"].replace(0, np.nan)
df["Margin_per_cm"] = df["Weekly_Margin"] / df["Current_Space_cm"].replace(0, np.nan)

# =========================================================
# COMMERCIAL INTELLIGENCE / DEMAND FORECAST — V5.8.1
# =========================================================
growth_cap = max(float(growth_cap_pct) / 100.0, 0.01)
trend_influence = float(trend_influence_pct) / 100.0

# Baseline demand: use the selected historical window where available and
# fall back to the current snapshot for SKUs without weekly history.
def _weighted_baseline(row):
    vals = []
    weights = []
    for col, w in [("Avg_4W_Units", 0.40), ("Avg_8W_Units", 0.35), ("Avg_13W_Units", 0.25)]:
        v = row.get(col, np.nan)
        if pd.notna(v):
            vals.append(float(v)); weights.append(w)
    if vals and sum(weights) > 0:
        return float(np.average(vals, weights=weights))
    return float(row["Weekly_Units"])

if forecast_method == "4W Average":
    df["Baseline_Weekly_Demand"] = df["Avg_4W_Units"].where(df["Avg_4W_Units"].notna(), df["Weekly_Units"])
elif forecast_method == "8W Average":
    df["Baseline_Weekly_Demand"] = df["Avg_8W_Units"].where(df["Avg_8W_Units"].notna(), df["Weekly_Units"])
elif forecast_method == "13W Average":
    df["Baseline_Weekly_Demand"] = df["Avg_13W_Units"].where(df["Avg_13W_Units"].notna(), df["Weekly_Units"])
elif forecast_method == "Current Snapshot":
    df["Baseline_Weekly_Demand"] = df["Weekly_Units"].astype(float)
else:
    df["Baseline_Weekly_Demand"] = df.apply(_weighted_baseline, axis=1)

def _composite_growth(row):
    parts = []
    if use_wow_growth and pd.notna(row.get("WoW_Growth", np.nan)):
        parts.append((float(row["WoW_Growth"]), 0.10))
    if use_multiweek_trend:
        for col, w in [("Growth_4W", 0.25), ("Growth_8W", 0.20), ("Growth_13W", 0.20)]:
            if pd.notna(row.get(col, np.nan)):
                parts.append((float(row[col]), w))
    if use_yoy_growth and pd.notna(row.get("YoY_Units_Growth", np.nan)):
        parts.append((float(row["YoY_Units_Growth"]), 0.25))
    if not parts:
        return 0.0
    num = sum(np.clip(v, -growth_cap, growth_cap) * w for v, w in parts)
    den = sum(w for _, w in parts)
    return float(np.clip(num / den, -growth_cap, growth_cap)) if den else 0.0

df["Composite_Sales_Growth"] = df.apply(_composite_growth, axis=1)
df["Trend_Factor"] = (1.0 + df["Composite_Sales_Growth"] * trend_influence).clip(lower=0.25, upper=2.0)
df["Expected_Weekly_Demand"] = (df["Baseline_Weekly_Demand"] * df["Trend_Factor"]).clip(lower=0)
df["Expected_Daily_Demand"] = df["Expected_Weekly_Demand"] / 7.0
df["Historical_Trend_Score"] = (50.0 + 50.0 * (df["Composite_Sales_Growth"] / growth_cap)).clip(0, 100)
df.loc[df["History_Coverage"].eq("Missing"), "Historical_Trend_Score"] = 50.0

df["Expected_Revenue"] = df["Expected_Weekly_Demand"] * df["Unit_Price"]
df["Expected_Gross_Margin"] = df["Expected_Revenue"] * df["Gross_Margin_Pct"]
df["Expected_Revenue_Change_Pct"] = (df["Expected_Revenue"] / df["Weekly_Revenue"].replace(0, np.nan) - 1.0)
df["Expected_Margin_Change_Pct"] = (df["Expected_Gross_Margin"] / df["Weekly_Margin"].replace(0, np.nan) - 1.0)

# Dynamic stock policy scales with expected demand. This directly addresses the
# case where rising sales require higher safety/min/max/reorder levels.
_service_z = NormalDist().inv_cdf(float(service_level_target) / 100.0)
_scaled_safety = df["Safety_Stock_Units"] * (df["Expected_Weekly_Demand"] / df["Weekly_Units"].replace(0, np.nan)).fillna(1.0)
_vol_safety = _service_z * df["Demand_Volatility_13W"].fillna(0) * np.sqrt(df["Lead_Time_Days"].clip(lower=1) / 7.0)
if safety_stock_method == "Std. dev. based":
    df["Dynamic_Safety_Stock"] = np.maximum(_scaled_safety, _vol_safety)
else:
    df["Dynamic_Safety_Stock"] = _scaled_safety

# V5.8.3: replenishment planning always carries at least one full week of lead-time demand.
# This prevents short supplier lead times (e.g. 4-6 days) from understating the stock policy.
df["Planning_Lead_Time_Weeks"] = np.maximum(1.0, df["Lead_Time_Days"].clip(lower=0) / 7.0)
df["Lead_Time_Demand"] = df["Expected_Weekly_Demand"] * df["Planning_Lead_Time_Weeks"]

# Reorder point protects demand during the planning lead time plus safety stock.
df["Dynamic_Reorder_Point"] = df["Lead_Time_Demand"] + df["Dynamic_Safety_Stock"]

# Min / Target / Max policies include the lead-time cover as an additional buffer.
# Example: 4 target weeks + 1 planning lead-time week = 5 weeks of expected demand, plus safety stock.
df["Dynamic_Min_Stock"] = (
    df["Expected_Weekly_Demand"] * (float(planning_min_stock_weeks) + df["Planning_Lead_Time_Weeks"])
    + df["Dynamic_Safety_Stock"]
)
df["Dynamic_Target_Stock"] = (
    df["Expected_Weekly_Demand"] * (float(planning_target_stock_weeks) + df["Planning_Lead_Time_Weeks"])
    + df["Dynamic_Safety_Stock"]
)
df["Dynamic_Max_Stock"] = (
    df["Expected_Weekly_Demand"] * (float(planning_max_stock_weeks) + df["Planning_Lead_Time_Weeks"])
    + df["Dynamic_Safety_Stock"]
)
# Guard against user settings where target/max weeks are entered out of sequence.
df["Dynamic_Min_Stock"] = np.maximum(df["Dynamic_Min_Stock"], df["Dynamic_Reorder_Point"])
df["Dynamic_Target_Stock"] = np.maximum(df["Dynamic_Target_Stock"], df["Dynamic_Min_Stock"])
df["Dynamic_Max_Stock"] = np.maximum(df["Dynamic_Max_Stock"], df["Dynamic_Target_Stock"])

today = pd.Timestamp(date.today())
_ci_has_inbound = (df["On_Order_Qty"] > 0) & df["ETA_Date"].notna() & bool(use_inbound_planning)
_ci_days_eta = (df["ETA_Date"] - today).dt.days.clip(lower=0)
df["CI_Days_To_ETA"] = np.where(_ci_has_inbound, _ci_days_eta, np.nan)
df["CI_Expected_Units_Until_ETA"] = np.where(_ci_has_inbound, df["Expected_Daily_Demand"] * _ci_days_eta.fillna(0), 0.0)
df["CI_Projected_Stock_Before_ETA"] = df["Current_Stock_Units"] - df["CI_Expected_Units_Until_ETA"]
df["CI_Projected_Stock_After_ETA"] = np.where(_ci_has_inbound, df["CI_Projected_Stock_Before_ETA"] + df["On_Order_Qty"], df["Current_Stock_Units"])
df["CI_Projected_Stock_Cover_Weeks"] = df["CI_Projected_Stock_After_ETA"].clip(lower=0) / df["Expected_Weekly_Demand"].replace(0, np.nan)
# Positive gap is a planning signal. It does NOT automatically mean an order should be placed now.
df["Stock_Gap_to_Target"] = (df["Dynamic_Target_Stock"] - df["CI_Projected_Stock_After_ETA"]).clip(lower=0)
df["Excess_Above_Max"] = (df["CI_Projected_Stock_After_ETA"] - df["Dynamic_Max_Stock"]).clip(lower=0)

# Replenishment trigger: place an order only when the projected supply position is at/below the dynamic reorder point.
# If stock is below target but still above reorder point, the action is Monitor and Recommended Order remains zero.
df["Order_Now_Flag"] = df["CI_Projected_Stock_After_ETA"] <= df["Dynamic_Reorder_Point"]
df["Recommended_Order_Qty"] = np.where(
    df["Order_Now_Flag"],
    np.ceil(df["Stock_Gap_to_Target"]),
    0.0,
)
df["Recommended_Order_Qty"] = pd.to_numeric(df["Recommended_Order_Qty"], errors="coerce").fillna(0).clip(lower=0)

df["Inventory_Support_Score"] = (100.0 * df["CI_Projected_Stock_After_ETA"].clip(lower=0) / df["Dynamic_Target_Stock"].replace(0, np.nan)).clip(0, 100).fillna(50)
df["OOS_Pressure_Score"] = (100.0 * df["Dynamic_Reorder_Point"] / df["CI_Projected_Stock_After_ETA"].clip(lower=1)).clip(0, 100).fillna(0)

def _supply_action(row):
    has_inbound = bool(row.get("On_Order_Qty", 0) > 0 and pd.notna(row.get("CI_Days_To_ETA", np.nan)))
    if bool(protect_from_oos) and has_inbound and row["CI_Projected_Stock_Before_ETA"] < 0:
        return "Urgent — OOS Before ETA"
    if row["CI_Projected_Stock_After_ETA"] > row["Dynamic_Max_Stock"]:
        return "Excess — Reduce / Delay Order"
    if row["Current_Stock_Units"] <= row["Dynamic_Reorder_Point"] and has_inbound and row["CI_Projected_Stock_After_ETA"] > row["Dynamic_Reorder_Point"]:
        return "Inbound Covered"
    if row["CI_Projected_Stock_After_ETA"] <= row["Dynamic_Reorder_Point"]:
        return "Order Now / Expedite"
    if row["CI_Projected_Stock_After_ETA"] < row["Dynamic_Target_Stock"]:
        return "Monitor — Below Target"
    return "Healthy"
df["Supply_Action"] = df.apply(_supply_action, axis=1)

# Promo opportunity is a commercial diagnostic, not an automatic markdown.
# Supply risk blocks promo recommendations when OOS protection is enabled.
def _ci_minmax(series):
    _s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if _s.notna().sum() == 0 or _s.max() == _s.min():
        return pd.Series(np.ones(len(_s)) * 0.5, index=_s.index)
    return ((_s - _s.min()) / (_s.max() - _s.min())).fillna(0.5)
_margin_headroom = _ci_minmax(df["Gross_Margin_Pct"]) * 100.0
_excess_ratio = ((df["CI_Projected_Stock_After_ETA"] - df["Dynamic_Target_Stock"]) / df["Dynamic_Target_Stock"].replace(0, np.nan)).clip(lower=0, upper=1).fillna(0)
_negative_trend = (-df["Composite_Sales_Growth"] / growth_cap).clip(lower=0, upper=1)
_promo_uplift_score = (df["Historical_Promo_Uplift_Pct"].fillna(0.25) / 0.50).clip(lower=0, upper=1) * 100.0
_expiry_pressure = df["Expiry_Risk"] if "Expiry_Risk" in df.columns else pd.Series("No Date", index=df.index)
# Expiry is calculated later; initialize to zero here and refresh after expiry calculation.
df["Promo_Opportunity_Score"] = (
    30.0 * _excess_ratio +
    20.0 * _negative_trend +
    0.20 * _margin_headroom +
    0.20 * _promo_uplift_score
).clip(0, 100)

# =========================================================
# INVENTORY CALCULATIONS
# =========================================================
df["Avg_Daily_Sales"] = df["Weekly_Units"] / 7.0
df["Stock_Cover_Weeks"] = df["Current_Stock_Units"] / df["Weekly_Units"].replace(0, np.nan)
df["Current_Stock_Value"] = df["Current_Stock_Units"] * df["Unit_Cost"]
df["Safety_Stock_Value"] = df["Safety_Stock_Units"] * df["Unit_Cost"]
df["Reorder_Point_Units"] = df["Avg_Daily_Sales"] * df["Lead_Time_Days"] + df["Safety_Stock_Units"]
df["Target_Stock_Units"] = df["Weekly_Units"] * df["Target_Stock_Weeks"]
df["Excess_Stock_Units"] = (df["Current_Stock_Units"] - df["Target_Stock_Units"]).clip(lower=0)
df["Excess_Stock_Value"] = df["Excess_Stock_Units"] * df["Unit_Cost"]
df["Below_Safety_Stock"] = df["Current_Stock_Units"] < df["Safety_Stock_Units"]
df["Below_Reorder_Point"] = df["Current_Stock_Units"] < df["Reorder_Point_Units"]

# V5.8.0 — confirmed inbound supply / ETA support
df["Has_Confirmed_Inbound"] = (df["On_Order_Qty"] > 0) & df["ETA_Date"].notna()
df["Days_To_ETA"] = np.where(
    df["Has_Confirmed_Inbound"],
    (df["ETA_Date"] - today).dt.days,
    np.nan
)
df["Planning_Days_To_ETA"] = pd.to_numeric(df["Days_To_ETA"], errors="coerce").clip(lower=0)

df["Expected_Units_Until_ETA"] = np.where(
    df["Has_Confirmed_Inbound"],
    df["Avg_Daily_Sales"] * df["Planning_Days_To_ETA"],
    0.0
)
df["Projected_Stock_Before_ETA"] = (
    df["Current_Stock_Units"] - df["Expected_Units_Until_ETA"]
)
df["Projected_Stock_After_ETA"] = np.where(
    df["Has_Confirmed_Inbound"],
    df["Projected_Stock_Before_ETA"] + df["On_Order_Qty"],
    df["Current_Stock_Units"]
)
df["Projected_Stock_After_ETA"] = pd.to_numeric(
    df["Projected_Stock_After_ETA"], errors="coerce"
).fillna(df["Current_Stock_Units"])

df["Projected_Stock_Cover_Weeks"] = (
    df["Projected_Stock_After_ETA"].clip(lower=0)
    / df["Weekly_Units"].replace(0, np.nan)
)

df["Can_Bridge_To_ETA"] = (
    (~df["Has_Confirmed_Inbound"])
    | (df["Projected_Stock_Before_ETA"] >= 0)
)

df["Inbound_Timely"] = (
    df["Has_Confirmed_Inbound"]
    & (df["Planning_Days_To_ETA"] <= np.maximum(df["Lead_Time_Days"], 7))
)

df["Inbound_Supports_Growth"] = (
    df["Has_Confirmed_Inbound"]
    & df["Can_Bridge_To_ETA"]
    & df["Inbound_Timely"]
    & (df["Projected_Stock_After_ETA"] >= df["Reorder_Point_Units"])
)

df["Stock_Growth_Supported"] = (
    (~df["Below_Reorder_Point"])
    | df["Inbound_Supports_Growth"]
)

def inbound_status(row):
    if not bool(row["Has_Confirmed_Inbound"]):
        return "No Confirmed Inbound"
    if not bool(row["Can_Bridge_To_ETA"]):
        return "OOS Risk Before ETA"
    if not bool(row["Inbound_Timely"]):
        return "Inbound Too Late"
    if bool(row["Inbound_Supports_Growth"]):
        return "Inbound Supports Growth"
    return "Inbound Insufficient"

df["Inbound_Status"] = df.apply(inbound_status, axis=1)

df["Days_To_Expiry"] = (df["Best_Before_Date"] - today).dt.days
df["Weeks_To_Expiry"] = df["Days_To_Expiry"] / 7.0
sellable_before_expiry = (df["Weekly_Units"] * df["Weeks_To_Expiry"].clip(lower=0)).fillna(np.inf)
df["At_Risk_Expiry_Units"] = np.where(
    df["Best_Before_Date"].notna(),
    (df["Current_Stock_Units"] - sellable_before_expiry).clip(lower=0),
    0
)
df["At_Risk_Expiry_Value"] = df["At_Risk_Expiry_Units"] * df["Unit_Cost"]

def expiry_risk(row):
    if pd.isna(row["Best_Before_Date"]):
        return "No Date"
    if row["Days_To_Expiry"] < 0:
        return "Expired"
    if row["Days_To_Expiry"] <= 30:
        return "Critical"
    if row["Days_To_Expiry"] <= 60:
        return "High"
    if row["Days_To_Expiry"] <= 90:
        return "Watch"
    return "Normal"

df["Expiry_Risk"] = df.apply(expiry_risk, axis=1)

# Complete V5.8.1 promo opportunity with expiry pressure and supply guardrail.
_expiry_score_map = {"No Date": 0.0, "Normal": 0.0, "Watch": 40.0, "High": 70.0, "Critical": 100.0, "Expired": 100.0}
df["Promo_Opportunity_Score"] = (df["Promo_Opportunity_Score"] + 0.10 * df["Expiry_Risk"].map(_expiry_score_map).fillna(0)).clip(0, 100)
def _promo_label(row):
    if not bool(enable_promo_opportunity):
        return "Disabled"
    if bool(protect_from_oos) and row["Supply_Action"] in ["Urgent — OOS Before ETA", "Reorder / Expedite", "Reorder"]:
        return "Blocked — Supply Risk"
    if row["Promo_Opportunity_Score"] >= 70:
        return "High"
    if row["Promo_Opportunity_Score"] >= 50:
        return "Medium"
    return "Low"
df["Promo_Opportunity"] = df.apply(_promo_label, axis=1)

# V5.8.0 risk guardrails
# Active assortment means the SKU is currently ranged on shelf.
df["Active_Assortment"] = df["Current_Facings"].fillna(0).astype(int) > 0

# High/Critical/Expired products may retain required/current presence,
# but the optimizer must not create additional exposure above Current Facings.
df["Expiry_Increase_Blocked"] = df["Expiry_Risk"].isin(["Expired", "Critical", "High"])

# A graduated risk factor is also used in ranking/second-shelf decisions.
df["Expiry_Score_Factor"] = df["Expiry_Risk"].map({
    "Expired": 0.05,
    "Critical": 0.20,
    "High": 0.45,
    "Watch": 0.80,
    "Normal": 1.00,
    "No Date": 1.00,
}).fillna(1.00)

def inventory_status(row):
    if row["Expiry_Risk"] in ["Expired", "Critical"]:
        return "Expiry Risk"
    if row["Below_Safety_Stock"] and row["Inbound_Supports_Growth"]:
        return "Below Safety — Inbound Covered"
    if row["Below_Reorder_Point"] and row["Inbound_Supports_Growth"]:
        return "Reorder — Inbound Covered"
    if row["Has_Confirmed_Inbound"] and not row["Can_Bridge_To_ETA"]:
        return "OOS Risk Before ETA"
    if row["Below_Safety_Stock"]:
        return "Below Safety Stock"
    if row["Below_Reorder_Point"]:
        return "Reorder Required"
    if row["Excess_Stock_Units"] > 0:
        return "Excess Stock"
    return "Healthy"

df["Inventory_Status"] = df.apply(inventory_status, axis=1)

# =========================================================
# SUPPLIER / WORKING CAPITAL CALCULATIONS
# =========================================================
df["Days_To_Sell_Current_Stock"] = df["Stock_Cover_Weeks"] * 7.0
df["Cash_Gap_Days"] = df["Days_To_Sell_Current_Stock"] - df["Payment_Term_Days"]
df["Supplier_Funded_Days"] = (-df["Cash_Gap_Days"]).clip(lower=0)
df["Post_Payment_Exposure_Days"] = df["Cash_Gap_Days"].clip(lower=0)

df["Daily_Gross_Margin"] = df["Weekly_Margin"] / 7.0
df["Gross_Margin_Payback_Days"] = df["Current_Stock_Value"] / df["Daily_Gross_Margin"].replace(0, np.nan)
df["Required_Term_For_Margin_Payback"] = np.ceil(df["Gross_Margin_Payback_Days"])
df["Margin_Payback_Term_Gap"] = df["Payment_Term_Days"] - df["Gross_Margin_Payback_Days"]

df["Annualized_Gross_Margin"] = df["Weekly_Margin"] * 52.0
df["GMROII_Proxy"] = df["Annualized_Gross_Margin"] / df["Current_Stock_Value"].replace(0, np.nan)

def supplier_term_status(row):
    gap = row["Cash_Gap_Days"]
    if pd.isna(gap):
        return "Unknown"
    if gap <= -14:
        return "Strong Supplier Funding"
    if gap <= 0:
        return "Terms Cover Sell-Through"
    if gap <= 14:
        return "Short Cash Exposure"
    return "Working Capital Pressure"

df["Supplier_Term_Status"] = df.apply(supplier_term_status, axis=1)

# Inventory-aware scores — use projected stock when confirmed inbound exists.
reorder_den = df["Reorder_Point_Units"].replace(0, np.nan)
df["Planning_Stock_Units"] = np.where(
    df["Has_Confirmed_Inbound"],
    df["Projected_Stock_After_ETA"].clip(lower=0),
    df["Current_Stock_Units"]
)
df["OOS_Risk"] = (
    df["Reorder_Point_Units"] / df["Planning_Stock_Units"].replace(0, np.nan)
).replace([np.inf], 3).clip(upper=3).fillna(0)
df["Stock_Availability"] = (
    df["Planning_Stock_Units"] / reorder_den
).clip(lower=0, upper=2).fillna(1) / 2

def minmax(series):
    s = series.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0)
    if s.max() == s.min():
        return pd.Series(np.ones(len(s)) * 0.5, index=s.index)
    return (s - s.min()) / (s.max() - s.min())

df["Sales_Score"] = minmax(df["Sales_per_cm"])
df["Margin_Score"] = minmax(df["Margin_per_cm"])
df["OOS_Score"] = minmax(df["OOS_Risk"])
df["Stock_Score"] = minmax(df["Stock_Availability"])
df["Strategic_Score"] = minmax(df["Strategic_Priority"])

df["Recommendation_Score"] = (
    sales_weight * df["Sales_Score"] +
    margin_weight * df["Margin_Score"] +
    oos_weight * df["OOS_Score"] +
    stock_weight * df["Stock_Score"] +
    strategic_weight * df["Strategic_Score"]
) / weight_sum

# Penalize only unsupported shortages.
unsupported_reorder = df["Below_Reorder_Point"] & (~df["Stock_Growth_Supported"])
unsupported_safety = df["Below_Safety_Stock"] & (~df["Stock_Growth_Supported"])
df.loc[unsupported_reorder, "Recommendation_Score"] *= 0.85
df.loc[unsupported_safety, "Recommendation_Score"] *= 0.70
df["Recommendation_Score"] = df["Recommendation_Score"] * df["Expiry_Score_Factor"]
df.loc[~df["Physically_Fits"], "Recommendation_Score"] = 0

# =========================================================
# FACING OPTIMIZATION — V5.8.0 BALANCED FULL SHELF
# =========================================================
def total_used_space(frame, facing_col):
    return float((frame["Width_cm"] * frame[facing_col]).sum())

# Start from business minimums. Optionally protect at least one facing
# for every active SKU that physically fits the fixture.
base_min_facings = df["Min_Facings"].astype(int).clip(lower=0)
if minimum_active_facing:
    base_min_facings = np.maximum(base_min_facings, 1)

df["Suggested_Facings"] = np.where(
    df["Physically_Fits"],
    np.minimum(base_min_facings, df["Max_Facings"].astype(int)),
    0
).astype(int)

target_utilization = float(target_utilization_pct) / 100.0
target_total_space = float(total_capacity_cm) * target_utilization
max_sku_shelf_share = float(max_sku_shelf_share_pct) / 100.0

# One additional facing is simulated with the same scenario elasticity used later
# in the commercial simulation. Diminishing returns are applied as facings rise.
def candidate_metrics(frame):
    c = frame.copy()
    c["Diminishing_Factor"] = 1 / (1 + 0.30 * c["Suggested_Facings"].astype(float))
    c["Estimated_Incremental_Margin"] = (
        c["Weekly_Margin"] * float(elasticity) * c["Diminishing_Factor"]
    )
    c["Incremental_Margin_per_cm"] = (
        c["Estimated_Incremental_Margin"] / c["Width_cm"].replace(0, np.nan)
    ).fillna(0)

    # Assortment/diversity penalty: as a SKU consumes more of the total fixture,
    # additional facings become gradually less attractive.
    c["Fixture_Share"] = (
        c["Width_cm"] * c["Suggested_Facings"] / max(float(total_capacity_cm), 1.0)
    )
    c["Diversity_Factor"] = (1.0 - (c["Fixture_Share"] / 0.35)).clip(lower=0.20, upper=1.0)

    c["Smart_Fill_Value"] = (
        c["Recommendation_Score"]
        * c["Diminishing_Factor"]
        * c["Diversity_Factor"]
        * (0.80 + 0.20 * c["Margin_Score"])
        / c["Width_cm"].replace(0, np.nan)
    ).fillna(0)

    if protect_low_stock:
        unsupported_reorder = c["Below_Reorder_Point"] & (~c["Stock_Growth_Supported"])
        unsupported_safety = c["Below_Safety_Stock"] & (~c["Stock_Growth_Supported"])
        c.loc[unsupported_reorder, "Smart_Fill_Value"] *= 0.70
        c.loc[unsupported_safety, "Smart_Fill_Value"] *= 0.45

    # Excess inventory may justify exposure only when expiry does not block growth.
    excess_ok = (c["Excess_Stock_Units"] > 0) & (~c["Expiry_Increase_Blocked"])
    c.loc[excess_ok, "Smart_Fill_Value"] *= 1.08

    # Expiry risk is a penalty, never a reason to add shelf exposure.
    c["Smart_Fill_Value"] = c["Smart_Fill_Value"] * c["Expiry_Score_Factor"]
    return c

# ---- Phase 1: commercial allocation --------------------------------
# Profitability threshold is respected here.
for _ in range(10000):
    used = total_used_space(df, "Suggested_Facings")
    if optimization_goal != "Profitability First" and used >= target_total_space:
        break

    candidates = df[
        (df["Physically_Fits"]) &
        (df["Suggested_Facings"] < df["Max_Facings"])
    ].copy()
    if candidates.empty:
        break

    candidates = candidate_metrics(candidates)

    # Expiry guardrail: risky SKUs can be maintained up to Current Facings
    # but cannot be increased beyond Current.
    candidates = candidates[
        (~candidates["Expiry_Increase_Blocked"]) |
        (candidates["Suggested_Facings"] < candidates["Current_Facings"])
    ].copy()

    if optimization_goal in ["Balanced Full Shelf", "Profitability First"]:
        candidates = candidates[
            candidates["Incremental_Margin_per_cm"] >= float(min_incremental_margin_cm)
        ].copy()

    if protect_low_stock:
        candidates = candidates[
            (~candidates["Below_Safety_Stock"]) | candidates["Stock_Growth_Supported"]
        ].copy()

    if candidates.empty:
        break

    candidates = candidates.sort_values(
        ["Smart_Fill_Value", "Incremental_Margin_per_cm", "Recommendation_Score"],
        ascending=False
    )

    placed = False
    for idx, row in candidates.iterrows():
        next_used = used + float(row["Width_cm"])
        if optimization_goal == "Profitability First":
            if next_used <= float(total_capacity_cm):
                df.loc[idx, "Suggested_Facings"] += 1
                placed = True
                break
        else:
            # Do not overshoot the target by a full pack width unless needed.
            if next_used <= float(total_capacity_cm):
                df.loc[idx, "Suggested_Facings"] += 1
                placed = True
                break

    if not placed:
        break

# ---- Phase 2: smart fill -------------------------------------------
# Balanced Full Shelf / Full Shelf deliberately use remaining shelf space,
# while still respecting max facings, stock support and diversity scoring.
if optimization_goal in ["Balanced Full Shelf", "Full Shelf"]:
    for _ in range(10000):
        used = total_used_space(df, "Suggested_Facings")
        if used >= target_total_space:
            break

        candidates = df[
            (df["Physically_Fits"]) &
            (df["Suggested_Facings"] < df["Max_Facings"])
        ].copy()
        if candidates.empty:
            break

        candidates = candidate_metrics(candidates)

        candidates = candidates[
            (~candidates["Expiry_Increase_Blocked"]) |
            (candidates["Suggested_Facings"] < candidates["Current_Facings"])
        ].copy()

        # Balanced Full Shelf may fill shelves, but it must not use an
        # additional facing whose estimated margin/cm is below the user's
        # economic threshold. "Full Shelf" remains the intentionally relaxed mode.
        if optimization_goal == "Balanced Full Shelf":
            candidates = candidates[
                candidates["Incremental_Margin_per_cm"] >= float(min_incremental_margin_cm)
            ].copy()

        if protect_low_stock:
            supported = candidates[
                (~candidates["Below_Safety_Stock"]) | candidates["Stock_Growth_Supported"]
            ].copy()
            if not supported.empty:
                candidates = supported

        candidates = candidates.sort_values(
            ["Smart_Fill_Value", "Incremental_Margin_per_cm", "Recommendation_Score"],
            ascending=False
        )

        placed = False
        for idx, row in candidates.iterrows():
            if used + float(row["Width_cm"]) <= float(total_capacity_cm):
                df.loc[idx, "Suggested_Facings"] += 1
                placed = True
                break
        if not placed:
            break

# Diagnostics used later in tables/export.
_opt_metrics = candidate_metrics(df)
df["Estimated_Incremental_Margin"] = _opt_metrics["Estimated_Incremental_Margin"]
df["Incremental_Margin_per_cm"] = _opt_metrics["Incremental_Margin_per_cm"]
df["Smart_Fill_Value"] = _opt_metrics["Smart_Fill_Value"]

def build_reason(row):
    if not row["Physically_Fits"]:
        return "Physical fit issue"

    reasons = []

    if row["Expiry_Risk"] in ["Expired", "Critical", "High"]:
        reasons.append(f"{row['Expiry_Risk']} Expiry Risk — no facing increase")

    if row["Below_Safety_Stock"]:
        if row["Inbound_Supports_Growth"]:
            reasons.append("Below Safety Stock — confirmed inbound covers growth")
        else:
            reasons.append("Below Safety Stock — growth constrained")
    elif row["Below_Reorder_Point"]:
        if row["Inbound_Supports_Growth"]:
            reasons.append("Reorder Pressure — confirmed inbound covers growth")
        else:
            reasons.append("Reorder Pressure — growth constrained")

    if row["Has_Confirmed_Inbound"]:
        eta_label = row["ETA_Date"].strftime("%Y-%m-%d") if pd.notna(row["ETA_Date"]) else "n/a"
        reasons.append(
            f"{row['Inbound_Status']} ({int(row['On_Order_Qty'])} units, ETA {eta_label})"
        )

    if row["Sales_Score"] >= 0.70:
        reasons.append("High Sales Productivity")
    if row["Margin_Score"] >= 0.70:
        reasons.append("High Margin Productivity")

    if row["Excess_Stock_Units"] > 0:
        if row["Expiry_Increase_Blocked"]:
            reasons.append("Excess Inventory (expiry guardrail active)")
        else:
            reasons.append("Excess Inventory")

    if row["Strategic_Score"] >= 0.70:
        reasons.append("Strategic SKU")

    if row["Active_Assortment"] and row["Suggested_Facings"] >= 1:
        reasons.append("Active Assortment Protected")

    return ", ".join(reasons) if reasons else "Balanced Performance"

df["Reason"] = df.apply(build_reason, axis=1)
df["Action"] = np.where(df["Suggested_Facings"] > df["Current_Facings"], "Increase", np.where(df["Suggested_Facings"] < df["Current_Facings"], "Reduce", "Maintain"))

# =========================================================
# SHELF PLACEMENT
# =========================================================
eye_level_shelf = 1 if shelf_count == 1 else max(1, int(np.ceil(shelf_count / 2)))

def shelf_priority_order():
    shelves = list(range(1, shelf_count + 1))
    if not eye_level_priority:
        return shelves
    return sorted(shelves, key=lambda s: (abs(s - eye_level_shelf), s))

priority_shelves = shelf_priority_order()

def create_facing_items(frame, facing_col):
    items = []
    for _, row in frame.iterrows():
        for n in range(int(row[facing_col])):
            item = row.to_dict(); item["Facing_Number"] = n + 1; items.append(item)
    return items

def place_current_planogram(frame):
    shelves = {s: [] for s in range(1, shelf_count + 1)}
    used = {s: 0.0 for s in range(1, shelf_count + 1)}
    ordered = frame.sort_values(["Current_Shelf","Brand","SKU"])
    for _, row in ordered.iterrows():
        shelf = int(row["Current_Shelf"])
        for n in range(int(row["Current_Facings"])):
            item = row.to_dict(); item["Facing_Number"] = n + 1
            shelves[shelf].append(item); used[shelf] += row["Width_cm"]
    return shelves, used

def place_proposed_planogram(frame):
    """
    V5.8.0 merchandising-aware multi-shelf allocator.

    Key rules:
    - Prefer one shelf per SKU.
    - Hard cap the number of shelves per SKU.
    - Allow a second shelf only when capacity/utilization/commercial need justifies it.
    - Keep identical SKU facings contiguous within each shelf.
    - Strengthen brand blocking while preserving physical constraints.
    """
    shelves = {s: [] for s in range(1, shelf_count + 1)}
    used = {s: 0.0 for s in range(1, shelf_count + 1)}
    sku_shelf_facings = {s: {} for s in range(1, shelf_count + 1)}
    total_sku_facings = {str(r["SKU"]): 0 for _, r in frame.iterrows()}
    sku_shelves = {str(r["SKU"]): set() for _, r in frame.iterrows()}
    brand_shelves = {}

    preferred_share = float(max_sku_shelf_share)
    emergency_share = float(hard_fill_max_sku_share_pct) / 100.0
    min_shelf_target = float(minimum_shelf_utilization_pct) / 100.0

    lookup = {str(r["SKU"]): r for _, r in frame.iterrows()}

    # Commercial strength threshold for opening a second shelf.
    # Uses the same Recommendation_Score already built from sales, margin, OOS,
    # stock support and strategic priority.
    score_median = float(frame["Recommendation_Score"].median()) if len(frame) else 0.0

    def shelf_util(s):
        return used[s] / max(float(shelf_width_for(s)), 1.0)

    def current_sku_shelves(sku):
        return sku_shelves.get(str(sku), set())

    def sku_share_after(row, shelf_no, add_facings=1):
        sku = str(row["SKU"])
        current = int(sku_shelf_facings[shelf_no].get(sku, 0))
        cm = float(row["Width_cm"]) * float(current + add_facings)
        return cm / max(float(shelf_width_for(shelf_no)), 1.0)

    def can_place(row, shelf_no, share_limit, allow_new_shelf=True):
        sku = str(row["SKU"])
        occupied = current_sku_shelves(sku)
        if shelf_no not in occupied:
            if not allow_new_shelf:
                return False
            if len(occupied) >= int(max_shelves_per_sku):
                return False
        return (
            fits_on_shelf(row, shelf_no)
            and used[shelf_no] + float(row["Width_cm"]) <= float(shelf_width_for(shelf_no)) + 1e-9
            and sku_share_after(row, shelf_no, 1) <= float(share_limit) + 1e-9
        )

    def same_brand_count(row, shelf_no):
        brand = str(row["Brand"])
        return sum(1 for item in shelves[shelf_no] if str(item["Brand"]) == brand)

    def place_facing(row, shelf_no, hard_fill=False):
        sku = str(row["SKU"])
        brand = str(row["Brand"])

        total_sku_facings[sku] = int(total_sku_facings.get(sku, 0)) + 1
        sku_shelf_facings[shelf_no][sku] = int(sku_shelf_facings[shelf_no].get(sku, 0)) + 1
        sku_shelves.setdefault(sku, set()).add(int(shelf_no))
        brand_shelves.setdefault(brand, set()).add(int(shelf_no))

        item = row.to_dict()
        item["Facing_Number"] = total_sku_facings[sku]
        item["Hard_Fill"] = bool(hard_fill)
        shelves[shelf_no].append(item)
        used[shelf_no] += float(row["Width_cm"])

    def preferred_shelf_candidates(row):
        sku = str(row["SKU"])
        occupied = list(current_sku_shelves(sku))

        # If single-shelf preference is active and the SKU is already placed,
        # try its existing shelf/shelves first.
        if prefer_single_shelf_sku and occupied:
            existing = [
                s for s in occupied
                if can_place(row, s, emergency_share, allow_new_shelf=False)
            ]
            if existing:
                return existing, True

        candidates = list(priority_shelves)

        if eye_level_priority and int(row["Eye_Level_Eligible"]) == 1:
            candidates = [eye_level_shelf] + [s for s in candidates if s != eye_level_shelf]

        # Strong brand blocking: shelves containing the same brand are tried first.
        if strong_brand_blocking:
            brand = str(row["Brand"])
            matching = [s for s in candidates if same_brand_count(row, s) > 0]
            nonmatching = [s for s in candidates if s not in matching]
            candidates = matching + nonmatching

        return candidates, False

    def choose_target(row, candidates, staying_on_existing=False):
        sku = str(row["SKU"])
        occupied = current_sku_shelves(sku)

        def score(s):
            # Main balancing objective: emptier shelf gets a stronger score.
            val = -shelf_util(s)

            # Strong preference to keep SKU on an already-used shelf.
            if s in occupied:
                val += 0.90 if prefer_single_shelf_sku else 0.35
            elif occupied:
                # Opening another shelf should have a real cost.
                val -= 0.35

            # Eye-level remains a merchandising bonus.
            if eye_level_priority and int(row["Eye_Level_Eligible"]) == 1 and s == eye_level_shelf:
                val += 0.10

            # Brand-blocking bonus.
            same_brand = same_brand_count(row, s)
            if same_brand:
                val += (0.10 if strong_brand_blocking else 0.04) + min(0.08, same_brand * 0.01)

            return val

        return max(candidates, key=score)

    # ---------------------------------------------------------
    # PASS 0 — ACTIVE ASSORTMENT PROTECTION
    # Place one facing of every active fitting SKU first.
    # Starting from each SKU's Current Shelf makes this baseline feasible
    # whenever the uploaded Current plan itself is feasible.
    # ---------------------------------------------------------
    protected_rows = frame[
        (frame["Active_Assortment"]) &
        (frame["Physically_Fits"]) &
        (frame["Suggested_Facings"] >= 1)
    ].copy().sort_values(["Current_Shelf","Brand","SKU"])

    for _, row in protected_rows.iterrows():
        sku = str(row["SKU"])
        if total_sku_facings.get(sku, 0) >= 1:
            continue

        current_shelf = int(row["Current_Shelf"])
        candidates = [current_shelf] + [
            s for s in priority_shelves if s != current_shelf
        ]

        feasible = [
            s for s in candidates
            if can_place(row, s, emergency_share, allow_new_shelf=True)
        ]
        if not feasible:
            continue

        # Prefer exact Current shelf for the protected baseline.
        target = current_shelf if current_shelf in feasible else min(feasible, key=shelf_util)
        place_facing(row, target, hard_fill=False)

    # ---------------------------------------------------------
    # PASS 1 — realize remaining Suggested_Facings while preferring one shelf per SKU
    # ---------------------------------------------------------
    facing_items = []
    for _, row in frame.iterrows():
        if not bool(row["Physically_Fits"]):
            continue
        sku = str(row["SKU"])
        remaining = max(
            0,
            int(row["Suggested_Facings"]) - int(total_sku_facings.get(sku, 0))
        )
        for _ in range(remaining):
            facing_items.append(row)

    facing_items = sorted(
        facing_items,
        key=lambda r: (
            int(r["Eye_Level_Eligible"]),
            float(r.get("Smart_Fill_Value", r["Recommendation_Score"])),
            float(r["Recommendation_Score"]),
            float(r["Margin_per_cm"]) if pd.notna(r["Margin_per_cm"]) else 0,
            float(r["Sales_per_cm"]) if pd.notna(r["Sales_per_cm"]) else 0,
        ),
        reverse=True
    )

    for row in facing_items:
        sku = str(row["SKU"])
        if total_sku_facings[sku] >= int(row["Hard_Max_Facings"]):
            continue

        candidate_shelves, existing_only_first = preferred_shelf_candidates(row)

        # Preferred commercial share first.
        feasible = [
            s for s in candidate_shelves
            if can_place(row, s, preferred_share, allow_new_shelf=True)
        ]

        # Emergency share second.
        if not feasible:
            feasible = [
                s for s in candidate_shelves
                if can_place(row, s, emergency_share, allow_new_shelf=True)
            ]

        if not feasible:
            continue

        # If opening a second shelf, require either strong commercial score
        # or a real utilization need.
        occupied = current_sku_shelves(sku)
        filtered = []
        for s in feasible:
            opening_new = bool(occupied) and s not in occupied
            if opening_new:
                commercially_strong = float(row["Recommendation_Score"]) >= score_median
                utilization_need = shelf_util(s) < min_shelf_target
                if not (commercially_strong or utilization_need):
                    continue
            filtered.append(s)

        if filtered:
            feasible = filtered

        target = choose_target(row, feasible, staying_on_existing=existing_only_first)
        place_facing(row, target, hard_fill=False)

    # ---------------------------------------------------------
    # PASS 2 — fill under-utilized shelves with merchandising guardrails
    # ---------------------------------------------------------
    if optimization_goal in ["Balanced Full Shelf", "Full Shelf"]:
        for _ in range(30000):
            under_target = [s for s in range(1, shelf_count + 1) if shelf_util(s) < min_shelf_target]
            if not under_target:
                break

            target_shelf = min(under_target, key=shelf_util)
            best = None
            best_value = -1e18

            for sku, row in lookup.items():
                if not bool(row["Physically_Fits"]):
                    continue
                if total_sku_facings.get(sku, 0) >= int(row["Hard_Max_Facings"]):
                    continue
                if not fits_on_shelf(row, target_shelf):
                    continue
                if used[target_shelf] + float(row["Width_cm"]) > float(shelf_width_for(target_shelf)) + 1e-9:
                    continue

                occupied = current_sku_shelves(sku)
                opening_new = bool(occupied) and target_shelf not in occupied

                # Hard shelf-count cap.
                if opening_new and len(occupied) >= int(max_shelves_per_sku):
                    continue

                # Prefer staying on one shelf whenever possible.
                if prefer_single_shelf_sku and occupied and target_shelf not in occupied:
                    can_expand_existing = any(
                        can_place(row, s, emergency_share, allow_new_shelf=False)
                        for s in occupied
                    )
                    # Don't open another shelf if an existing shelf can still take the SKU,
                    # unless the target shelf is materially underfilled.
                    if can_expand_existing and shelf_util(target_shelf) >= (min_shelf_target - 0.12):
                        continue

                preferred_ok = sku_share_after(row, target_shelf, 1) <= preferred_share + 1e-9
                emergency_ok = sku_share_after(row, target_shelf, 1) <= emergency_share + 1e-9
                if not emergency_ok:
                    continue

                current_total = int(total_sku_facings.get(sku, 0))

                # Balanced Full Shelf: physical hard-fill may not bypass the
                # minimum incremental margin/cm rule.
                if (
                    optimization_goal == "Balanced Full Shelf"
                    and float(row.get("Incremental_Margin_per_cm", 0.0)) < float(min_incremental_margin_cm)
                ):
                    continue

                # Expiry guardrail: do not add exposure beyond Current Facings.
                if bool(row["Expiry_Increase_Blocked"]) and current_total >= int(row["Current_Facings"]):
                    continue

                over_preferred_max = current_total >= int(row["Max_Facings"])
                if over_preferred_max and not hard_fill_enabled:
                    continue

                stock_factor = 1.0
                if protect_low_stock and bool(row["Below_Safety_Stock"]):
                    stock_factor = 0.20
                elif protect_low_stock and bool(row["Below_Reorder_Point"]):
                    stock_factor = 0.50

                expiry_factor = 0.55 if str(row.get("Expiry_Risk", "")) in ["Expired", "Critical"] else 1.0

                value = float(row.get("Smart_Fill_Value", row["Recommendation_Score"]))
                value *= stock_factor * expiry_factor

                # Same shelf bonus / new shelf penalty.
                if target_shelf in occupied:
                    value += 0.85
                elif occupied:
                    value -= 0.25

                # Commercially stronger SKUs are better candidates for a second shelf.
                if opening_new:
                    strength_bonus = max(0.0, float(row["Recommendation_Score"]) - score_median)
                    value += strength_bonus * 0.50

                if preferred_ok and not over_preferred_max:
                    value += 0.50
                elif preferred_ok:
                    value += 0.20
                else:
                    value -= 0.10

                # Strong brand blocking.
                same_brand = same_brand_count(row, target_shelf)
                if same_brand:
                    value += 0.10 if strong_brand_blocking else 0.04

                if eye_level_priority and int(row["Eye_Level_Eligible"]) == 1 and target_shelf == eye_level_shelf:
                    value += 0.08

                value += max(min_shelf_target - shelf_util(target_shelf), 0) * 0.90
                value *= 1 / (1 + 0.10 * current_total)

                if value > best_value:
                    best_value = value
                    best = (row, target_shelf, over_preferred_max or not preferred_ok)

            if best is None:
                break

            row, target_shelf, hard_flag = best
            place_facing(row, target_shelf, hard_fill=hard_flag)

    # ---------------------------------------------------------
    # FINAL MERCHANDISING NORMALIZATION
    # Keep identical SKU facings contiguous. Within shelf, preserve
    # first appearance order while grouping brand/SKU blocks.
    # ---------------------------------------------------------
    for shelf_no in range(1, shelf_count + 1):
        if not shelves[shelf_no]:
            continue

        first_pos = {}
        for i, item in enumerate(shelves[shelf_no]):
            sku = str(item["SKU"])
            first_pos.setdefault(sku, i)

        shelves[shelf_no] = sorted(
            shelves[shelf_no],
            key=lambda item: (
                str(item["Brand"]) if strong_brand_blocking else "",
                first_pos.get(str(item["SKU"]), 9999),
                str(item["SKU"]),
                int(item.get("Facing_Number", 0))
            )
        )

    return shelves, used

current_shelves, current_used = place_current_planogram(df)
proposed_shelves, proposed_used = place_proposed_planogram(df)

# =========================================================
# V5.8.0 FINAL NET SPACE-ECONOMICS GUARDRAIL
# =========================================================
# Even when every added facing is individually acceptable, SKU reductions and
# physical rebalancing can leave the NET optimized plan below the requested
# incremental margin / added cm threshold. Trim the weakest EXTRA facings until
# the final physically placed plan meets the threshold, where feasible.
def _physical_counts(shelves):
    counts = {}
    for _s, _items in shelves.items():
        for _item in _items:
            _sku = str(_item["SKU"])
            counts[_sku] = counts.get(_sku, 0) + 1
    return counts

def _economics_from_counts(counts, frame):
    _space = 0.0
    _margin = 0.0
    for _, _r in frame.iterrows():
        _sku = str(_r["SKU"])
        _facings = int(counts.get(_sku, 0))
        _delta = _facings - int(_r["Current_Facings"])
        _factor = max(0.75, 1.0 + float(elasticity) * _delta)
        _space += float(_r["Width_cm"]) * _facings
        _margin += float(_r["Weekly_Margin"]) * _factor
    return _space, _margin

def enforce_final_space_economics(shelves, used, frame):
    if optimization_goal != "Balanced Full Shelf" or float(min_incremental_margin_cm) <= 0:
        return shelves, used, 0, np.nan, True

    current_counts = {
        str(r["SKU"]): int(r["Current_Facings"])
        for _, r in frame.iterrows()
    }
    current_space_local = float(
        (frame["Width_cm"] * frame["Current_Facings"]).sum()
    )
    current_margin_local = float(frame["Weekly_Margin"].sum())

    trimmed = 0
    max_loops = int(sum(len(v) for v in shelves.values())) + 10

    for _ in range(max_loops):
        counts = _physical_counts(shelves)
        p_space, p_margin = _economics_from_counts(counts, frame)
        added_space = p_space - current_space_local
        incr_margin = p_margin - current_margin_local

        if added_space <= 1e-9:
            return shelves, used, trimmed, np.nan, True

        ratio = incr_margin / added_space
        if ratio + 1e-9 >= float(min_incremental_margin_cm):
            return shelves, used, trimmed, ratio, True

        # Only remove facings that are ABOVE the SKU's Current facing count.
        # Protected assortment/current presence is never removed here.
        removable = []
        for shelf_no, items in shelves.items():
            for item_idx, item in enumerate(items):
                sku = str(item["SKU"])
                if counts.get(sku, 0) <= current_counts.get(sku, 0):
                    continue

                row = frame.loc[frame["SKU"].astype(str) == sku].iloc[0]
                test_counts = dict(counts)
                test_counts[sku] = test_counts.get(sku, 0) - 1
                t_space, t_margin = _economics_from_counts(test_counts, frame)
                t_added = t_space - current_space_local
                t_incr = t_margin - current_margin_local
                t_ratio = (t_incr / t_added) if t_added > 1e-9 else float("inf")

                # Prefer removals that improve the net economics ratio most.
                if t_ratio > ratio + 1e-12:
                    removable.append((
                        t_ratio,
                        float(used.get(shelf_no, 0.0)) / max(float(shelf_width_for(shelf_no)), 1.0),
                        shelf_no,
                        item_idx,
                        float(item["Width_cm"]),
                    ))

        if not removable:
            # No extra-facing removal can improve the net ratio further.
            return shelves, used, trimmed, ratio, False

        # Best ratio improvement first; when tied, trim from the fuller shelf.
        removable.sort(key=lambda x: (x[0], x[1]), reverse=True)
        _, _, shelf_no, item_idx, width_cm = removable[0]
        shelves[shelf_no].pop(item_idx)
        used[shelf_no] = max(0.0, float(used[shelf_no]) - width_cm)
        trimmed += 1

    counts = _physical_counts(shelves)
    p_space, p_margin = _economics_from_counts(counts, frame)
    added_space = p_space - current_space_local
    ratio = ((p_margin - current_margin_local) / added_space) if added_space > 1e-9 else np.nan
    passed = bool(pd.isna(ratio) or ratio + 1e-9 >= float(min_incremental_margin_cm))
    return shelves, used, trimmed, ratio, passed

proposed_shelves, proposed_used, economics_trimmed_facings, economics_final_ratio, economics_guardrail_passed = (
    enforce_final_space_economics(proposed_shelves, proposed_used, df)
)

# Synchronize the commercial recommendation with the physically placed planogram.
# This prevents projected KPIs from using facings that could not actually be placed.
placed_counts = {}
for _shelf_no, _items in proposed_shelves.items():
    for _item in _items:
        _sku = str(_item["SKU"])
        placed_counts[_sku] = placed_counts.get(_sku, 0) + 1
df["Suggested_Facings"] = df["SKU"].astype(str).map(placed_counts).fillna(0).astype(int)

# Physical placement is authoritative. Recalculate recommendations after
# synchronization so Action/Reason cannot describe an unplaced facing.
df["Action"] = np.where(
    df["Suggested_Facings"] > df["Current_Facings"], "Increase",
    np.where(df["Suggested_Facings"] < df["Current_Facings"], "Reduce", "Maintain")
)
df["Reason"] = df.apply(build_reason, axis=1)


# V5.8.0: convert physical optimized facings into editable SKU+shelf blocks.
def shelves_to_blocks(shelves, prefix="OPT"):
    rows = []
    for shelf_no in range(1, int(shelf_count) + 1):
        grouped = {}
        order = []
        for item in shelves[shelf_no]:
            sku = str(item["SKU"])
            if sku not in grouped:
                grouped[sku] = 0
                order.append(sku)
            grouped[sku] += 1
        for pos, sku in enumerate(order, start=1):
            rows.append({
                "Block_ID": f"{prefix}|{sku}|S{shelf_no}",
                "SKU": sku,
                "Manual_Shelf": int(shelf_no),
                "Manual_Facings": int(grouped[sku]),
                "Manual_Order": int(pos),
            })
    return pd.DataFrame(rows, columns=["Block_ID","SKU","Manual_Shelf","Manual_Facings","Manual_Order"])

optimized_blocks = shelves_to_blocks(proposed_shelves, prefix="OPT")

# V5.8.0 merchandising diagnostics
_opt_shelf_count_by_sku = (
    optimized_blocks.groupby("SKU")["Manual_Shelf"].nunique()
    if not optimized_blocks.empty else pd.Series(dtype=int)
)
optimized_single_shelf_skus = int((_opt_shelf_count_by_sku == 1).sum())
optimized_two_shelf_skus = int((_opt_shelf_count_by_sku == 2).sum())
optimized_three_plus_skus = int((_opt_shelf_count_by_sku >= 3).sum())
optimized_max_shelves_used = int(_opt_shelf_count_by_sku.max()) if len(_opt_shelf_count_by_sku) else 0

sku_shelf_map = {}
sku_shelves_map = {}
for shelf_num, items in proposed_shelves.items():
    for item in items:
        sku = str(item["SKU"])
        sku_shelf_map.setdefault(sku, shelf_num)
        sku_shelves_map.setdefault(sku, [])
        if shelf_num not in sku_shelves_map[sku]:
            sku_shelves_map[sku].append(shelf_num)
df["Suggested_Shelf"] = df["SKU"].astype(str).map(sku_shelf_map)
df["Suggested_Shelves"] = df["SKU"].astype(str).map(
    lambda sku: ", ".join(f"S{s}" for s in sku_shelves_map.get(str(sku), []))
)

def placement_reason(row):
    if not row["Physically_Fits"]: return "Not placed: product dimensions exceed strict Shelf Master constraints."
    parts = []
    if eye_level_priority and row["Suggested_Shelf"] == eye_level_shelf and row["Eye_Level_Eligible"] == 1: parts.append("Eye-level eligible")
    if brand_blocking: parts.append("Brand block preference")
    parts.append(row["Reason"])
    return " · ".join(parts)

df["Placement_Reason"] = df.apply(placement_reason, axis=1)

# =========================================================
# SCENARIO SIMULATION
# =========================================================
_plan_economics = planogram_project_shelf_economics(
    df, proposed_shelves, eye_level_shelf, shelf_position_penalty, elasticity)
for _plan_col in ["Current_Shelf_Attractiveness", "Optimized_Shelf_Attractiveness",
                  "Optimized_Shelf_Factor", "Optimized_Facing_Factor", "Facing_Delta",
                  "Projected_Units", "Projected_Revenue", "Projected_Margin",
                  "Revenue_Contribution", "Margin_Contribution"]:
    df[_plan_col] = _plan_economics[_plan_col]

current_units = df["Weekly_Units"].sum(); proposed_units = df["Projected_Units"].sum()
current_revenue = df["Weekly_Revenue"].sum(); proposed_revenue = df["Projected_Revenue"].sum()
current_margin = df["Weekly_Margin"].sum(); proposed_margin = df["Projected_Margin"].sum()
current_space = total_used_space(df, "Current_Facings"); proposed_space = total_used_space(df, "Suggested_Facings")
current_margin_cm = current_margin / max(current_space, 1); proposed_margin_cm = proposed_margin / max(proposed_space, 1)
current_util = current_space / total_capacity_cm * 100; proposed_util = proposed_space / total_capacity_cm * 100

# V5.8.0 incremental space economics
optimized_added_space_cm = proposed_space - current_space
optimized_incremental_revenue = proposed_revenue - current_revenue
optimized_incremental_margin = proposed_margin - current_margin
optimized_incremental_margin_per_added_cm = (
    optimized_incremental_margin / optimized_added_space_cm
    if optimized_added_space_cm > 0 else np.nan
)

# Inventory KPIs
inventory_value = df["Current_Stock_Value"].sum()
excess_inventory_value = df["Excess_Stock_Value"].sum()
expiry_risk_value = df["At_Risk_Expiry_Value"].sum()
below_safety_count = int(df["Below_Safety_Stock"].sum())
below_reorder_count = int(df["Below_Reorder_Point"].sum())
avg_stock_cover = df["Stock_Cover_Weeks"].replace([np.inf,-np.inf], np.nan).mean()

_wc_weight = df["Current_Stock_Value"].clip(lower=0)
if _wc_weight.sum() > 0:
    weighted_payment_term = np.average(df["Payment_Term_Days"], weights=_wc_weight)
    weighted_sell_days = np.average(df["Days_To_Sell_Current_Stock"].fillna(0), weights=_wc_weight)
    weighted_cash_gap = np.average(df["Cash_Gap_Days"].fillna(0), weights=_wc_weight)
else:
    weighted_payment_term = df["Payment_Term_Days"].mean()
    weighted_sell_days = df["Days_To_Sell_Current_Stock"].mean()
    weighted_cash_gap = df["Cash_Gap_Days"].mean()
working_capital_pressure_skus = int((df["Cash_Gap_Days"] > 0).sum())

# =========================================================
# UNIFIED SKU COLOR SYSTEM — V5.8.0
# Current, Optimized and Manual use the exact same color per SKU.
# =========================================================
_sku_order_for_colors = list(df["SKU"].astype(str).drop_duplicates())
_sku_cmap = plt.get_cmap("tab20")
sku_color_map = {
    sku: to_hex(_sku_cmap(i % 20), keep_alpha=False)
    for i, sku in enumerate(_sku_order_for_colors)
}


# =========================================================
# SUPPLIER / JBP WORKSPACE — V5.9.22

def ci_scope_filter(frame, scope):
    """One identical Store/Category/Brand/SKU filter for forecast, actions and inventory."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    out=frame.copy()
    for field, setting in [("Store",scope["store"]),("Category",scope["category"])]:
        if setting not in ("All Stores","All Categories"):
            out=out[out[field].astype(str).eq(str(setting))]
    for field, values in [("Brand",scope["brands"]),("SKU",scope["skus"])]:
        if values:
            out=out[out[field].astype(str).isin([str(v) for v in values])]
    return out.copy()




def ci_scoped_commercial_base(raw_data, selected_df, selected_store, selected_cat,
                              history, scope, forecast_method_name, growth_cap_value,
                              trend_influence_value, use_wow, use_multi, use_yoy):
    """Assemble pair-specific snapshot + historical commercial indicators for any section scope.

    The original selected pair keeps its fully calculated CI dataset. Other pairs use
    the same historical trend, baseline demand and revenue/GP input definitions.
    Physical planograms are not touched.
    """
    active=ci_scope_filter(raw_data,scope)
    results=[]
    if active.empty: return pd.DataFrame()
    for (st_name,cat_name), pair in active.groupby(["Store","Category"],sort=True):
        if str(st_name)==str(selected_store) and str(cat_name)==str(selected_cat):
            source=selected_df[selected_df["SKU"].astype(str).isin(pair["SKU"].astype(str))].copy()
        else:
            source=pair.copy()
            source["SKU"]=source["SKU"].astype(str)
            numeric=["Weekly_Units","Unit_Price","Unit_Cost","Gross_Margin_Pct",
                "Safety_Stock_Units","Lead_Time_Days","Current_Stock_Units","On_Order_Qty"]
            for col in numeric:
                source[col]=pd.to_numeric(source[col],errors="coerce").fillna(0.0)
            source["ETA_Date"]=pd.to_datetime(source.get("ETA_Date",pd.NaT),errors="coerce")
            metrics=_cached_history_metrics(history,str(st_name),str(cat_name),tuple(source["SKU"].tolist()))
            if metrics is not None and not metrics.empty:
                for col in metrics.columns:
                    if col not in source.columns:
                        source[col]=source["SKU"].map(metrics[col])
            for col in ("WoW_Growth","Growth_4W","Growth_8W","Growth_13W",
                        "YoY_Units_Growth","Avg_4W_Units","Avg_8W_Units","Avg_13W_Units",
                        "Demand_Volatility_13W"):
                if col not in source: source[col]=np.nan
            source["Weekly_Revenue"]=source["Weekly_Units"]*source["Unit_Price"]
            source["Weekly_Margin"]=source["Weekly_Revenue"]*source["Gross_Margin_Pct"]
            baseline=[]; growth=[]
            for _,r in source.iterrows():
                avg={4:r.get("Avg_4W_Units",np.nan),8:r.get("Avg_8W_Units",np.nan),
                     13:r.get("Avg_13W_Units",np.nan)}
                choice={"4W Average":4,"8W Average":8,"13W Average":13}.get(forecast_method_name)
                if choice is not None:
                    base=avg[choice] if pd.notna(avg[choice]) else r["Weekly_Units"]
                elif forecast_method_name=="Current Snapshot":
                    base=r["Weekly_Units"]
                else:
                    use=[(avg[w],wt) for w,wt in [(4,.4),(8,.35),(13,.25)] if pd.notna(avg[w])]
                    base=(sum(v*wt for v,wt in use)/sum(wt for _,wt in use)) if use else r["Weekly_Units"]
                baseline.append(max(float(base),0.))
                parts=[]
                if use_wow and pd.notna(r.get("WoW_Growth",np.nan)):
                    parts.append((r["WoW_Growth"],.10))
                if use_multi:
                    parts.extend((r[col],wt) for col,wt in [("Growth_4W",.25),
                        ("Growth_8W",.20),("Growth_13W",.20)] if pd.notna(r.get(col,np.nan)))
                if use_yoy and pd.notna(r.get("YoY_Units_Growth",np.nan)):
                    parts.append((r["YoY_Units_Growth"],.25))
                cap=max(float(growth_cap_value),.01)
                g=sum(float(np.clip(v,-cap,cap))*wt for v,wt in parts)/sum(wt for _,wt in parts) if parts else 0.
                growth.append(float(np.clip(g,-cap,cap)))
            source["Baseline_Weekly_Demand"]=baseline
            source["Composite_Sales_Growth"]=growth
            source["Expected_Weekly_Demand"]=source["Baseline_Weekly_Demand"]*(1+source["Composite_Sales_Growth"]*trend_influence_value).clip(lower=.25,upper=2.)
            source["Expected_Revenue"]=source["Expected_Weekly_Demand"]*source["Unit_Price"]
            source["Expected_Gross_Margin"]=source["Expected_Revenue"]*source["Gross_Margin_Pct"]
            source["Promo_Opportunity"]="Not Scored"  # Legacy promo score unavailable outside selected pair.
            source["Supply_Action"]="Monitor"
        results.append(source)
    return pd.concat(results,ignore_index=True,sort=False) if results else pd.DataFrame()




# V5.9.52: All-Stores Range Review keeps inventory decisions at Store x SKU
# granularity, then rolls numeric performance up to category-SKU. It never
# sums store-level percentage rates or duplicates category revenue.
def rr_aggregate_store_skus(store_skus, physical_ok=False):
    if store_skus is None or store_skus.empty:
        return pd.DataFrame()
    x=store_skus.copy()
    x["SKU"]=x["SKU"].astype(str)
    numeric=["Weekly_Units","Weekly_Revenue","Weekly_Margin", "Forecast_Weekly_Demand",
             "Baseline_Weekly_Demand","Forecast_Recommended_Order_Qty",
             "Forecast_Projected_Stock_After_ETA","Composite_Sales_Growth",
             "Strategic_Priority","OOS_Pressure_Score", "Forecast_Accuracy",
             "Forecast_History_Weeks","History_Current_Weeks", "Current_Space_cm"]
    for c in numeric:
        if c not in x: x[c]=np.nan
        x[c]=pd.to_numeric(x[c],errors="coerce")
    x["Weekly_Revenue"]=x["Weekly_Revenue"].fillna(0).clip(lower=0)
    x["Weekly_Margin"]=x["Weekly_Margin"].fillna(0)
    x["Forecast_Weekly_Demand"]=x["Forecast_Weekly_Demand"].fillna(0).clip(lower=0)
    priority={"Urgent — OOS Before ETA":0,"Order Now / Expedite":1,
              "Excess — Reduce / Delay Order":2,"Inbound Covered":3,
              "Monitor — Below Target":4,"Healthy":5}
    expiry_rank={"Expired":0,"Critical":1,"High":2,"Watch":3,"Normal":4,"No Date":5}
    rows=[]
    for sku,g in x.groupby("SKU",sort=True):
        r=g.iloc[0].to_dict()
        for c in ["Weekly_Units","Weekly_Revenue","Weekly_Margin",
                  "Forecast_Weekly_Demand","Baseline_Weekly_Demand",
                  "Forecast_Recommended_Order_Qty","Forecast_Projected_Stock_After_ETA"]:
            r[c]=float(g[c].sum())
        rev=float(r["Weekly_Revenue"])
        r["Gross_Margin_Pct"]=float(r["Weekly_Margin"])/rev if rev>0 else 0.0
        weights=g["Weekly_Revenue"].to_numpy(dtype=float)
        if weights.sum()<=0: weights=np.ones(len(g),dtype=float)
        def wavg(col,default=0.0):
            values=g[col].to_numpy(dtype=float)
            ok=np.isfinite(values)
            return float(np.average(values[ok],weights=weights[ok])) if ok.any() else default
        r["Composite_Sales_Growth"]=wavg("Composite_Sales_Growth")
        r["Forecast_Accuracy"]=wavg("Forecast_Accuracy",np.nan)
        r["Forecast_History_Weeks"]=float(g["Forecast_History_Weeks"].min())
        r["History_Current_Weeks"]=float(g["History_Current_Weeks"].max())
        r["Strategic_Priority"]=float(g["Strategic_Priority"].max())
        r["OOS_Pressure_Score"]=float(g["OOS_Pressure_Score"].max())
        r["Forecast_Supply_Action"]=min(g["Forecast_Supply_Action"].fillna("Healthy").astype(str),
                                           key=lambda a:priority.get(a,6))
        r["Expiry_Risk"]=min(g["Expiry_Risk"].fillna("No Date").astype(str),
                             key=lambda a:expiry_rank.get(a,5))
        r["Stores_Carrying"]=int(g["Store"].astype(str).nunique())
        r["Forecast_Stock_Cover_Weeks"]=(
            r["Forecast_Projected_Stock_After_ETA"]/r["Forecast_Weekly_Demand"]
            if r["Forecast_Weekly_Demand"]>0 else np.nan)
        total_space=float(g["Current_Space_cm"].fillna(0).sum())
        r["Margin_per_cm"]=r["Weekly_Margin"]/total_space if physical_ok and total_space>0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def rr_sales_shares(items, full_catalog, store_scope, category_scope):
    """Both denominators use the full current snapshot, not the brand/SKU-filtered table.

    Sales contribution uses EX VAT current weekly revenue in a common period.
    """
    out=items.copy()
    full=full_catalog.copy()
    if str(store_scope)!="All Stores":
        full=full[full["Store"].astype(str).eq(str(store_scope))]
    revenue=(pd.to_numeric(full["Weekly_Units"],errors="coerce").fillna(0).clip(lower=0)
             *pd.to_numeric(full["Unit_Price"],errors="coerce").fillna(0).clip(lower=0))
    total_business=float(revenue.sum())
    cat_mask=full["Category"].astype(str).eq(str(category_scope))
    total_category=float(revenue[cat_mask].sum())
    sku_revenue=pd.to_numeric(out["Weekly_Revenue"],errors="coerce").fillna(0).clip(lower=0)
    out["Sales_Share_Category_Pct"]=sku_revenue/total_category if total_category>0 else np.nan
    out["Sales_Share_Total_Business_Pct"]=sku_revenue/total_business if total_business>0 else np.nan
    return out,total_category,total_business


# =========================================================
# RANGE REVIEW ENGINE — V5.9.22
# A commercial assortment decision layer. It never auto-removes a SKU.
# Physical dimensions are optional; Margin/cm is only an extra signal
# when genuine dimensions are available.
# =========================================================
if workspace == "Range Review":
    st.markdown("# Range Review")
    _rr_stores=["All Stores"]+sorted(raw["Store"].dropna().astype(str).unique().tolist())
    _rr_categories=sorted(raw["Category"].dropna().astype(str).unique().tolist())
    _rr_sc1,_rr_sc2=st.columns(2)
    with _rr_sc1:
        _rr_store_scope=st.selectbox("Range Review Store Scope",_rr_stores,index=0,key="range_scope_store_v5952")
    with _rr_sc2:
        _rr_cat_scope=st.selectbox("Range Review Category",_rr_categories,
                                   index=_rr_categories.index(str(category)) if str(category) in _rr_categories else 0,
                                   key="range_scope_category_v5952")
    _rr_is_network=_rr_store_scope=="All Stores"
    _rr_title_scope=f"{_rr_store_scope} · {_rr_cat_scope}"
    st.caption(_rr_title_scope+" · Assortment decisions using sales, gross margin, growth, P50 forecast, stock and strategic priority.")
    st.info(
        "Range Review never delists automatically. SKU sales shares use EX-VAT current weekly revenue. "
        "Category share is relative to the FULL category, and Total Business share to ALL categories "
        "within the selected store/network scope. Brand/SKU filters do not change these denominators. "
        "For All Stores, each store-SKU is forecast and assessed separately before aggregation."
    )
    _rr_scope={"store":_rr_store_scope,"category":_rr_cat_scope,"brands":(),"skus":()}
    if str(_rr_store_scope)==str(store) and str(_rr_cat_scope)==str(category):
        _rr_store_rows=df.copy()
    else:
        _rr_store_rows=ci_scoped_commercial_base(
            raw,df,str(store),str(category),history_raw,_rr_scope,forecast_method,
            float(growth_cap),float(trend_influence),use_wow_growth,use_multiweek_trend,use_yoy_growth)
    if _rr_store_rows is None or _rr_store_rows.empty:
        st.warning("No SKU records exist for the selected Range Review store/category.")
        st.stop()
    _rr_store_rows["SKU"]=_rr_store_rows["SKU"].astype(str)
    _rr_store_rows["Store"]=_rr_store_rows["Store"].astype(str)
    _rr_store_rows["Category"]=_rr_store_rows["Category"].astype(str)
    # Range sales contribution is always the SAME current EX-VAT snapshot as
    # the denominator. An optional planogram history-run-rate override must
    # not make category sales shares exceed/fall short of 100%.
    _snap=raw[["Store","Category","SKU","Weekly_Units","Unit_Price","Gross_Margin_Pct"]].copy()
    for _key in ("Store","Category","SKU"):
        _snap[_key]=_snap[_key].astype(str)
    _snap=_snap.rename(columns={"Weekly_Units":"_RR_Snapshot_Units",
                               "Unit_Price":"_RR_Snapshot_Price",
                               "Gross_Margin_Pct":"_RR_Snapshot_Margin"})
    _rr_store_rows=_rr_store_rows.merge(_snap,on=["Store","Category","SKU"],how="left",validate="one_to_one")
    for _c in ("_RR_Snapshot_Units","_RR_Snapshot_Price","_RR_Snapshot_Margin"):
        _rr_store_rows[_c]=pd.to_numeric(_rr_store_rows[_c],errors="coerce").fillna(0)
    _rr_store_rows["Weekly_Units"]=_rr_store_rows.pop("_RR_Snapshot_Units")
    _rr_store_rows["Unit_Price"]=_rr_store_rows.pop("_RR_Snapshot_Price")
    _rr_store_rows["Gross_Margin_Pct"]=_rr_store_rows.pop("_RR_Snapshot_Margin")
    _rr_store_rows["Weekly_Revenue"]=_rr_store_rows["Weekly_Units"]*_rr_store_rows["Unit_Price"]
    _rr_store_rows["Weekly_Margin"]=_rr_store_rows["Weekly_Revenue"]*_rr_store_rows["Gross_Margin_Pct"]
    _rr_bridges=[]
    for _store_val,_store_group in _rr_store_rows.groupby("Store",sort=False):
        _bridge_part=_build_forecast_inventory_bridge(
            _store_group,history_raw,str(_store_val),str(_rr_cat_scope),"P50 - Base",
            service_level_target,safety_stock_method,
            planning_min_stock_weeks,planning_target_stock_weeks,planning_max_stock_weeks,
            use_inbound=use_inbound_planning,protect_oos_flag=protect_from_oos)
        if _bridge_part is not None and not _bridge_part.empty:
            _bridge_part=_bridge_part.copy()
            _bridge_part["Store"]=str(_store_val)
            _rr_bridges.append(_bridge_part)
    _rr=_rr_store_rows.copy()
    _bridge_fields=["Forecast_Available","Forecast_Method","Forecast_Accuracy","Forecast_History_Weeks",
        "Forecast_Weekly_Demand","Forecast_Projected_Stock_After_ETA","Forecast_Stock_Cover_Weeks",
        "Forecast_Recommended_Order_Qty","Forecast_Excess_Above_Max","Forecast_Supply_Action"]
    if _rr_bridges:
        _br=pd.concat(_rr_bridges,ignore_index=True)
        _rr=_rr.merge(_br[["Store","SKU"]+_bridge_fields],on=["Store","SKU"],how="left",suffixes=("","_v5952"))
        # Legacy selected-store df has no Forecast_* columns, but guard duplicate future schemas.
        for _field in _bridge_fields:
            _fresh=_field+"_v5952"
            if _fresh in _rr:
                _rr[_field]=_rr[_fresh]
                _rr=_rr.drop(columns=[_fresh])
    else:
        _rr["Forecast_Available"]=False
        _rr["Forecast_Method"]="Fallback"
        _rr["Forecast_Accuracy"]=np.nan
        _rr["Forecast_History_Weeks"]=0
        _rr["Forecast_Weekly_Demand"]=_rr["Expected_Weekly_Demand"]
        _rr["Forecast_Projected_Stock_After_ETA"]=_rr.get("CI_Projected_Stock_After_ETA",_rr["Current_Stock_Units"])
        _rr["Forecast_Stock_Cover_Weeks"]=np.nan
        _rr["Forecast_Recommended_Order_Qty"]=_rr.get("Recommended_Order_Qty",0)
        _rr["Forecast_Excess_Above_Max"]=_rr.get("Excess_Above_Max",0)
        _rr["Forecast_Supply_Action"]=_rr.get("Supply_Action","Monitor — Below Target")
    for _col,_default in [("OOS_Pressure_Score",0.0),("History_Current_Weeks",0.0),
                          ("Composite_Sales_Growth",0.0),("Strategic_Priority",0.5)]:
        if _col not in _rr: _rr[_col]=_default
    # Some stores are loaded from the original fully enriched selected-store df,
    # others from the raw current snapshot. Fill missing row-specific expiry and
    # physical-space indicators rather than ignoring missing values network-wide.
    _expiry_dates=pd.to_datetime(_rr.get("Best_Before_Date",pd.Series(pd.NaT,index=_rr.index)),errors="coerce")
    _days=(_expiry_dates-pd.Timestamp(date.today())).dt.days
    _expiry_calc=pd.Series(np.select([_days<0,_days<=30,_days<=60,_days<=90],
            ["Expired","Critical","High","Watch"],default="Normal"),index=_rr.index)
    _expiry_calc.loc[_expiry_dates.isna()]="No Date"
    if "Expiry_Risk" not in _rr:
        _rr["Expiry_Risk"]=_expiry_calc
    else:
        _rr["Expiry_Risk"]=_rr["Expiry_Risk"].fillna(_expiry_calc)
    _space_calc=(pd.to_numeric(_rr["Width_cm"],errors="coerce").fillna(0)
                 *pd.to_numeric(_rr["Current_Facings"],errors="coerce").fillna(0))
    if "Current_Space_cm" not in _rr:
        _rr["Current_Space_cm"]=_space_calc
    else:
        _rr["Current_Space_cm"]=pd.to_numeric(_rr["Current_Space_cm"],errors="coerce").fillna(_space_calc)
    _rr["OOS_Pressure_Score"]=pd.to_numeric(_rr["OOS_Pressure_Score"],errors="coerce").fillna(0)
    _order_actions=_rr["Forecast_Supply_Action"].isin(["Order Now / Expedite","Urgent — OOS Before ETA"])
    _rr.loc[_order_actions,"OOS_Pressure_Score"]=_rr.loc[_order_actions,"OOS_Pressure_Score"].clip(lower=75)
    if _rr_is_network:
        _rr=rr_aggregate_store_skus(_rr,physical_ok=physical_data_available)
    else:
        _rr["Stores_Carrying"]=1
        if "Margin_per_cm" not in _rr:
            _rr["Margin_per_cm"]=_rr["Weekly_Margin"]/pd.to_numeric(_rr["Current_Space_cm"],errors="coerce").replace(0,np.nan)
    _rr,_rr_category_total,_rr_business_total=rr_sales_shares(
        _rr,raw,_rr_store_scope,_rr_cat_scope)
    st.caption(f"Current weekly EX-VAT sales base · Category: €{_rr_category_total:,.0f} · "
               f"Total Business ({_rr_store_scope}): €{_rr_business_total:,.0f}")

    # Defensive fallbacks if a future bridge version omits a field.
    _rr["Forecast_Weekly_Demand"] = pd.to_numeric(
        _rr.get("Forecast_Weekly_Demand", _rr["Expected_Weekly_Demand"]), errors="coerce"
    ).fillna(_rr["Expected_Weekly_Demand"]).clip(lower=0)

    _rr["Forecast_Accuracy"] = pd.to_numeric(
        _rr.get("Forecast_Accuracy", np.nan), errors="coerce"
    )

    _rr["Forecast_Delta_vs_Baseline"] = (
        _rr["Forecast_Weekly_Demand"] /
        pd.to_numeric(_rr["Baseline_Weekly_Demand"], errors="coerce").replace(0, np.nan) - 1.0
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Percentile helper: category-relative commercial strength.
    def _rr_pct_rank(series, neutral=50.0):
        s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
        if s.notna().sum() <= 1 or s.nunique(dropna=True) <= 1:
            return pd.Series(np.full(len(s), float(neutral)), index=s.index)
        return (s.rank(pct=True, method="average") * 100.0).fillna(float(neutral))

    # Sales contribution
    _rr["RR_Sales_Score"] = _rr_pct_rank(_rr["Weekly_Revenue"])

    # Margin score balances absolute weekly margin with margin rate.
    _rr_margin_value = _rr_pct_rank(_rr["Weekly_Margin"])
    _rr_margin_rate = _rr_pct_rank(_rr["Gross_Margin_Pct"])
    _rr["RR_Margin_Score"] = (0.60 * _rr_margin_value + 0.40 * _rr_margin_rate).clip(0, 100)

    # Growth signal. Use composite history, capped by the configured growth cap.
    _rr_growth_cap = max(float(growth_cap), 0.01)
    _rr["RR_Growth_Score"] = (
        50.0 + 50.0 *
        (pd.to_numeric(_rr["Composite_Sales_Growth"], errors="coerce").fillna(0.0) / _rr_growth_cap)
    ).clip(0, 100)

    # Forecast direction score: central forecast vs baseline demand.
    _rr["RR_Forecast_Score"] = (
        50.0 + 50.0 *
        (pd.to_numeric(_rr["Forecast_Delta_vs_Baseline"], errors="coerce").fillna(0.0) / 0.25)
    ).clip(0, 100)

    # Strategic score accepts either 0-1 inputs or 0-100 style inputs.
    _rr_sp = pd.to_numeric(_rr["Strategic_Priority"], errors="coerce").fillna(0.5)
    if float(_rr_sp.max()) > 1.5:
        _rr_sp = _rr_sp / 100.0
    _rr["RR_Strategic_Score"] = (_rr_sp.clip(0, 1) * 100.0)

    # Stock context is deliberately a modest weight: temporary stock should not
    # by itself determine whether an assortment deserves to exist.
    _stock_map = {
        "Healthy": 90.0,
        "Inbound Covered": 80.0,
        "Monitor — Below Target": 65.0,
        "Order Now / Expedite": 55.0,
        "Urgent — OOS Before ETA": 50.0,
        "Excess — Reduce / Delay Order": 45.0,
    }
    _rr["RR_Stock_Score"] = _rr["Forecast_Supply_Action"].map(_stock_map).fillna(60.0)

    # Optional physical productivity signal.
    if physical_data_available:
        _rr["RR_Space_Score"] = _rr_pct_rank(_rr["Margin_per_cm"])
        _rr["Range_Margin_per_cm"] = pd.to_numeric(_rr["Margin_per_cm"], errors="coerce")
        _rr_space_weight = 0.05
    else:
        _rr["RR_Space_Score"] = 50.0
        _rr["Range_Margin_per_cm"] = np.nan
        _rr_space_weight = 0.00

    # When physical data is absent, redistribute its 5% weight to sales/margin.
    _sales_w = 0.20 + (0.025 if not physical_data_available else 0.0)
    _margin_w = 0.20 + (0.025 if not physical_data_available else 0.0)

    _rr["Range_Score"] = (
        _sales_w * _rr["RR_Sales_Score"] +
        _margin_w * _rr["RR_Margin_Score"] +
        0.20 * _rr["RR_Growth_Score"] +
        0.15 * _rr["RR_Forecast_Score"] +
        0.10 * _rr["RR_Stock_Score"] +
        0.10 * _rr["RR_Strategic_Score"] +
        _rr_space_weight * _rr["RR_Space_Score"]
    ).clip(0, 100)

    # Confidence is evidence quality, not commercial attractiveness.
    def _rr_confidence(row):
        hist_raw = pd.to_numeric(row.get("Forecast_History_Weeks", 0), errors="coerce")
        hist = int(hist_raw) if pd.notna(hist_raw) else 0
        acc = row.get("Forecast_Accuracy", np.nan)

        # Confidence measures evidence quality, not attractiveness:
        # High   = strong backtest accuracy + at least 52 total weekly observations
        # Medium = acceptable accuracy + at least 26 total weekly observations
        # Low    = insufficient history and/or weak/missing backtest evidence
        if pd.notna(acc) and float(acc) >= 0.90 and hist >= 52:
            return "High"
        if pd.notna(acc) and float(acc) >= 0.80 and hist >= 26:
            return "Medium"
        return "Low"

    _rr["Range_Confidence"] = _rr.apply(_rr_confidence, axis=1)

    # Guardrails
    _rr["RR_Strategic_Protected"] = _rr["RR_Strategic_Score"] >= 80.0
    _rr["RR_Inferred_Launch"] = (
        pd.to_numeric(_rr["History_Current_Weeks"], errors="coerce").fillna(0).between(1, 13)
    )
    _rr["RR_Availability_Constraint"] = (
        pd.to_numeric(_rr["OOS_Pressure_Score"], errors="coerce").fillna(0) >= 75
    ) | _rr["Forecast_Supply_Action"].isin(["Urgent — OOS Before ETA", "Order Now / Expedite"])
    _rr["RR_Expiry_Block"] = _rr["Expiry_Risk"].isin(["Expired", "Critical", "High"])

    def _rr_decision(row):
        score = float(row["Range_Score"])
        growth = float(row.get("Composite_Sales_Growth", 0.0) or 0.0)
        fdelta = float(row.get("Forecast_Delta_vs_Baseline", 0.0) or 0.0)
        margin_score = float(row.get("RR_Margin_Score", 50.0) or 50.0)

        # Newness is inferred only from short observed history; no Launch_Date exists yet.
        if bool(row["RR_Inferred_Launch"]):
            return "Launch Support"

        # Base decision bands.
        if score >= 70 and fdelta >= -0.05 and margin_score >= 50 and not bool(row["RR_Expiry_Block"]):
            decision = "Grow"
        elif score >= 55:
            decision = "Keep"
        elif score >= 40:
            decision = "Review"
        elif score >= 25:
            decision = "Reduce"
        else:
            decision = "Delist Candidate"

        # Guardrail: high Strategic Priority prevents automatic Reduce/Delist language.
        if bool(row["RR_Strategic_Protected"]) and decision in ["Reduce", "Delist Candidate"]:
            decision = "Review"

        # Guardrail: availability/OOS constraints can make observed sales artificially weak.
        if bool(row["RR_Availability_Constraint"]) and decision in ["Reduce", "Delist Candidate"]:
            decision = "Review"

        # Severe expiry risk blocks a Grow recommendation.
        if bool(row["RR_Expiry_Block"]) and decision == "Grow":
            decision = "Review"

        return decision

    _rr["Range_Decision"] = _rr.apply(_rr_decision, axis=1)
    # Read-only explanation of why a portfolio can legitimately have no Grow SKUs.
    def _rr_grow_eligibility(r):
        reasons=[]
        if bool(r["RR_Inferred_Launch"]): reasons.append("Launch protection")
        if float(r["Range_Score"])<70: reasons.append("Score below 70")
        if float(r.get("Forecast_Delta_vs_Baseline",0) or 0)<-.05: reasons.append("Forecast weakness")
        if float(r["RR_Margin_Score"])<50: reasons.append("Margin below minimum")
        if bool(r["RR_Expiry_Block"]): reasons.append("Expiry block")
        return "; ".join(reasons) if reasons else "Eligible for Grow"
    _rr["Grow_Eligibility"]=_rr.apply(_rr_grow_eligibility,axis=1)

    def _rr_guardrail(row):
        g = []
        if bool(row["RR_Strategic_Protected"]):
            g.append("Strategic protected")
        if bool(row["RR_Inferred_Launch"]):
            g.append("Short-history launch protection")
        if bool(row["RR_Availability_Constraint"]):
            g.append("Availability/OOS constraint")
        if bool(row["RR_Expiry_Block"]):
            g.append("Expiry guardrail")
        return " · ".join(g) if g else "None"

    _rr["Range_Guardrail"] = _rr.apply(_rr_guardrail, axis=1)

    def _rr_reason(row):
        reasons = []
        sales = float(row["RR_Sales_Score"])
        margin = float(row["RR_Margin_Score"])
        growth = float(row.get("Composite_Sales_Growth", 0.0) or 0.0)
        fdelta = float(row.get("Forecast_Delta_vs_Baseline", 0.0) or 0.0)
        strat = float(row["RR_Strategic_Score"])
        supply = str(row.get("Forecast_Supply_Action", ""))

        if sales >= 70:
            reasons.append("Strong sales contribution")
        elif sales <= 30:
            reasons.append("Low sales contribution")

        if margin >= 70:
            reasons.append("Strong margin")
        elif margin <= 30:
            reasons.append("Weak margin")

        if growth >= 0.08:
            reasons.append(f"Growth {growth:+.1%}")
        elif growth <= -0.08:
            reasons.append(f"Decline {growth:+.1%}")

        if fdelta >= 0.08:
            reasons.append(f"Forecast {fdelta:+.1%} vs baseline")
        elif fdelta <= -0.08:
            reasons.append(f"Forecast {fdelta:+.1%} vs baseline")

        if physical_data_available:
            space_score = float(row.get("RR_Space_Score", 50.0) or 50.0)
            if space_score >= 75:
                reasons.append("High margin/cm")
            elif space_score <= 25:
                reasons.append("Low margin/cm")

        if strat >= 80:
            reasons.append("High strategic priority")

        if supply in ["Excess — Reduce / Delay Order"]:
            reasons.append("Excess stock")
        elif supply in ["Urgent — OOS Before ETA", "Order Now / Expedite"]:
            reasons.append("Supply risk")
        elif supply == "Inbound Covered":
            reasons.append("Inbound support")

        if str(row.get("Expiry_Risk", "")) in ["Expired", "Critical", "High"]:
            reasons.append(f"{row['Expiry_Risk']} expiry risk")

        if not reasons:
            reasons.append("Balanced commercial profile")
        return "; ".join(reasons[:5])

    _rr["Range_Why"] = _rr.apply(_rr_reason, axis=1)

    # Compact recommendation priority for action sequencing.
    _decision_priority = {
        "Delist Candidate": 1,
        "Reduce": 2,
        "Review": 3,
        "Launch Support": 4,
        "Grow": 5,
        "Keep": 6,
    }
    _rr["_Decision_Order"] = _rr["Range_Decision"].map(_decision_priority).fillna(99)

    # Header KPIs
    _counts = _rr["Range_Decision"].value_counts()
    _rc1,_rc2,_rc3,_rc4,_rc5,_rc6 = st.columns(6)
    _rc1.metric("Grow", int(_counts.get("Grow", 0)))
    if int(_counts.get("Grow",0))==0:
        with st.expander("Why no Grow recommendations? (audit)",expanded=False):
            st.caption("Grow is NOT forced. See score, forecast, margin, launch and expiry "
                       "constraints by SKU before changing thresholds.")
            _grow_cols=[c for c in ("SKU","Product","Range_Score","RR_Margin_Score",
                 "Forecast_Delta_vs_Baseline","Grow_Eligibility") if c in _rr.columns]
            st.dataframe(_rr[_grow_cols],hide_index=True,width="stretch")
    _rc2.metric("Keep", int(_counts.get("Keep", 0)))
    _rc3.metric("Review", int(_counts.get("Review", 0)))
    _rc4.metric("Reduce", int(_counts.get("Reduce", 0)))
    _rc5.metric("Delist Candidates", int(_counts.get("Delist Candidate", 0)))
    _rc6.metric("Launch Support", int(_counts.get("Launch Support", 0)))

    _rr["_SKU_Product_Label"] = (
        _rr["SKU"].astype(str) + " — " + _rr["Product"].astype(str)
    )

    _f1,_f2,_f3 = st.columns([1.0, 1.7, 1.0])
    with _f1:
        _rr_brand_filter = st.multiselect(
            "Brand filter",
            sorted(_rr["Brand"].dropna().astype(str).unique().tolist()),
            key=f"range_brand_{_rr_store_scope}_{_rr_cat_scope}"
        )
    with _f2:
        _rr_sku_filter = st.multiselect(
            "SKU / Product filter",
            _rr.sort_values(["SKU","Product"])["_SKU_Product_Label"].drop_duplicates().tolist(),
            key=f"range_sku_{_rr_store_scope}_{_rr_cat_scope}"
        )
    with _f3:
        _rr_decision_filter = st.multiselect(
            "Decision filter",
            ["Grow","Keep","Review","Reduce","Delist Candidate","Launch Support"],
            key=f"range_decision_{_rr_store_scope}_{_rr_cat_scope}"
        )

    _rr_view = _rr.copy()
    if _rr_brand_filter:
        _rr_view = _rr_view[_rr_view["Brand"].astype(str).isin(_rr_brand_filter)]
    if _rr_sku_filter:
        _rr_view = _rr_view[_rr_view["_SKU_Product_Label"].isin(_rr_sku_filter)]
    if _rr_decision_filter:
        _rr_view = _rr_view[_rr_view["Range_Decision"].isin(_rr_decision_filter)]

    st.markdown("## SKU Range Decisions")
    st.caption(
        "Each SKU shows its Range Decision directly beside the product. "
        "Range Score is a category-relative decision aid, not an automatic delisting rule. "
        "Forecast Accuracy controls confidence, while Strategic Priority / launch / availability / expiry act as guardrails. "
        "The two sales-share columns use the full category / total-business denominators."
    )

    _rr_cols = [
        "SKU","Product","Range_Decision","Range_Score","Range_Confidence","Brand","Stores_Carrying","Forecast_History_Weeks",
        "Weekly_Revenue","Sales_Share_Category_Pct","Sales_Share_Total_Business_Pct",
        "Weekly_Margin","Gross_Margin_Pct","Composite_Sales_Growth",
        "Forecast_Weekly_Demand","Forecast_Delta_vs_Baseline","Forecast_Accuracy",
        "Forecast_Stock_Cover_Weeks","Forecast_Recommended_Order_Qty","Forecast_Supply_Action",
        "Strategic_Priority","Range_Margin_per_cm","Expiry_Risk","Range_Guardrail","Range_Why"
    ]

    _rr_show = _rr_view.sort_values(
        ["_Decision_Order","Range_Score"], ascending=[True, True]
    )[_rr_cols].copy()

    # User-facing names
    _rr_show = _rr_show.rename(columns={
        "Range_Decision":"Decision",
        "Range_Score":"Range Score",
        "Range_Confidence":"Confidence",
        "Stores_Carrying":"Stores Carrying",
        "Forecast_History_Weeks":"History Weeks",
        "Weekly_Revenue":"Weekly Revenue",
        "Sales_Share_Category_Pct":"SKU Share of Category Sales %",
        "Sales_Share_Total_Business_Pct":"SKU Share of Total Business Sales %",
        "Weekly_Margin":"Weekly Gross Margin",
        "Gross_Margin_Pct":"Margin %",
        "Composite_Sales_Growth":"Sales Growth",
        "Forecast_Weekly_Demand":"P50 Forecast Units/Wk",
        "Forecast_Delta_vs_Baseline":"Forecast vs Baseline",
        "Forecast_Accuracy":"Forecast Accuracy",
        "Forecast_Stock_Cover_Weeks":"Forecast Stock Cover",
        "Forecast_Recommended_Order_Qty":"Recommended Order",
        "Forecast_Supply_Action":"Supply Action",
        "Strategic_Priority":"Strategic Priority",
        "Range_Margin_per_cm":"Margin / cm",
        "Expiry_Risk":"Expiry Risk",
        "Range_Guardrail":"Guardrail",
        "Range_Why":"Why",
    })

    _rr_fmt = {
        "Range Score":"{:.1f}",
        "History Weeks":"{:,.0f}",
        "Weekly Revenue":"€{:,.0f}",
        "SKU Share of Category Sales %":"{:.2%}",
        "SKU Share of Total Business Sales %":"{:.2%}",
        "Weekly Gross Margin":"€{:,.0f}",
        "Margin %":"{:.1%}",
        "Sales Growth":lambda x: "—" if pd.isna(x) else f"{x:+.1%}",
        "P50 Forecast Units/Wk":"{:,.1f}",
        "Forecast vs Baseline":lambda x: "—" if pd.isna(x) else f"{x:+.1%}",
        "Forecast Accuracy":lambda x: "—" if pd.isna(x) else f"{x:.1%}",
        "Forecast Stock Cover":lambda x: "—" if pd.isna(x) else f"{x:.2f} w",
        "Recommended Order":"{:,.0f}",
        "Strategic Priority":"{:.2f}",
        "Margin / cm":lambda x: "n/a" if pd.isna(x) else f"€{x:,.2f}",
    }

    def _range_decision_style(value):
        styles = {
            "Grow": "background-color: #dcfce7; color: #166534; font-weight: 700;",
            "Keep": "background-color: #e0f2fe; color: #075985; font-weight: 700;",
            "Review": "background-color: #fef3c7; color: #92400e; font-weight: 700;",
            "Reduce": "background-color: #fee2e2; color: #991b1b; font-weight: 700;",
            "Delist Candidate": "background-color: #fecaca; color: #7f1d1d; font-weight: 700;",
            "Launch Support": "background-color: #ede9fe; color: #5b21b6; font-weight: 700;",
        }
        return styles.get(str(value), "")

    _rr_styled = _rr_show.style.format(_rr_fmt)
    if "Decision" in _rr_show.columns:
        _rr_styled = _rr_styled.map(_range_decision_style, subset=["Decision"])

    st.dataframe(
        _rr_styled,
        width="stretch",
        hide_index=True,
    )

    _rr_export = _rr_show.copy()
    _rr_xlsx = dataframe_to_xlsx_bytes(_rr_export, sheet_name="Range Review")
    st.download_button(
        "⬇ Download Range Review (.xlsx)",
        data=_rr_xlsx,
        file_name=f"{_rr_store_scope}_{_rr_cat_scope}_range_review.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"download_range_review_{_rr_store_scope}_{_rr_cat_scope}",
    )

    # =========================================================
    # CATEGORY DECISION BREAKDOWN
    # =========================================================
    st.markdown("## Category Decision Breakdown")
    st.caption(
        "Category view summarizes the selected category portfolio. "
        "Component scores are revenue-weighted averages of the SKU-level Range Review scores, "
        "so larger commercial contributors have proportionally more influence."
    )

    _cat_source = _rr_view.copy()
    if _cat_source.empty:
        st.info("No SKU is available under the current filters.")
    else:
        _cat_revenue = pd.to_numeric(_cat_source["Weekly_Revenue"], errors="coerce").fillna(0.0).clip(lower=0)
        _cat_weight_sum = float(_cat_revenue.sum())
        if _cat_weight_sum > 0:
            _cat_weights = _cat_revenue / _cat_weight_sum
        else:
            _cat_weights = pd.Series(np.full(len(_cat_source), 1.0 / max(len(_cat_source), 1)), index=_cat_source.index)

        def _rwavg(col, default=0.0):
            vals = pd.to_numeric(_cat_source[col], errors="coerce").fillna(default)
            return float((vals * _cat_weights).sum())

        _cat_sales_score = _rwavg("RR_Sales_Score", 50.0)
        _cat_margin_score = _rwavg("RR_Margin_Score", 50.0)
        _cat_growth_score = _rwavg("RR_Growth_Score", 50.0)
        _cat_forecast_score = _rwavg("RR_Forecast_Score", 50.0)
        _cat_stock_score = _rwavg("RR_Stock_Score", 60.0)
        _cat_strategic_score = _rwavg("RR_Strategic_Score", 50.0)
        _cat_space_score = _rwavg("RR_Space_Score", 50.0) if physical_data_available else np.nan

        _cat_score = (
            _cat_sales_score * float(_sales_w) +
            _cat_margin_score * float(_margin_w) +
            _cat_growth_score * 0.20 +
            _cat_forecast_score * 0.15 +
            _cat_stock_score * 0.10 +
            _cat_strategic_score * 0.10 +
            (0.0 if not physical_data_available else _cat_space_score * float(_rr_space_weight))
        )

        _cat_weekly_revenue = float(pd.to_numeric(_cat_source["Weekly_Revenue"], errors="coerce").fillna(0.0).sum())
        _cat_weekly_margin = float(pd.to_numeric(_cat_source["Weekly_Margin"], errors="coerce").fillna(0.0).sum())
        _cat_margin_pct = (_cat_weekly_margin / _cat_weekly_revenue) if _cat_weekly_revenue > 0 else np.nan
        _cat_forecast_units = float(pd.to_numeric(_cat_source["Forecast_Weekly_Demand"], errors="coerce").fillna(0.0).sum())
        _cat_baseline_units = float(pd.to_numeric(_cat_source["Baseline_Weekly_Demand"], errors="coerce").fillna(0.0).sum())
        _cat_forecast_delta = (_cat_forecast_units / _cat_baseline_units - 1.0) if _cat_baseline_units > 0 else np.nan

        _cat_acc = pd.to_numeric(_cat_source["Forecast_Accuracy"], errors="coerce")
        _cat_acc_valid = _cat_acc.notna()
        if _cat_acc_valid.any():
            _acc_weights = _cat_weights[_cat_acc_valid]
            _acc_weights = _acc_weights / _acc_weights.sum() if float(_acc_weights.sum()) > 0 else _acc_weights
            _cat_forecast_accuracy = float((_cat_acc[_cat_acc_valid] * _acc_weights).sum())
        else:
            _cat_forecast_accuracy = np.nan

        _cat_dec_counts = _cat_source["Range_Decision"].value_counts()
        _cat_stock_risk = int(
            _cat_source["Forecast_Supply_Action"].isin(
                ["Urgent — OOS Before ETA", "Order Now / Expedite"]
            ).sum()
        )
        _cat_high_conf = int((_cat_source["Range_Confidence"] == "High").sum())
        _cat_skus = int(len(_cat_source))

        _ca1,_ca2,_ca3,_ca4,_ca5 = st.columns(5)
        _ca1.metric("Category", str(_rr_cat_scope))
        _ca2.metric("SKU Count", f"{_cat_skus}")
        _ca3.metric("Category Range Health", f"{_cat_score:.1f}")
        _ca4.metric(
            "Forecast Accuracy",
            "—" if pd.isna(_cat_forecast_accuracy) else f"{_cat_forecast_accuracy:.1%}"
        )
        _ca5.metric("Stock-Risk SKUs", f"{_cat_stock_risk}")

        _cb1,_cb2,_cb3,_cb4,_cb5 = st.columns(5)
        _cb1.metric("Weekly Revenue", f"€{_cat_weekly_revenue:,.0f}")
        _cb2.metric("Weekly Gross Margin", f"€{_cat_weekly_margin:,.0f}")
        _cb3.metric("Margin %", "—" if pd.isna(_cat_margin_pct) else f"{_cat_margin_pct:.1%}")
        _cb4.metric("P50 Forecast Units/Wk", f"{_cat_forecast_units:,.0f}")
        _cb5.metric(
            "Forecast vs Baseline",
            "—" if pd.isna(_cat_forecast_delta) else f"{_cat_forecast_delta:+.1%}"
        )

        _ctotal_share=(_rr_category_total/_rr_business_total) if _rr_business_total>0 else np.nan
        st.caption(f"Category share of total business sales ({_rr_store_scope}): "
                   + (f"{_ctotal_share:.2%}" if pd.notna(_ctotal_share) else "n/a")
                   + ". Sales-share denominators stay fixed when SKU/brand filters are used.")
        st.markdown("### Category Decision Mix")
        _mix1,_mix2,_mix3,_mix4,_mix5,_mix6 = st.columns(6)
        _mix1.metric("Grow", int(_cat_dec_counts.get("Grow", 0)))
        _mix2.metric("Keep", int(_cat_dec_counts.get("Keep", 0)))
        _mix3.metric("Review", int(_cat_dec_counts.get("Review", 0)))
        _mix4.metric("Reduce", int(_cat_dec_counts.get("Reduce", 0)))
        _mix5.metric("Delist Candidate", int(_cat_dec_counts.get("Delist Candidate", 0)))
        _mix6.metric("Launch Support", int(_cat_dec_counts.get("Launch Support", 0)))

        _cat_rows = [
            {
                "Component":"Sales Contribution",
                "Category Component Score":_cat_sales_score,
                "Weight":float(_sales_w),
                "Weighted Contribution":_cat_sales_score * float(_sales_w),
            },
            {
                "Component":"Gross Margin",
                "Category Component Score":_cat_margin_score,
                "Weight":float(_margin_w),
                "Weighted Contribution":_cat_margin_score * float(_margin_w),
            },
            {
                "Component":"Historical Growth",
                "Category Component Score":_cat_growth_score,
                "Weight":0.20,
                "Weighted Contribution":_cat_growth_score * 0.20,
            },
            {
                "Component":"P50 Forecast Direction",
                "Category Component Score":_cat_forecast_score,
                "Weight":0.15,
                "Weighted Contribution":_cat_forecast_score * 0.15,
            },
            {
                "Component":"Stock / Supply",
                "Category Component Score":_cat_stock_score,
                "Weight":0.10,
                "Weighted Contribution":_cat_stock_score * 0.10,
            },
            {
                "Component":"Strategic Priority",
                "Category Component Score":_cat_strategic_score,
                "Weight":0.10,
                "Weighted Contribution":_cat_strategic_score * 0.10,
            },
        ]
        if physical_data_available:
            _cat_rows.append({
                "Component":"Margin / cm",
                "Category Component Score":_cat_space_score,
                "Weight":float(_rr_space_weight),
                "Weighted Contribution":_cat_space_score * float(_rr_space_weight),
            })

        _cat_break_df = pd.DataFrame(_cat_rows)
        st.dataframe(
            _cat_break_df.style.format({
                "Category Component Score":"{:.1f}",
                "Weight":"{:.1%}",
                "Weighted Contribution":"{:.2f}",
            }),
            width="stretch",
            hide_index=True,
        )

        st.caption(
            f"{_cat_high_conf}/{_cat_skus} SKU(s) have High Confidence. "
            "Category Range Health is a portfolio summary, not a category-level Grow/Keep/Reduce decision."
        )

    # =========================================================
    # SKU DECISION BREAKDOWN
    # =========================================================
    st.markdown("## SKU Decision Breakdown")
    st.caption(
        "Select one SKU to see exactly how its Range Score is built. "
        "Weighted Contribution = Component Score × Weight. Guardrails can modify the final decision after scoring."
    )

    _rr_break_source = _rr_view.copy()
    if _rr_break_source.empty:
        st.info("No SKU is available under the current filters.")
    else:
        _break_options = _rr_break_source.sort_values(
            ["Range_Decision","Range_Score","SKU"],
            ascending=[True, False, True]
        )["_SKU_Product_Label"].drop_duplicates().tolist()

        _break_default = 0
        if _rr_sku_filter:
            for _i, _label in enumerate(_break_options):
                if _label in _rr_sku_filter:
                    _break_default = _i
                    break

        _rr_break_label = st.selectbox(
            "SKU Decision Breakdown",
            _break_options,
            index=_break_default,
            key=f"range_breakdown_{_rr_store_scope}_{_rr_cat_scope}"
        )

        _br = _rr[_rr["_SKU_Product_Label"] == _rr_break_label].iloc[0]

        _b1,_b2,_b3,_b4,_b5,_b6 = st.columns(6)
        _b1.metric("Category", str(_rr_cat_scope))
        _b2.metric("SKU", str(_br["SKU"]))
        _b3.metric("Decision", str(_br["Range_Decision"]))
        _b4.metric("Range Score", f"{float(_br['Range_Score']):.1f}")
        _b5.metric("Confidence", str(_br["Range_Confidence"]))
        _b6.metric(
            "Forecast Accuracy",
            "—" if pd.isna(_br["Forecast_Accuracy"]) else f"{float(_br['Forecast_Accuracy']):.1%}"
        )

        _share1,_share2,_share3=st.columns(3)
        _share1.metric("SKU / Category Sales", f"{float(_br['Sales_Share_Category_Pct']):.2%}")
        _share2.metric("SKU / Total Business Sales", f"{float(_br['Sales_Share_Total_Business_Pct']):.2%}")
        _share3.metric("Stores Carrying", int(_br["Stores_Carrying"]))
        st.caption(
            f"Product: {_br['Product']} · Brand: {_br['Brand']} · History: {int(_br['Forecast_History_Weeks'])} weeks. "
            "Shares are based on current weekly EX-VAT sales, not forecast growth or units."
        )

        _break_rows = [
            {
                "Component":"Sales Contribution",
                "Observed Value":f"€{float(_br['Weekly_Revenue']):,.0f}/wk",
                "Component Score":float(_br["RR_Sales_Score"]),
                "Weight":float(_sales_w),
                "Weighted Contribution":float(_br["RR_Sales_Score"]) * float(_sales_w),
            },
            {
                "Component":"Gross Margin",
                "Observed Value":f"€{float(_br['Weekly_Margin']):,.0f}/wk · {float(_br['Gross_Margin_Pct']):.1%}",
                "Component Score":float(_br["RR_Margin_Score"]),
                "Weight":float(_margin_w),
                "Weighted Contribution":float(_br["RR_Margin_Score"]) * float(_margin_w),
            },
            {
                "Component":"Historical Growth",
                "Observed Value":f"{float(_br['Composite_Sales_Growth']):+.1%}",
                "Component Score":float(_br["RR_Growth_Score"]),
                "Weight":0.20,
                "Weighted Contribution":float(_br["RR_Growth_Score"]) * 0.20,
            },
            {
                "Component":"P50 Forecast Direction",
                "Observed Value":f"{float(_br['Forecast_Delta_vs_Baseline']):+.1%} vs baseline",
                "Component Score":float(_br["RR_Forecast_Score"]),
                "Weight":0.15,
                "Weighted Contribution":float(_br["RR_Forecast_Score"]) * 0.15,
            },
            {
                "Component":"Stock / Supply",
                "Observed Value":str(_br["Forecast_Supply_Action"]),
                "Component Score":float(_br["RR_Stock_Score"]),
                "Weight":0.10,
                "Weighted Contribution":float(_br["RR_Stock_Score"]) * 0.10,
            },
            {
                "Component":"Strategic Priority",
                "Observed Value":f"{float(_br['RR_Strategic_Score'])/100.0:.2f}",
                "Component Score":float(_br["RR_Strategic_Score"]),
                "Weight":0.10,
                "Weighted Contribution":float(_br["RR_Strategic_Score"]) * 0.10,
            },
        ]

        if physical_data_available:
            _break_rows.append({
                "Component":"Margin / cm",
                "Observed Value":"n/a" if pd.isna(_br["Range_Margin_per_cm"]) else f"€{float(_br['Range_Margin_per_cm']):,.2f}/cm",
                "Component Score":float(_br["RR_Space_Score"]),
                "Weight":float(_rr_space_weight),
                "Weighted Contribution":float(_br["RR_Space_Score"]) * float(_rr_space_weight),
            })

        _break_df = pd.DataFrame(_break_rows)
        _weighted_sum = float(_break_df["Weighted Contribution"].sum())

        st.dataframe(
            _break_df.style.format({
                "Component Score":"{:.1f}",
                "Weight":"{:.1%}",
                "Weighted Contribution":"{:.2f}",
            }),
            width="stretch",
            hide_index=True,
        )

        _g1,_g2 = st.columns([1.15, 1.85])
        with _g1:
            st.metric(
                "Recalculated Weighted Score",
                f"{_weighted_sum:.1f}",
                delta=f"{_weighted_sum - float(_br['Range_Score']):+.2f} vs displayed"
            )
        with _g2:
            st.info(
                f"**Why:** {_br['Range_Why']}\n\n"
                f"**Guardrail:** {_br['Range_Guardrail']}\n\n"
                f"**Final decision:** {_br['Range_Decision']}"
            )

        st.caption(
            "The score is calculated before guardrails. Strategic Priority, availability/OOS, launch protection "
            "or expiry rules can prevent an otherwise numeric Reduce/Delist/Grow decision."
        )

    st.markdown("## Decision Logic")
    with st.expander("How Range Review decides"):
        st.markdown(
            """
**Range Score inputs**
- Sales contribution: 20%
- Gross margin: 20%
- Historical growth: 20%
- P50 forecast direction: 15%
- Stock context: 10%
- Strategic Priority: 10%
- Margin/cm: 5% only when genuine physical dimensions exist

When physical dimensions are unavailable, the 5% space weight is redistributed to Sales and Margin.

**Base decision bands**
- Grow: strong score (normally 70+) with supportive forecast and margin
- Keep: 55–69
- Review: 40–54
- Reduce: 25–39
- Delist Candidate: below 25
- Launch Support: short observed history (1–13 weeks), treated as an inferred launch until a real Launch Date field is added

**Guardrails**
- High Strategic Priority cannot be automatically labelled Reduce / Delist Candidate
- Availability / OOS pressure prevents weak observed sales from automatically becoming Reduce / Delist
- Expired / Critical / High expiry risk blocks Grow
- Delist Candidate is always a review flag, never an automatic range deletion
"""
        )

    st.caption(
        "V5.9.22 Range Review separates Category Decision Breakdown from SKU Decision Breakdown. Product Lifecycle/NPD will later replace "
        "the short-history launch proxy with an explicit Launch Date and lifecycle stage."
    )
    st.stop()



# =========================================================
# PRODUCT LIFECYCLE / NPD — V5.9.22
# Launch_Date is optional. When unavailable, the engine uses First Observed Week
# but never treats the beginning of the available dataset as a confirmed launch.
# =========================================================
if workspace == "Product Lifecycle / NPD":
    st.markdown("# Product Lifecycle / NPD")
    st.caption(
        f"{store} · {category} · Lifecycle staging using observed history, growth, forecast, margin and supply context."
    )
    st.info(
        "Launch Date is optional. If a true Launch_Date is available, it is used automatically. "
        "Otherwise the system uses First Observed Week from historical sales. "
        "SKUs already present when the available history begins are labelled 'Pre-existing / launch date unknown' "
        "and are not treated as new launches."
    )

    _lc = df.copy()
    _lc["SKU"] = _lc["SKU"].astype(str)

    # Forecast + stock context
    _lc_bridge = _build_forecast_inventory_bridge(
        df, history_raw, store, category, "P50 - Base",
        service_level_target, safety_stock_method,
        planning_min_stock_weeks, planning_target_stock_weeks, planning_max_stock_weeks,
        use_inbound=use_inbound_planning, protect_oos_flag=protect_from_oos,
    )
    if _lc_bridge is not None and not _lc_bridge.empty:
        _lcb = _lc_bridge[[
            "SKU","Forecast_Available","Forecast_Accuracy","Forecast_History_Weeks",
            "Forecast_Weekly_Demand","Forecast_Stock_Cover_Weeks",
            "Forecast_Recommended_Order_Qty","Forecast_Supply_Action"
        ]].copy()
        _lcb["SKU"] = _lcb["SKU"].astype(str)
        _lc = _lc.merge(_lcb, on="SKU", how="left")
    else:
        _lc["Forecast_Available"] = False
        _lc["Forecast_Accuracy"] = np.nan
        _lc["Forecast_History_Weeks"] = 0
        _lc["Forecast_Weekly_Demand"] = _lc["Expected_Weekly_Demand"]
        _lc["Forecast_Stock_Cover_Weeks"] = _lc["CI_Projected_Stock_Cover_Weeks"]
        _lc["Forecast_Recommended_Order_Qty"] = _lc["Recommended_Order_Qty"]
        _lc["Forecast_Supply_Action"] = _lc["Supply_Action"]

    _lc["Forecast_Delta_vs_Baseline"] = (
        pd.to_numeric(_lc["Forecast_Weekly_Demand"], errors="coerce") /
        pd.to_numeric(_lc["Baseline_Weekly_Demand"], errors="coerce").replace(0, np.nan) - 1.0
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Historical first-observed dates and launch ramp
    _lc_first = {}
    _lc_first4 = {}
    _lc_recent4 = {}
    _lc_global_start = pd.NaT
    _lc_global_end = pd.NaT

    if history_raw is not None and not history_raw.empty and {"Store","Category","SKU","Week_Start"}.issubset(history_raw.columns):
        _lh = history_raw.copy()
        _lh["Store"] = _lh["Store"].astype(str)
        _lh["Category"] = _lh["Category"].astype(str)
        _lh["SKU"] = _lh["SKU"].astype(str)
        _lh["Week_Start"] = pd.to_datetime(_lh["Week_Start"], errors="coerce")
        _lh = _lh[
            (_lh["Store"] == str(store)) &
            (_lh["Category"] == str(category))
        ].dropna(subset=["Week_Start"]).copy()

        _units_col = "Units_Sold" if "Units_Sold" in _lh.columns else ("Weekly_Units" if "Weekly_Units" in _lh.columns else None)
        if not _lh.empty:
            _lc_global_start = pd.Timestamp(_lh["Week_Start"].min())
            _lc_global_end = pd.Timestamp(_lh["Week_Start"].max())

        if _units_col is not None and not _lh.empty:
            _lh[_units_col] = pd.to_numeric(_lh[_units_col], errors="coerce").fillna(0.0)
            _lhw = (
                _lh.groupby(["SKU","Week_Start"], as_index=False)[_units_col]
                .sum()
                .sort_values(["SKU","Week_Start"])
            )
            for _sku, _g in _lhw.groupby("SKU", sort=False):
                _g = _g.sort_values("Week_Start")
                _positive = _g[_g[_units_col] > 0]
                _first_date = pd.Timestamp(
                    (_positive["Week_Start"].min() if not _positive.empty else _g["Week_Start"].min())
                )
                _lc_first[str(_sku)] = _first_date
                _lc_first4[str(_sku)] = float(_g.head(4)[_units_col].mean()) if len(_g) else np.nan
                _lc_recent4[str(_sku)] = float(_g.tail(4)[_units_col].mean()) if len(_g) else np.nan

    _lc["First_Observed_Week"] = _lc["SKU"].map(_lc_first)
    _lc["First_4W_Avg_Units"] = _lc["SKU"].map(_lc_first4)
    _lc["Recent_4W_Avg_Units"] = _lc["SKU"].map(_lc_recent4)
    _lc["Launch_Ramp_vs_First4W"] = (
        pd.to_numeric(_lc["Recent_4W_Avg_Units"], errors="coerce") /
        pd.to_numeric(_lc["First_4W_Avg_Units"], errors="coerce").replace(0, np.nan) - 1.0
    ).replace([np.inf, -np.inf], np.nan)

    _lc_has_launch_col = "Launch_Date" in _lc.columns
    _lc["Confirmed_Launch_Date"] = (
        pd.to_datetime(_lc["Launch_Date"], errors="coerce")
        if _lc_has_launch_col else pd.Series(pd.NaT, index=_lc.index)
    )

    # Decide which date basis is trustworthy.
    # If first observed is within the first 4 weeks of the available dataset,
    # we assume the SKU was already ranged before our data begins.
    def _lc_date_basis(row):
        confirmed = row.get("Confirmed_Launch_Date", pd.NaT)
        first_obs = row.get("First_Observed_Week", pd.NaT)

        if pd.notna(confirmed):
            return "Confirmed Launch Date"
        if pd.isna(first_obs) or pd.isna(_lc_global_start):
            return "Unknown"
        if pd.Timestamp(first_obs) <= pd.Timestamp(_lc_global_start) + pd.Timedelta(weeks=4):
            return "Pre-existing / launch date unknown"
        return "First Observed Week (inferred)"

    _lc["Lifecycle_Date_Basis"] = _lc.apply(_lc_date_basis, axis=1)

    def _lc_reference_date(row):
        if row["Lifecycle_Date_Basis"] == "Confirmed Launch Date":
            return row["Confirmed_Launch_Date"]
        if row["Lifecycle_Date_Basis"] == "First Observed Week (inferred)":
            return row["First_Observed_Week"]
        return pd.NaT

    _lc["Lifecycle_Reference_Date"] = _lc.apply(_lc_reference_date, axis=1)

    _as_of_date = _lc_global_end if pd.notna(_lc_global_end) else pd.Timestamp.today().normalize()
    _lc["Weeks_Since_Reference"] = _lc["Lifecycle_Reference_Date"].apply(
        lambda x: int(max(0, (_as_of_date - pd.Timestamp(x)).days // 7)) if pd.notna(x) else np.nan
    )
    _lc["Observed_Tenure_Weeks"] = pd.to_numeric(_lc["Forecast_History_Weeks"], errors="coerce").fillna(0).astype(int)

    # Relative sales strength, only for Exit Review context.
    def _lc_pct_rank(series):
        s = pd.to_numeric(series, errors="coerce")
        if s.notna().sum() <= 1 or s.nunique(dropna=True) <= 1:
            return pd.Series(np.full(len(s), 50.0), index=s.index)
        return (s.rank(pct=True, method="average") * 100.0).fillna(50.0)

    _lc["Sales_Strength"] = _lc_pct_rank(_lc["Weekly_Revenue"])
    _lc["Margin_Strength"] = (
        0.6 * _lc_pct_rank(_lc["Weekly_Margin"]) +
        0.4 * _lc_pct_rank(_lc["Gross_Margin_Pct"])
    )

    def _lc_stage(row):
        basis = str(row["Lifecycle_Date_Basis"])
        weeks = row.get("Weeks_Since_Reference", np.nan)
        growth = float(row.get("Composite_Sales_Growth", 0.0) or 0.0)
        fdelta = float(row.get("Forecast_Delta_vs_Baseline", 0.0) or 0.0)
        sales_strength = float(row.get("Sales_Strength", 50.0) or 50.0)
        margin_strength = float(row.get("Margin_Strength", 50.0) or 50.0)
        strategic = float(row.get("Strategic_Priority", 0.5) or 0.5)

        # Only trusted/inferred post-history-start dates can create launch stages.
        date_is_launch_like = basis in ["Confirmed Launch Date", "First Observed Week (inferred)"]
        if date_is_launch_like and pd.notna(weeks):
            if float(weeks) <= 8:
                return "New Launch"
            if float(weeks) <= 26:
                return "Early Growth"

        # Persistent commercial decline takes priority for established products.
        decline_signal = (growth <= -0.08) or (fdelta <= -0.08)
        severe_decline = (growth <= -0.12 and fdelta <= -0.08)
        weak_commercial = (sales_strength <= 30 and margin_strength <= 40)

        if severe_decline and weak_commercial and strategic < 0.80:
            return "Exit Review"
        if decline_signal:
            return "Declining"

        # Long, stable observed history = mature.
        stable_growth = abs(growth) <= 0.05
        stable_forecast = abs(fdelta) <= 0.05
        if int(row.get("Observed_Tenure_Weeks", 0) or 0) >= 52 and stable_growth and stable_forecast:
            return "Mature"

        return "Established / Active"

    _lc["Lifecycle_Stage"] = _lc.apply(_lc_stage, axis=1)

    def _lc_confidence(row):
        basis = str(row["Lifecycle_Date_Basis"])
        acc = row.get("Forecast_Accuracy", np.nan)
        hist = int(row.get("Observed_Tenure_Weeks", 0) or 0)
        if basis == "Confirmed Launch Date" and hist >= 26 and pd.notna(acc) and float(acc) >= 0.90:
            return "High"
        if hist >= 52 and pd.notna(acc) and float(acc) >= 0.85:
            return "High" if basis != "Unknown" else "Medium"
        if hist >= 26:
            return "Medium"
        return "Low"

    _lc["Lifecycle_Confidence"] = _lc.apply(_lc_confidence, axis=1)

    def _lc_action(row):
        stage = str(row["Lifecycle_Stage"])
        supply = str(row.get("Forecast_Supply_Action", ""))
        if stage == "New Launch":
            return "Protect availability & track launch weekly"
        if stage == "Early Growth":
            return "Build distribution / visibility if KPI trend holds"
        if stage == "Established / Active":
            return "Maintain and optimize commercial levers"
        if stage == "Mature":
            return "Protect productivity; test price/promo/range improvements"
        if stage == "Declining":
            return "Diagnose price, promo, range duplication and demand decline"
        if stage == "Exit Review":
            return "Formal exit / replacement review"
        return "Review"

    _lc["Lifecycle_Action"] = _lc.apply(_lc_action, axis=1)

    # =========================================================
    # TOTAL CATEGORY LIFECYCLE — always full selected Store + Category
    # =========================================================
    st.markdown("## Total Category Lifecycle")
    st.caption(
        "This top section always shows the complete selected Store + Category. "
        "Brand / SKU / Stage filters below do not change these totals."
    )

    _total = _lc.copy()
    _total_counts = _total["Lifecycle_Stage"].value_counts()
    _total_skus = int(len(_total))

    _tot_rev = pd.to_numeric(_total["Weekly_Revenue"], errors="coerce").fillna(0).clip(lower=0)
    _tot_rev_sum = float(_tot_rev.sum())
    if _tot_rev_sum > 0:
        _tot_w = _tot_rev / _tot_rev_sum
    else:
        _tot_w = pd.Series(np.full(len(_total), 1.0 / max(len(_total), 1)), index=_total.index)

    def _tot_rwavg(col):
        vals = pd.to_numeric(_total[col], errors="coerce")
        valid = vals.notna()
        if not valid.any():
            return np.nan
        w = _tot_w[valid]
        if float(w.sum()) <= 0:
            return float(vals[valid].mean())
        w = w / w.sum()
        return float((vals[valid] * w).sum())

    _tot_weekly_rev = float(pd.to_numeric(_total["Weekly_Revenue"], errors="coerce").fillna(0).sum())
    _tot_weekly_margin = float(pd.to_numeric(_total["Weekly_Margin"], errors="coerce").fillna(0).sum())
    _tot_margin_pct = (_tot_weekly_margin / _tot_weekly_rev) if _tot_weekly_rev > 0 else np.nan
    _tot_growth = _tot_rwavg("Composite_Sales_Growth")
    _tot_forecast_accuracy = _tot_rwavg("Forecast_Accuracy")

    _tot_forecast_units = float(
        pd.to_numeric(_total["Forecast_Weekly_Demand"], errors="coerce").fillna(0).sum()
    )
    _tot_baseline_units = float(
        pd.to_numeric(_total["Baseline_Weekly_Demand"], errors="coerce").fillna(0).sum()
    )
    _tot_forecast_delta = (
        _tot_forecast_units / _tot_baseline_units - 1.0
        if _tot_baseline_units > 0 else np.nan
    )

    _tot_stock_risk = int(
        _total["Forecast_Supply_Action"].isin(
            ["Urgent — OOS Before ETA", "Order Now / Expedite"]
        ).sum()
    )
    _tot_decline_exit = int(
        _total["Lifecycle_Stage"].isin(["Declining","Exit Review"]).sum()
    )

    _stage_order = ["New Launch","Early Growth","Established / Active","Mature","Declining","Exit Review"]
    _dominant_stage = "—"
    if not _total_counts.empty:
        _max_count = int(_total_counts.max())
        _dominants = [s for s in _stage_order if int(_total_counts.get(s, 0)) == _max_count]
        _dominant_stage = _dominants[0] if _dominants else str(_total_counts.index[0])

    _growth_share = (
        float(_total_counts.get("New Launch", 0) + _total_counts.get("Early Growth", 0))
        / max(_total_skus, 1)
    )
    _mature_share = float(_total_counts.get("Mature", 0)) / max(_total_skus, 1)
    _decline_share = (
        float(_total_counts.get("Declining", 0) + _total_counts.get("Exit Review", 0))
        / max(_total_skus, 1)
    )

    if _decline_share >= 0.30:
        _category_profile = "Decline Risk"
        _category_action = "Refresh / rationalise portfolio and investigate decline drivers"
    elif _growth_share >= 0.30:
        _category_profile = "Growth-led"
        _category_action = "Protect launches and scale proven growth SKUs"
    elif _mature_share >= 0.50:
        _category_profile = "Mature-led"
        _category_action = "Protect productivity; optimise pricing, promo and range"
    elif _dominant_stage == "Established / Active":
        _category_profile = "Established / Active-led"
        _category_action = "Maintain portfolio and optimise established / active SKUs"
    else:
        _category_profile = "Mixed"
        _category_action = "Balance growth, productivity and rationalisation actions"

    _t1,_t2,_t3,_t4,_t5,_t6 = st.columns(6)
    _t1.metric("Store", str(store))
    _t2.metric("Category", str(category))
    _t3.metric("Total SKUs", _total_skus)
    _t4.metric("Category Profile", _category_profile)
    _t5.metric("Dominant Stage", _dominant_stage)
    _t6.metric("Declining / Exit", _tot_decline_exit)

    st.markdown("### Total Lifecycle Mix")
    _m1,_m2,_m3,_m4,_m5,_m6 = st.columns(6)
    _m1.metric("New Launch", int(_total_counts.get("New Launch", 0)))
    _m2.metric("Early Growth", int(_total_counts.get("Early Growth", 0)))
    _m3.metric("Established / Active", int(_total_counts.get("Established / Active", 0)))
    _m4.metric("Mature", int(_total_counts.get("Mature", 0)))
    _m5.metric("Declining", int(_total_counts.get("Declining", 0)))
    _m6.metric("Exit Review", int(_total_counts.get("Exit Review", 0)))

    _p1,_p2,_p3,_p4,_p5,_p6 = st.columns(6)
    _p1.metric("Weekly Revenue", f"€{_tot_weekly_rev:,.0f}")
    _p2.metric("Weekly Gross Margin", f"€{_tot_weekly_margin:,.0f}")
    _p3.metric("Margin %", "—" if pd.isna(_tot_margin_pct) else f"{_tot_margin_pct:.1%}")
    _p4.metric("Sales Growth", "—" if pd.isna(_tot_growth) else f"{_tot_growth:+.1%}")
    _p5.metric(
        "Forecast vs Baseline",
        "—" if pd.isna(_tot_forecast_delta) else f"{_tot_forecast_delta:+.1%}"
    )
    _p6.metric(
        "Forecast Accuracy",
        "—" if pd.isna(_tot_forecast_accuracy) else f"{_tot_forecast_accuracy:.1%}"
    )

    st.info(
        f"**Category lifecycle direction:** {_category_action}\n\n"
        f"**Stock-risk SKUs:** {_tot_stock_risk}"
    )

    # =========================================================
    # FILTERED SKU ANALYSIS
    # =========================================================
    st.markdown("## SKU Lifecycle Analysis")
    st.caption(
        "Use these filters only to investigate specific brands, SKUs or lifecycle stages. "
        "They do not change the Total Category Lifecycle above."
    )

    _lc["_SKU_Product_Label"] = _lc["SKU"].astype(str) + " — " + _lc["Product"].astype(str)

    _lf1,_lf2,_lf3 = st.columns([1.0, 1.6, 1.0])
    with _lf1:
        _lc_brand_filter = st.multiselect(
            "Brand filter",
            sorted(_lc["Brand"].dropna().astype(str).unique().tolist()),
            key=f"lc_brand_{store}_{category}"
        )
    with _lf2:
        _lc_sku_filter = st.multiselect(
            "SKU / Product filter",
            _lc.sort_values(["SKU","Product"])["_SKU_Product_Label"].drop_duplicates().tolist(),
            key=f"lc_sku_{store}_{category}"
        )
    with _lf3:
        _lc_stage_filter = st.multiselect(
            "Lifecycle stage",
            ["New Launch","Early Growth","Established / Active","Mature","Declining","Exit Review"],
            key=f"lc_stage_{store}_{category}"
        )

    _lc_view = _lc.copy()
    if _lc_brand_filter:
        _lc_view = _lc_view[_lc_view["Brand"].astype(str).isin(_lc_brand_filter)]
    if _lc_sku_filter:
        _lc_view = _lc_view[_lc_view["_SKU_Product_Label"].isin(_lc_sku_filter)]
    if _lc_stage_filter:
        _lc_view = _lc_view[_lc_view["Lifecycle_Stage"].isin(_lc_stage_filter)]

    if _lc_brand_filter or _lc_sku_filter or _lc_stage_filter:
        _fc = _lc_view["Lifecycle_Stage"].value_counts()
        _f1,_f2,_f3,_f4,_f5,_f6,_f7 = st.columns(7)
        _f1.metric("Filtered SKUs", len(_lc_view))
        _f2.metric("New Launch", int(_fc.get("New Launch", 0)))
        _f3.metric("Early Growth", int(_fc.get("Early Growth", 0)))
        _f4.metric("Established / Active", int(_fc.get("Established / Active", 0)))
        _f5.metric("Mature", int(_fc.get("Mature", 0)))
        _f6.metric("Declining", int(_fc.get("Declining", 0)))
        _f7.metric("Exit Review", int(_fc.get("Exit Review", 0)))

    st.markdown("### SKU Lifecycle Table")
    st.caption(
        "Lifecycle stage is inferred when Launch_Date is unavailable. "
        "First Observed Week is not presented as a confirmed launch date."
    )

    _lc_show = _lc_view[[
        "SKU","Product","Lifecycle_Stage","Lifecycle_Confidence","Brand",
        "Lifecycle_Date_Basis","Confirmed_Launch_Date","First_Observed_Week",
        "Observed_Tenure_Weeks","Weeks_Since_Reference",
        "First_4W_Avg_Units","Recent_4W_Avg_Units","Launch_Ramp_vs_First4W",
        "Composite_Sales_Growth","Forecast_Weekly_Demand","Forecast_Delta_vs_Baseline",
        "Forecast_Accuracy","Gross_Margin_Pct","Forecast_Stock_Cover_Weeks",
        "Forecast_Supply_Action","Strategic_Priority","Lifecycle_Action"
    ]].copy()

    _lc_show = _lc_show.rename(columns={
        "Lifecycle_Stage":"Stage",
        "Lifecycle_Confidence":"Confidence",
        "Lifecycle_Date_Basis":"Date Basis",
        "Confirmed_Launch_Date":"Launch Date",
        "First_Observed_Week":"First Observed Week",
        "Observed_Tenure_Weeks":"Observed Tenure (w)",
        "Weeks_Since_Reference":"Weeks Since Launch/Observed",
        "First_4W_Avg_Units":"First 4W Avg Units",
        "Recent_4W_Avg_Units":"Recent 4W Avg Units",
        "Launch_Ramp_vs_First4W":"Change vs First Observed 4W",
        "Composite_Sales_Growth":"Sales Growth",
        "Forecast_Weekly_Demand":"P50 Forecast Units/Wk",
        "Forecast_Delta_vs_Baseline":"Forecast vs Baseline",
        "Forecast_Accuracy":"Forecast Accuracy",
        "Gross_Margin_Pct":"Margin %",
        "Forecast_Stock_Cover_Weeks":"Forecast Stock Cover",
        "Forecast_Supply_Action":"Supply Action",
        "Strategic_Priority":"Strategic Priority",
        "Lifecycle_Action":"Recommended Lifecycle Action",
    })

    def _lc_stage_style(value):
        styles = {
            "New Launch": "background-color:#ede9fe;color:#5b21b6;font-weight:700;",
            "Early Growth": "background-color:#dbeafe;color:#1d4ed8;font-weight:700;",
            "Established / Active": "background-color:#dcfce7;color:#166534;font-weight:700;",
            "Mature": "background-color:#e0f2fe;color:#075985;font-weight:700;",
            "Declining": "background-color:#fef3c7;color:#92400e;font-weight:700;",
            "Exit Review": "background-color:#fee2e2;color:#991b1b;font-weight:700;",
        }
        return styles.get(str(value), "")

    _lc_fmt = {
        "Launch Date": lambda x: "—" if pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d"),
        "First Observed Week": lambda x: "—" if pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d"),
        "Observed Tenure (w)":"{:,.0f}",
        "Weeks Since Launch/Observed": lambda x: "—" if pd.isna(x) else f"{int(x)}",
        "First 4W Avg Units": lambda x: "—" if pd.isna(x) else f"{x:,.1f}",
        "Recent 4W Avg Units": lambda x: "—" if pd.isna(x) else f"{x:,.1f}",
        "Change vs First Observed 4W": lambda x: "—" if pd.isna(x) else f"{x:+.1%}",
        "Sales Growth": lambda x: "—" if pd.isna(x) else f"{x:+.1%}",
        "P50 Forecast Units/Wk":"{:,.1f}",
        "Forecast vs Baseline": lambda x: "—" if pd.isna(x) else f"{x:+.1%}",
        "Forecast Accuracy": lambda x: "—" if pd.isna(x) else f"{x:.1%}",
        "Margin %":"{:.1%}",
        "Forecast Stock Cover": lambda x: "—" if pd.isna(x) else f"{x:.2f} w",
        "Strategic Priority":"{:.2f}",
    }
    _lc_styled = _lc_show.style.format(_lc_fmt)
    if "Stage" in _lc_show.columns:
        _lc_styled = _lc_styled.map(_lc_stage_style, subset=["Stage"])

    st.dataframe(_lc_styled, width="stretch", hide_index=True)

    _lc_export = _lc_show.copy()
    _lc_xlsx = dataframe_to_xlsx_bytes(_lc_export, sheet_name="Lifecycle NPD")
    st.download_button(
        "⬇ Download Lifecycle / NPD (.xlsx)",
        data=_lc_xlsx,
        file_name=f"{store}_{category}_lifecycle_npd.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"download_lifecycle_{store}_{category}",
    )

    st.markdown("## SKU Lifecycle Detail")
    if _lc_view.empty:
        st.info("No SKU is available under the current filters.")
    else:
        _lc_detail_options = _lc_view.sort_values(["Lifecycle_Stage","SKU"])["_SKU_Product_Label"].drop_duplicates().tolist()
        _lc_detail_label = st.selectbox(
            "SKU Lifecycle Detail",
            _lc_detail_options,
            key=f"lc_detail_{store}_{category}"
        )
        _ld = _lc[_lc["_SKU_Product_Label"] == _lc_detail_label].iloc[0]

        _d1,_d2,_d3,_d4,_d5,_d6 = st.columns(6)
        _d1.metric("Category", str(category))
        _d2.metric("SKU", str(_ld["SKU"]))
        _d3.metric("Stage", str(_ld["Lifecycle_Stage"]))
        _d4.metric("Confidence", str(_ld["Lifecycle_Confidence"]))
        _d5.metric("Observed Tenure", f"{int(_ld['Observed_Tenure_Weeks'])} weeks")
        _d6.metric(
            "Forecast Accuracy",
            "—" if pd.isna(_ld["Forecast_Accuracy"]) else f"{float(_ld['Forecast_Accuracy']):.1%}"
        )
        st.caption(
            f"Product: {_ld['Product']} · Brand: {_ld['Brand']} · "
            f"Strategic Priority: {float(_ld['Strategic_Priority']):.2f}"
        )

        _date_text = (
            pd.Timestamp(_ld["Confirmed_Launch_Date"]).strftime("%Y-%m-%d")
            if pd.notna(_ld["Confirmed_Launch_Date"])
            else "Not available"
        )
        _first_text = (
            pd.Timestamp(_ld["First_Observed_Week"]).strftime("%Y-%m-%d")
            if pd.notna(_ld["First_Observed_Week"])
            else "Not available"
        )
        st.info(
            f"**Date basis:** {_ld['Lifecycle_Date_Basis']}\n\n"
            f"**Launch Date:** {_date_text}\n\n"
            f"**First Observed Week:** {_first_text}\n\n"
            f"**Recommended action:** {_ld['Lifecycle_Action']}"
        )

        _c1,_c2,_c3,_c4 = st.columns(4)
        _c1.metric("Sales Growth", f"{float(_ld['Composite_Sales_Growth']):+.1%}")
        _c2.metric("Forecast vs Baseline", f"{float(_ld['Forecast_Delta_vs_Baseline']):+.1%}")
        _ramp_label = (
            "Launch Ramp vs First 4W"
            if str(_ld["Lifecycle_Date_Basis"]) in ["Confirmed Launch Date", "First Observed Week (inferred)"]
            else "Change vs First Observed 4W"
        )
        _c3.metric(
            _ramp_label,
            "—" if pd.isna(_ld["Launch_Ramp_vs_First4W"]) else f"{float(_ld['Launch_Ramp_vs_First4W']):+.1%}"
        )
        _c4.metric("Margin %", f"{float(_ld['Gross_Margin_Pct']):.1%}")

    with st.expander("Lifecycle stage logic"):
        st.markdown(
            """
**Date hierarchy**
1. `Launch_Date` when supplied — confirmed.
2. Otherwise `First Observed Week` — inferred only when the SKU appears clearly after the historical dataset begins.
3. If the SKU is already present near the start of available history, the true launch date is treated as unknown.

**Stages**
- **New Launch:** confirmed/inferred launch within 8 weeks.
- **Early Growth:** confirmed/inferred launch within 9–26 weeks.
- **Established / Active:** active product without a stronger mature/decline signal.
- **Mature:** at least 52 observed weeks with broadly stable growth and forecast.
- **Declining:** material negative historical growth or negative forecast direction.
- **Exit Review:** severe decline + weak sales/margin + no strong strategic protection.

These are decision-support stages, not accounting or master-data lifecycle statuses.
"""
        )

    st.caption(
        "V5.9.22 does not require Launch_Date. When you obtain true launch dates later, add an optional Launch_Date column "
        "to current Planogram Data and the workspace will use it automatically."
    )
    st.stop()


# Working-capital and supplier detail lives here, not on Planogram.
# =========================================================

# =========================================================
# V5.9.57 SUPPLIER 360 / JBP: invoice spend is NOT estimated COGS
# =========================================================

def sjb_normalize_book_sheet(frame, kind):
    """Normalize uploaded ledger, reject ambiguous monetary definitions."""
    base_cols = (["Supplier", "Document_Date", "Transaction_Type", "Net_Amount_EUR",
                  "Document_ID", "Store", "Category", "SKU", "Ordered_Units",
                  "Delivered_Units", "Delivery_On_Time"] if kind == "purchases" else
                 ["Supplier", "Funding_Date", "Funding_Type", "Funding_Status",
                  "Funding_Amount_EUR", "Store", "Category", "SKU", "Agreement_ID", "Notes"])
    if frame is None or frame.empty:
        return pd.DataFrame(columns=base_cols)
    out = frame.copy()
    out.columns = [str(c).strip() for c in out.columns]
    needed = {"Supplier", "Document_Date", "Transaction_Type", "Net_Amount_EUR"} if kind == "purchases" else {"Supplier", "Funding_Date", "Funding_Status", "Funding_Amount_EUR"}
    missing = needed - set(out.columns)
    if missing:
        raise ValueError(f"{kind}: missing required columns {', '.join(sorted(missing))}. Download the input template.")
    for c in base_cols:
        if c not in out.columns:
            out[c] = np.nan if c in ("Ordered_Units", "Delivered_Units", "Delivery_On_Time") else ""
    out = out[base_cols].copy()
    out["Supplier"] = out["Supplier"].fillna("").astype(str).str.strip()
    out = out[out["Supplier"].ne("")].copy()
    amount_col = "Net_Amount_EUR" if kind == "purchases" else "Funding_Amount_EUR"
    invalid_amount = pd.to_numeric(out[amount_col], errors="coerce").isna()
    if invalid_amount.any():
        raise ValueError(f"{kind}: {int(invalid_amount.sum())} row(s) have invalid {amount_col}; correct before upload.")
    out[amount_col] = pd.to_numeric(out[amount_col], errors="raise").astype(float)
    date_col = "Document_Date" if kind == "purchases" else "Funding_Date"
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    if out[date_col].isna().any():
        raise ValueError(f"{kind}: date is missing or invalid on {int(out[date_col].isna().sum())} row(s).")
    for c in ("Store", "Category", "SKU"):
        out[c] = out[c].fillna("").astype(str).str.strip()
    if kind == "purchases":
        out["Transaction_Type"] = out["Transaction_Type"].fillna("").astype(str).str.strip()
        valid_types = {"Invoice", "Purchase Order", "Credit Note"}
        if not out["Transaction_Type"].isin(valid_types).all():
            raise ValueError("Purchases: Transaction_Type must be Invoice, Purchase Order or Credit Note.")
        if (out.loc[out["Transaction_Type"].eq("Credit Note"), "Net_Amount_EUR"] > 0).any():
            raise ValueError("Purchases: Credit Note amounts must be negative.")
        if (out.loc[out["Transaction_Type"].isin(["Invoice", "Purchase Order"]), "Net_Amount_EUR"] < 0).any():
            raise ValueError("Purchases: negative invoices/orders need a Credit Note entry.")
        for c in ("Ordered_Units", "Delivered_Units"):
            out[c] = pd.to_numeric(out[c], errors="coerce")
            if (out[c].dropna() < 0).any():
                raise ValueError(f"Purchases: {c} cannot be negative.")
        def delivery_flag(v):
            if pd.isna(v) or str(v).strip() == "": return np.nan
            if str(v).strip().lower() in ("true", "yes", "1", "on time", "on-time"): return 1.0
            if str(v).strip().lower() in ("false", "no", "0", "late"): return 0.0
            raise ValueError(f"Purchases: unrecognized Delivery_On_Time: {v}")
        out["Delivery_On_Time"] = out["Delivery_On_Time"].map(delivery_flag)
    else:
        out["Funding_Status"] = out["Funding_Status"].fillna("").astype(str).str.strip()
        allowed = {"Requested", "Confirmed", "Received", "Rejected"}
        if not out["Funding_Status"].isin(allowed).all():
            raise ValueError("Funding: Funding_Status must be Requested, Confirmed, Received or Rejected.")
        if (out["Funding_Amount_EUR"] < 0).any():
            raise ValueError("Funding: Funding_Amount_EUR must be a nonnegative TOTAL EUR amount (not €/unit).")
    out["_Supplier_Key"] = out["Supplier"].str.casefold()
    return out




def sjb_normalize_profiles(frame):
    fields=["Supplier", "Country", "Contact_Name", "Contact_Email", "MOQ_Units",
            "Contract_Expiry", "Certifications", "Quality_Issues",
            "Returns_Units", "Supplier_Risk_Notes", "JBP_Status"]
    if frame is None or frame.empty:
        return pd.DataFrame(columns=fields+["_Supplier_Key"])
    x=frame.copy()
    x.columns=[str(c).strip() for c in x.columns]
    if "Supplier" not in x:
        raise ValueError("Supplier Profile: missing Supplier column.")
    for field in fields:
        if field not in x: x[field]=""
    x=x[fields].copy()
    x["Supplier"]=x["Supplier"].fillna("").astype(str).str.strip()
    x=x[x["Supplier"].ne("")].copy()
    x["_Supplier_Key"]=x["Supplier"].str.casefold()
    x=x.drop_duplicates("_Supplier_Key",keep="last")
    return x

def sjb_scope_ledger(frame, store, category, date_from=None, date_to=None, date_col="Document_Date"):
    """Explicit blank scope values mean unallocated: don't allocate to every store/category."""
    if frame is None or frame.empty:
        return frame.copy() if frame is not None else pd.DataFrame()
    out = frame.copy()
    if store != "All Stores":
        out = out[out["Store"].eq(str(store))]
    if category != "All Categories":
        out = out[out["Category"].eq(str(category))]
    if date_from is not None:
        out = out[out[date_col] >= pd.Timestamp(date_from)]
    if date_to is not None:
        out = out[out[date_col] <= pd.Timestamp(date_to)]
    return out.copy()


def sjb_build_supplier_scorecard(snapshot, purchases, funding, store="All Stores", category="All Categories", weeks=13):
    """COGS proxy, actual invoices, POs, and funding status are separate metrics.

    Gross profit is ex-VAT sales minus ex-VAT purchase cost; funding is *not*
    silently included in baseline GP. Purchase and rebate amounts are transaction
    ledger totals, not extrapolated from snapshot data.
    """
    snap = snapshot.copy()
    if store != "All Stores": snap = snap[snap["Store"].astype(str).eq(str(store))]
    if category != "All Categories": snap = snap[snap["Category"].astype(str).eq(str(category))]
    if not snap.empty:
        snap["Supplier"] = snap["Supplier"].fillna("").astype(str).str.strip()
        snap["_Supplier_Key"] = snap["Supplier"].str.casefold()
        for col in ("Weekly_Units", "Unit_Price", "Unit_Cost", "Current_Stock_Units", "Payment_Term_Days", "Lead_Time_Days"):
            snap[col] = pd.to_numeric(snap[col], errors="coerce").fillna(0).clip(lower=0)
        snap["Sales_Weekly_EUR"] = snap["Weekly_Units"] * snap["Unit_Price"]
        snap["COGS_Weekly_EUR"] = snap["Weekly_Units"] * snap["Unit_Cost"]
        snap["GP_Weekly_EUR"] = snap["Sales_Weekly_EUR"] - snap["COGS_Weekly_EUR"]
        snap["Stock_Cost_EUR"] = snap["Current_Stock_Units"] * snap["Unit_Cost"]
        snap["Term_Weight"] = snap["Stock_Cost_EUR"].clip(lower=0)
    p = purchases.copy() if purchases is not None else pd.DataFrame()
    f = funding.copy() if funding is not None else pd.DataFrame()
    labels = {}
    for block in (snap, p, f):
        if not block.empty:
            for _, rr in block[["_Supplier_Key", "Supplier"]].drop_duplicates().iterrows():
                labels.setdefault(str(rr["_Supplier_Key"]), str(rr["Supplier"]))
    if not labels:
        return pd.DataFrame()
    rows=[]
    for supplier_key, supplier_label in labels.items():
        sg = snap[snap["_Supplier_Key"].eq(supplier_key)] if not snap.empty else snap
        pg = p[p["_Supplier_Key"].eq(supplier_key)] if not p.empty else p
        fg = f[f["_Supplier_Key"].eq(supplier_key)] if not f.empty else f
        week_sales = float(sg["Sales_Weekly_EUR"].sum()) if len(sg) else 0.
        week_cogs = float(sg["COGS_Weekly_EUR"].sum()) if len(sg) else 0.
        week_gp = week_sales - week_cogs
        stock = float(sg["Stock_Cost_EUR"].sum()) if len(sg) else 0.
        invoices = float(pg.loc[pg["Transaction_Type"].isin(["Invoice", "Credit Note"]), "Net_Amount_EUR"].sum()) if len(pg) else 0.
        purchase_orders = float(pg.loc[pg["Transaction_Type"].eq("Purchase Order"), "Net_Amount_EUR"].sum()) if len(pg) else 0.
        planned = float(fg.loc[fg["Funding_Status"].eq("Requested"), "Funding_Amount_EUR"].sum()) if len(fg) else 0.
        confirmed = float(fg.loc[fg["Funding_Status"].eq("Confirmed"), "Funding_Amount_EUR"].sum()) if len(fg) else 0.
        received = float(fg.loc[fg["Funding_Status"].eq("Received"), "Funding_Amount_EUR"].sum()) if len(fg) else 0.
        delivery_rows = pg[pg["Transaction_Type"].eq("Invoice")] if len(pg) else pg
        delivery_flags = delivery_rows["Delivery_On_Time"].dropna() if len(delivery_rows) else pd.Series(dtype=float)
        with_both = delivery_rows.dropna(subset=["Ordered_Units", "Delivered_Units"]) if len(delivery_rows) else pd.DataFrame()
        with_both = with_both[with_both["Ordered_Units"] > 0] if len(with_both) else with_both
        fill_rate = (float(with_both["Delivered_Units"].sum())/float(with_both["Ordered_Units"].sum())) if len(with_both) else np.nan
        weights=sg["Term_Weight"] if len(sg) else pd.Series(dtype=float)
        def wavg(col):
            if not len(sg): return np.nan
            return float(np.average(sg[col],weights=weights)) if weights.sum()>0 else float(sg[col].mean())
        rows.append({
            "Supplier":supplier_label, "_Supplier_Key":supplier_key,
            "SKU Count":int(sg[["Category","SKU"]].drop_duplicates().shape[0]) if len(sg) else 0,
            "Stores Carrying":int(sg["Store"].nunique()) if len(sg) else 0,
            "Weekly Net Sales EUR":week_sales,"Weekly COGS EUR":week_cogs,
            "Weekly Gross Profit EUR":week_gp,
            "Gross Margin %":100*week_gp/week_sales if week_sales>0 else np.nan,
            "Est COGS %dW EUR"%int(weeks):week_cogs*float(weeks),
            "Actual Invoice Spend EUR":invoices,
            "Purchase Orders EUR":purchase_orders,
            "Funding Requested EUR":planned,
            "Funding Confirmed EUR":confirmed,
            "Funding Received EUR":received,
            "Purchase Invoice Count":int(pg["Transaction_Type"].eq("Invoice").sum()) if len(pg) else 0,
            "On-time Delivery %":100*float(delivery_flags.mean()) if len(delivery_flags) else np.nan,
            "Delivered / Ordered %":100*fill_rate if np.isfinite(fill_rate) else np.nan,
            "Inventory Cost EUR":stock,
            "Payment Term Days":wavg("Payment_Term_Days"),
            "Lead Time Days":wavg("Lead_Time_Days"),
            "Stock Cover Weeks":stock/week_cogs if week_cogs>0 else np.nan,
        })
    report=pd.DataFrame(rows)
    all_sales=float(report["Weekly Net Sales EUR"].sum())
    all_gp=float(report["Weekly Gross Profit EUR"].sum())
    all_invoices=float(report["Actual Invoice Spend EUR"].sum())
    report["Sales Share %"]=100*report["Weekly Net Sales EUR"]/all_sales if all_sales>0 else np.nan
    report["GP Contribution %"]=100*report["Weekly Gross Profit EUR"]/all_gp if all_gp>0 else np.nan
    report["Actual Purchase Share %"]=100*report["Actual Invoice Spend EUR"]/all_invoices if all_invoices>0 else np.nan
    report["Received Funding / Invoice Spend %"]=np.where(
        report["Actual Invoice Spend EUR"]>0,
        report["Funding Received EUR"] / report["Actual Invoice Spend EUR"] * 100.,np.nan)
    report["Funding Pipeline EUR"]=report["Funding Requested EUR"]+report["Funding Confirmed EUR"]
    report["Invoice Evidence"]=np.where(report["Purchase Invoice Count"]>0,"Invoice supplied","No invoice data")
    rank_key="Actual Invoice Spend EUR" if report["Purchase Invoice Count"].sum()>0 else "Est COGS %dW EUR"%int(weeks)
    report=report.sort_values([rank_key,"Supplier"],ascending=[False,True]).reset_index(drop=True)
    report.insert(0,"Spend Rank",range(1,len(report)+1))
    report["Rank Basis"]="Actual invoices" if rank_key == "Actual Invoice Spend EUR" else "Estimated COGS proxy (NOT purchases)"
    return report


def sjb_xlsx_report(tables):
    output=BytesIO()
    with pd.ExcelWriter(output,engine="xlsxwriter") as wr:
        for name,frame in tables.items():
            data=frame.drop(columns=["_Supplier_Key"],errors="ignore").copy()
            data.to_excel(wr,sheet_name=name[:31],index=False)
            ws=wr.sheets[name[:31]]
            header_fmt=wr.book.add_format({"bold":True,"font_color":"white","bg_color":"#17365D","text_wrap":True,"valign":"vcenter"})
            money_fmt=wr.book.add_format({"num_format":'€#,##0;[Red](€#,##0);–'})
            pct_fmt=wr.book.add_format({"num_format":'0.0"%";[Red](0.0"%");–'})
            ws.freeze_panes(1,0)
            if len(data.columns):
                ws.autofilter(0,0,len(data),len(data.columns)-1)
                for i,col in enumerate(data.columns):
                    ws.write(0,i,str(col),header_fmt)
                    width=min(38,max(16,len(str(col))+2))
                    fmt=pct_fmt if '%' in str(col) else (money_fmt if 'EUR' in str(col) else None)
                    ws.set_column(i,i,width,fmt)
            ws.set_row(0,34)
    return output.getvalue()


def sjb_load_input_workbook(upload):
    if upload is None:
        return sjb_normalize_book_sheet(None,"purchases"),sjb_normalize_book_sheet(None,"funding"),sjb_normalize_profiles(None)
    workbook=pd.read_excel(BytesIO(upload.getvalue()),sheet_name=None)
    purchase=next((v for k,v in workbook.items() if k.casefold().strip()=="purchases"),None)
    funding=next((v for k,v in workbook.items() if k.casefold().strip()=="funding"),None)
    profiles=next((v for k,v in workbook.items() if k.casefold().strip()=="supplier profile"),None)
    if purchase is None and funding is None and profiles is None:
        raise ValueError("Excel must contain Purchases and/or Funding worksheets (see input template).")
    return sjb_normalize_book_sheet(purchase,"purchases"),sjb_normalize_book_sheet(funding,"funding"),sjb_normalize_profiles(profiles)



def sjb_template_xlsx():
    """Editable transaction template. Sheets are intentionally blank to prevent demo values being imported."""
    purchase_cols=["Supplier", "Document_Date", "Transaction_Type", "Net_Amount_EUR",
        "Document_ID", "Store", "Category", "SKU", "Ordered_Units", "Delivered_Units", "Delivery_On_Time"]
    funding_cols=["Supplier", "Funding_Date", "Funding_Type", "Funding_Status",
        "Funding_Amount_EUR", "Store", "Category", "SKU", "Agreement_ID", "Notes"]
    profile_cols=["Supplier", "Country", "Contact_Name", "Contact_Email", "MOQ_Units", "Contract_Expiry", "Certifications", "Quality_Issues", "Returns_Units", "Supplier_Risk_Notes", "JBP_Status"]
    readme=pd.DataFrame([
        ("Purchases", "Invoice or Credit Note only counts as actual invoice spend; Purchase Order is separate commitment."),
        ("Purchases", "Net_Amount_EUR: ex-VAT amount in EUR; Credit Note uses a negative amount."),
        ("Funding", "Funding_Amount_EUR: TOTAL supplier support value in EUR, NOT per-unit."),
        ("Funding", "Each agreement is one row at its CURRENT status only: Requested/Confirmed/Received/Rejected."),
        ("Both", "Store and Category must be filled for filtered allocations; leave blank for company-level unallocated."),
        ("Both", "Document_Date / Funding_Date format: YYYY-MM-DD."),
        ("Both", "Don't include sample/demo suppliers in your actual upload."),
    ],columns=["Sheet","Rule"] )
    return sjb_xlsx_report({"Purchases":pd.DataFrame(columns=purchase_cols),
                           "Funding":pd.DataFrame(columns=funding_cols),
                           "Supplier Profile":pd.DataFrame(columns=profile_cols),
                           "Instructions":readme})



def sjb_read_annual_book(source):
    """Read only JBP-relevant tabs; never interpret planned targets as actual purchases.

    Accept a filesystem path or an in-memory .xlsx stream. The core commercial
    snapshot is independent of the user's sidebar demo/upload selection.
    """
    with pd.ExcelFile(source) as book:
        named={str(n).strip().casefold():n for n in book.sheet_names}
        def sheet(name):
            real=named.get(name.casefold())
            return book.parse(real) if real is not None else pd.DataFrame()
        snap=sheet("Planogram Data")
        required={"Store","Category","SKU","Supplier","Weekly_Units","Unit_Price","Unit_Cost",
                  "Current_Stock_Units","Payment_Term_Days","Lead_Time_Days"}
        missing=required-set(snap.columns)
        if missing:
            raise ValueError("Annual JBP Excel: Planogram Data is missing " + ", ".join(sorted(missing)))
        for c in ("Product", "Brand"):
            if c not in snap.columns: snap[c]=""
        snap=snap.copy()
        for c in ("Store","Category","SKU","Supplier","Product","Brand"):
            snap[c]=snap[c].fillna("").astype(str).str.strip()
        snap=snap[(snap["Store"]!="") & (snap["Category"]!="") & (snap["SKU"]!="")].copy()
        if snap.duplicated(["Store","Category","SKU"]).any():
            raise ValueError("Annual JBP Excel: duplicate Store + Category + SKU entries in Planogram Data.")
        actions=sheet("JBP Action Plan")
        targets=sheet("JBP Targets")
        p=sjb_normalize_book_sheet(sheet("Purchases"),"purchases")
        f=sjb_normalize_book_sheet(sheet("Funding"),"funding")
        profiles=sjb_normalize_profiles(sheet("Supplier Profile"))
        historical=sheet("Supplier Data Base")
        three_year_kpi=sheet("3Y SUPPLIER KPI")
        three_year_targets=sheet("3Y JBP TARGETS")
        three_year_actions=sheet("3Y JBP ACTIONS")
        readme=sheet("Read Me")
        provenance=""
        if len(readme.columns)>=2 and not readme.empty:
            for rr in readme.itertuples(index=False,name=None):
                if str(rr[0]).strip().casefold()=="data":
                    provenance=str(rr[1]); break
        plan_year=None
        if not actions.empty and "Plan Period" in actions:
            years=pd.to_numeric(actions["Plan Period"],errors="coerce").dropna()
            if len(years): plan_year=int(years.iloc[0])
        if plan_year is None and not historical.empty and "Year" in historical:
            years=pd.to_numeric(historical["Year"],errors="coerce").dropna()
            if len(years): plan_year=int(years.iloc[0])
        return {"snapshot":snap,"purchases":p,"funding":f,"profiles":profiles,
                "actions":actions,"targets":targets,"annual_history":historical,
                "three_year_kpi":three_year_kpi,"three_year_targets":three_year_targets,
                "three_year_actions":three_year_actions,
                "provenance":provenance,"year":plan_year}


@st.cache_data(show_spinner=False, max_entries=16)
def sjb_detect_annual_upload(data_bytes):
    """Only JBP workbooks are eligible as Annual Supplier sources.

    A year-labelled file in the Historical Sales uploader is NOT automatically
    evidence of weekly historical sales; check the actual sheet structure.
    """
    try:
        with pd.ExcelFile(BytesIO(data_bytes)) as book:
            names = {str(n).strip().casefold(): n for n in book.sheet_names}
            if not {"planogram data", "jbp targets", "jbp action plan"}.issubset(names):
                return None
            actions = pd.read_excel(book, sheet_name=names["jbp action plan"], usecols=["Plan Period"], nrows=8)
            years = pd.to_numeric(actions["Plan Period"],errors="coerce").dropna()
            if not years.empty and int(years.iloc[0]) in (2024,2025,2026):
                return int(years.iloc[0])
    except Exception:
        return None
    return None


def sjb_annual_source_labels(current_uploads, historical_uploads, direct_upload, local_paths, master_path=None):
    """Return available sources and a safe recommended default for supplier/JBP.

    Priority: explicitly uploaded annual > current-sidebar annual > local 2026
    > historical-sidebar annual > most recent local.  No source is silently
    interpreted as a purchase invoice, funding payment or actual history.
    """
    sources=[]
    if direct_upload is not None:
        year=sjb_detect_annual_upload(direct_upload.getvalue())
        if year is not None:
            sources.append((f"{year} — Direct JBP upload: {direct_upload.name}",("upload",direct_upload),year,"direct"))
    for origin, uploads in (("Current Store Data",current_uploads),("Historical Sales",historical_uploads)):
        for file in (uploads or []):
            if not str(getattr(file,"name","")).lower().endswith(".xlsx"):
                continue
            year=sjb_detect_annual_upload(file.getvalue())
            if year is not None:
                sources.append((f"{year} — JBP detected in {origin}: {file.name}",("upload",file),year,"current" if origin == "Current Store Data" else "history"))
    for year, path in local_paths.items():
        if path.is_file():
            sources.append((f"{year} — Annual JBP Excel in Planogram folder",("path",path),year,"local"))
    if master_path is not None and master_path.is_file():
        master_year=sjb_detect_annual_upload(master_path.read_bytes())
        if master_year is not None:
            sources.append((f"{master_year} — 2024–2026 MASTER Supplier/JBP Excel in Planogram folder",
                            ("path",master_path),master_year,"master"))
    scores={"direct":6,"master":5,"current":4,"local":3,"history":2}
    recommended=max(sources,key=lambda entry:(entry[3]=="direct",entry[3]=="master",entry[2]==2026,scores[entry[3]],entry[2]))[0] if sources else "Current Store Data (sidebar)"
    return sources,recommended


def sjb_filter_jbp_frame(frame, supplier_names):
    if frame is None or frame.empty or "Supplier" not in frame.columns:
        return frame.copy() if frame is not None else pd.DataFrame()
    keys={str(s).strip().casefold() for s in supplier_names}
    return frame[frame["Supplier"].fillna("").astype(str).str.strip().str.casefold().isin(keys)].copy()

# =========================================================
# V5.9.62 — TRACEABLE SUPPLIER JBP QA / WHAT-IF LAB
# Core values come from SKU-level row arithmetic and scoped transaction ledgers.
# Scenario assumptions are NOT learned from DEMO histories or auto-approved targets.
# =========================================================
def sjb_audit_supplier(snapshot, purchases, funding, score_row, supplier):
    """Recalculate one supplier from individual source rows, retaining evidence gaps.

    Caller supplies the *same selected scope and transaction dates* as the scorecard.
    The audit independently aggregates source rows and checks the display values.
    """
    key=str(supplier).strip().casefold()
    snap=snapshot[snapshot["Supplier"].fillna("").astype(str).str.strip().str.casefold().eq(key)].copy()
    purch=purchases[purchases["Supplier"].fillna("").astype(str).str.strip().str.casefold().eq(key)].copy()
    funds=funding[funding["Supplier"].fillna("").astype(str).str.strip().str.casefold().eq(key)].copy()
    for column in ("Weekly_Units","Unit_Price","Unit_Cost","Current_Stock_Units"):
        snap[column]=pd.to_numeric(snap[column],errors="coerce").fillna(0).clip(lower=0)
    snap["Weekly Sales EUR"]=snap["Weekly_Units"]*snap["Unit_Price"]
    snap["Weekly COGS EUR"]=snap["Weekly_Units"]*snap["Unit_Cost"]
    snap["Weekly GP EUR"]=snap["Weekly Sales EUR"]-snap["Weekly COGS EUR"]
    snap["Margin %"]=np.where(snap["Weekly Sales EUR"]>0,100*snap["Weekly GP EUR"]/snap["Weekly Sales EUR"],np.nan)
    snap["Stock Cost EUR"]=snap["Current_Stock_Units"]*snap["Unit_Cost"]
    sales=float(snap["Weekly Sales EUR"].sum())
    cogs=float(snap["Weekly COGS EUR"].sum())
    gp=float(snap["Weekly GP EUR"].sum())
    inventory=float(snap["Stock Cost EUR"].sum())
    invoice_rows=purch[purch["Transaction_Type"].isin(["Invoice","Credit Note"])]
    po_rows=purch[purch["Transaction_Type"].eq("Purchase Order")]
    invoices=float(invoice_rows["Net_Amount_EUR"].sum()) if not invoice_rows.empty else np.nan
    purchase_orders=float(po_rows["Net_Amount_EUR"].sum()) if not po_rows.empty else np.nan
    def fund_value(status):
        rows=funds[funds["Funding_Status"].eq(status)]
        return float(rows["Funding_Amount_EUR"].sum()) if not rows.empty else np.nan
    calculated={
        "Weekly Net Sales EUR":sales,
        "Weekly COGS EUR":cogs,
        "Weekly Gross Profit EUR":gp,
        "Gross Margin %":100*gp/sales if sales>0 else np.nan,
        "Inventory Cost EUR":inventory,
        "Actual Invoice Spend EUR":invoices,
        "Purchase Orders EUR":purchase_orders,
        "Funding Requested EUR":fund_value("Requested"),
        "Funding Confirmed EUR":fund_value("Confirmed"),
        "Funding Received EUR":fund_value("Received"),
    }
    checks=[]
    for metric,expected in calculated.items():
        actual=float(score_row[metric]) if pd.notna(score_row[metric]) else np.nan
        if not np.isfinite(expected):
            verdict="NO EVIDENCE"
            difference=np.nan
        else:
            difference=actual-expected
            verdict="PASS" if np.isclose(actual,expected,atol=0.01,rtol=0) else "CHECK"
        checks.append({"Metric":metric,"SKU/ledger recomputed":expected,
                       "Supplier Ranking value":actual if np.isfinite(expected) else np.nan,
                       "Difference":difference,"Status":verdict,
                       "Basis":"Weekly SKU snapshot" if metric in ("Weekly Net Sales EUR","Weekly COGS EUR","Weekly Gross Profit EUR","Gross Margin %","Inventory Cost EUR") else ("Invoice/Credit Note; POs excluded" if metric=="Actual Invoice Spend EUR" else "PO commitment; NOT invoice" if metric=="Purchase Orders EUR" else "Funding status; not baseline GP")})
    columns=["Store","Category","SKU","Product","Supplier","Weekly_Units","Unit_Price","Unit_Cost",
             "Weekly Sales EUR","Weekly COGS EUR","Weekly GP EUR","Margin %","Current_Stock_Units","Stock Cost EUR"]
    detail=snap.reindex(columns=columns)
    return pd.DataFrame(checks),detail,purch,funds,calculated


def sjb_scenario_52w(weekly_sales,weekly_cogs,volume_growth_pct,cost_saving_pct,new_unbooked_funding_eur=0.):
    """52-week *run-rate* sensitivity, NOT an annual sales forecast.

    Sales mix, unit sales price and unit mix are held constant. Demand variation
    is a user assumption; a percent reduction is applied to unit cost, not sales.
    Funding is a separate unbooked commercial upside, NOT accounting gross profit.
    """
    growth=float(volume_growth_pct)/100.
    saving=float(cost_saving_pct)/100.
    if growth < -1 or saving < 0 or saving > 1 or new_unbooked_funding_eur < 0:
        raise ValueError("Invalid scenario input")
    base_sales=52.*float(weekly_sales)
    base_cogs=52.*float(weekly_cogs)
    baseline_gp=base_sales-base_cogs
    new_sales=base_sales*(1.+growth)
    new_cogs=base_cogs*(1.+growth)*(1.-saving)
    new_gp=new_sales-new_cogs
    gp_growth_component=baseline_gp*growth
    gp_cost_component=base_cogs*(1.+growth)*saving
    return {"Base Sales 52W EUR":base_sales,"Base COGS 52W EUR":base_cogs,
            "Base GP 52W EUR":baseline_gp,"Scenario Sales 52W EUR":new_sales,
            "Scenario COGS 52W EUR":new_cogs,"Scenario GP 52W EUR":new_gp,
            "GP from volume assumption EUR":gp_growth_component,
            "GP from cost saving assumption EUR":gp_cost_component,
            "Incremental Operating GP EUR":new_gp-baseline_gp,
            "Additional proposed unbooked funding EUR":float(new_unbooked_funding_eur),
            "Illustrative combined benefit EUR":new_gp-baseline_gp+float(new_unbooked_funding_eur),
            "Scenario Gross Margin %":100.*new_gp/new_sales if new_sales>0 else np.nan}


# =========================================================
# V5.9.63 — EXPLAINABLE SUPPLIER COMMERCIAL DECISION COCKPIT
# Transparent heuristics only. Financial amounts are ex-VAT EUR.
# Existing scorecard, invoice/funding ledger, JBP, working capital and QA
# remain unchanged. No machine-learning or forecast claim is made here.
# =========================================================
def sjb_build_decision_cockpit(scorecard, invoices, funding, actions=None,
                              cost_reduction_pct=2.0, margin_floor_pct=40.0,
                              delivery_floor_pct=90.0, safety_weeks=1.0):
    """Supplier-level *review cues* and cost-only 52-week sensitivity.

    Snapshot weekly run-rate is never blended with invoice-period spend.
    Funding at Confirmed is not recognized as Received. Thresholds and cost
    reduction are explicitly user-adjustable *assumptions*, NOT forecasts.
    """
    fields=["Supplier","Priority","Suggested action","Evidence-based explanation",
            "Action owner / next step","Risk flags","Gross Margin %",
            "On-time Delivery %","Stock Cover Weeks","Lead Time Days",
            "Confirmed funding not received EUR","Received funding EUR",
            "Net invoice evidence EUR","Cost-only GP sensitivity 52W EUR",
            "Annualized cost basis 52W EUR","Supplier JBP status",
            "Evidence status"]
    if scorecard is None or scorecard.empty:
        return pd.DataFrame(columns=fields)
    if not (0 <= float(cost_reduction_pct) <= 100 and 0 <= float(margin_floor_pct) <= 100
            and 0 <= float(delivery_floor_pct) <= 100 and float(safety_weeks) >= 0):
        raise ValueError("Decision thresholds and savings percentages are out of range")
    purchases=invoices if invoices is not None else pd.DataFrame()
    funds=funding if funding is not None else pd.DataFrame()
    plans=actions if actions is not None else pd.DataFrame()
    plan_status={}
    if "Supplier" in plans.columns:
        for _, act in plans.iterrows():
            key=str(act.get("Supplier","")).strip().casefold()
            if key and key!="nan":
                plan_status.setdefault(key,str(act.get("Status",act.get("Plan Status","Draft"))))
    purchase_sample={}
    if not purchases.empty and {"Supplier","Transaction_Type","Delivery_On_Time"}.issubset(purchases.columns):
        pi=purchases[purchases["Transaction_Type"].eq("Invoice")]
        purchase_sample=(pi.groupby(pi["Supplier"].astype(str).str.strip().str.casefold())["Delivery_On_Time"]
                         .apply(lambda x:int(x.notna().sum())).to_dict())
    funding_keys=set()
    if not funds.empty and "Supplier" in funds:
        funding_keys=set(funds["Supplier"].dropna().astype(str).str.strip().str.casefold())
    result=[]
    for _,r in scorecard.iterrows():
        name=str(r["Supplier"]); key=name.strip().casefold()
        def number(column):
            value=pd.to_numeric(pd.Series([r.get(column,np.nan)]),errors="coerce").iloc[0]
            return float(value) if pd.notna(value) else np.nan
        weekly_cost=number("Weekly COGS EUR")
        margin=number("Gross Margin %")
        ontime=number("On-time Delivery %")
        cover=number("Stock Cover Weeks")
        lead=number("Lead Time Days")
        confirmed=number("Funding Confirmed EUR")
        received=number("Funding Received EUR")
        invoice=number("Actual Invoice Spend EUR")
        invoice_cnt=int(number("Purchase Invoice Count")) if np.isfinite(number("Purchase Invoice Count")) else 0
        sample=purchase_sample.get(key,0)
        flags=[]; label="NEGOTIATE COST"; rationale="Cost reduction is an illustrative negotiation scenario, not an identified contracted saving."
        step="Review top SKU costs and validate achievable negotiation terms."
        # Confirmed funding alone is NOT a late payment or overdue debt:
        # no funding due date or overdue evidence exists in this ledger.
        funding_followup=bool(np.isfinite(confirmed) and confirmed>0 and key in funding_keys)
        # Fewer than five delivery flags: show the signal but do not score it as
        # a supplier performance risk. This small-sample rule is a QA guardrail.
        if np.isfinite(ontime) and sample>=5 and ontime < float(delivery_floor_pct):
            flags.append("Delivery below review threshold")
        if np.isfinite(margin) and margin < float(margin_floor_pct):
            flags.append("Margin below chosen threshold")
        if np.isfinite(cover) and np.isfinite(lead) and weekly_cost>0 and cover < lead/7.0+float(safety_weeks):
            flags.append("Stock cover below lead time + buffer")
        if "Delivery below review threshold" in flags:
            label="FIX DELIVERY"
            rationale=f"On-time delivery {ontime:.1f}% from {sample} invoice delivery flag(s), below chosen {delivery_floor_pct:g}% threshold."
            step="Check late deliveries, fill rate and supplier service commitments."
        elif "Margin below chosen threshold" in flags:
            label="PROTECT MARGIN"
            rationale=f"Snapshot gross margin {margin:.1f}%, below user-selected {margin_floor_pct:g}% review floor."
            step="Review price/cost structure SKU by SKU before negotiating."
        elif "Stock cover below lead time + buffer" in flags:
            label="CHECK AVAILABILITY"
            rationale=f"Stock cover {cover:.2f} weeks vs lead time {lead/7:.2f} weeks + {safety_weeks:g} assumed buffer."
            step="Check forecast, inbound orders and supplier lead-time evidence."
        elif funding_followup:
            label="FOLLOW UP FUNDING"
            rationale=f"Confirmed and not yet received funding €{confirmed:,.0f}; no payment due date is present, so this is a routine follow-up, not an overdue claim."
            step="Check agreement terms, settlement date and accounting evidence."
        basis=weekly_cost*52.0 if np.isfinite(weekly_cost) else np.nan
        cost_benefit=basis*float(cost_reduction_pct)/100.0 if np.isfinite(basis) else np.nan
        prio="P1 · Review" if len(flags)>=2 else ("P2 · Review" if flags else "P3 · Explore")
        evid=[]
        if invoice_cnt==0: evid.append("No invoice evidence")
        if sample==0: evid.append("No delivery flags")
        if 0<sample<5: evid.append(f"Only {sample} delivery flag(s): under 5-sample QA gate, not scored as risk")
        if key not in funding_keys: evid.append("No funding ledger rows")
        if not np.isfinite(weekly_cost) or weekly_cost<=0: evid.append("No usable weekly cost")
        result.append({"Supplier":name,"Priority":prio,"Suggested action":label,
            "Evidence-based explanation":rationale,"Action owner / next step":step,
            "Risk flags":"; ".join(flags) if flags else "No threshold breached",
            "Risk count":len(flags),"Funding follow-up":funding_followup,"Gross Margin %":margin,"On-time Delivery %":ontime,
            "Delivery evidence count":sample,"Stock Cover Weeks":cover,"Lead Time Days":lead,
            "Confirmed funding not received EUR":confirmed if key in funding_keys else np.nan,
            "Received funding EUR":received if key in funding_keys else np.nan,
            "Net invoice evidence EUR":invoice if invoice_cnt>0 else np.nan,
            "Cost-only GP sensitivity 52W EUR":cost_benefit,
            "Annualized cost basis 52W EUR":basis,
            "Supplier JBP status":plan_status.get(key,"Not in current JBP plan"),
            "Evidence status":"; ".join(evid) if evid else "Sources available; still unverified"})
    out=pd.DataFrame(result)
    out["_order"]=out["Priority"].map({"P1 · Review":0,"P2 · Review":1,"P3 · Explore":2}).fillna(3)
    out=out.sort_values(["_order","Risk count","Cost-only GP sensitivity 52W EUR","Supplier"],
                        ascending=[True,False,False,True],na_position="last").drop(columns=["_order"]).reset_index(drop=True)
    return out


# =========================================================
# V5.9.67 — AUDITABLE NEGOTIATION & JBP SCENARIO ENGINE
# The sole monetary baseline is explicitly uploaded SKU-level snapshot data.
# No invoices, draft funding or synthetic history are silently recognized as GP.
# =========================================================

def sjb_negotiation_scenarios(snapshot, supplier, category, sku, store="All Stores",
                              weeks=52, supplier_cost_increase_pct=2.0,
                              cost_counteroffer_pct=2.0, retail_price_change_pct=2.0,
                              price_volume_change_pct=-2.0, extra_funding_eur=0.0,
                              substitute_sku=None, mix_transfer_pct=20.0,
                              category_margin_floor_pct=0.0):
    """Seven selectable *what-if* choices; NOT a forecast or confirmed agreement.

    Only selected supplier/category/SKU rows (and optional Store) change. Category
    and whole-company denominators use the SAME complete uploaded SKU snapshot.
    Funding is conditional support outside recognized SKU GP, never double counted.
    A mix transfer reallocates units only where a replacement exists in the
    identical Store + Category; missing links fail closed.
    """
    required={"Store","Category","SKU","Supplier","Weekly_Units","Unit_Price","Unit_Cost"}
    if snapshot is None or snapshot.empty or not required.issubset(snapshot.columns):
        raise ValueError("A valid uploaded Planogram Data sheet with Store, Category, SKU, Supplier, Weekly_Units, Unit_Price and Unit_Cost is required.")
    vals={"supplier cost increase":supplier_cost_increase_pct,"counteroffer":cost_counteroffer_pct,
          "retail price change":retail_price_change_pct,"assumed demand change":price_volume_change_pct,
          "funding ask":extra_funding_eur,"mix transfer":mix_transfer_pct,"category GM floor":category_margin_floor_pct}
    if any(not np.isfinite(float(v)) for v in vals.values()):
        raise ValueError("Scenario assumptions must be finite numeric values.")
    if not (0 <= float(supplier_cost_increase_pct) <= 200 and 0 <= float(cost_counteroffer_pct) <= 100
            and -99 < float(retail_price_change_pct) <= 200 and -100 <= float(price_volume_change_pct) <= 1000
            and float(extra_funding_eur) >= 0 and 0 <= float(mix_transfer_pct) <= 100
            and 0 <= float(category_margin_floor_pct) <= 100 and 1 <= int(weeks) <= 104):
        raise ValueError("Scenario assumptions outside supported safe bounds.")
    data=snapshot.copy()
    for col in ("Store","Category","Supplier","SKU"):
        data[col]=data[col].fillna("").astype(str).str.strip()
    for col in ("Weekly_Units","Unit_Price","Unit_Cost"):
        data[col]=pd.to_numeric(data[col],errors="coerce")
    bad=data[["Weekly_Units","Unit_Price","Unit_Cost"]].isna().any(axis=1)
    bad |= data["Weekly_Units"].lt(0) | data["Unit_Price"].lt(0) | data["Unit_Cost"].lt(0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} uploaded SKU row(s) have invalid or negative weekly units / price / cost. Correct the Excel instead of imputing zero.")
    if data.duplicated(["Store","Category","SKU"]).any():
        raise ValueError("Duplicate Store + Category + SKU records would double count category/business impacts.")
    target=data["Supplier"].eq(str(supplier)) & data["Category"].eq(str(category)) & data["SKU"].eq(str(sku))
    if store != "All Stores":
        target &= data["Store"].eq(str(store))
    if not target.any():
        raise ValueError("The selected supplier + SKU + category + store has no matching Excel records.")
    if not data.loc[target,"Unit_Price"].gt(0).all():
        raise ValueError("Selected SKU has zero selling price; price scenarios cannot be calculated reliably.")
    if not data.loc[target,"Unit_Cost"].gt(0).all():
        raise ValueError("Selected SKU has zero unit cost; supplier negotiations cannot be calculated reliably.")
    n=float(weeks)
    weekly_sales=data["Weekly_Units"]*data["Unit_Price"]
    weekly_cost=data["Weekly_Units"]*data["Unit_Cost"]
    baseline_sales=float(weekly_sales.sum()*n)
    baseline_cost=float(weekly_cost.sum()*n)
    c_mask=data["Category"].eq(str(category))
    s_mask=data["Supplier"].eq(str(supplier))
    cat_sales=float(weekly_sales[c_mask].sum()*n)
    cat_cost=float(weekly_cost[c_mask].sum()*n)
    supp_sales=float(weekly_sales[s_mask].sum()*n)
    supp_cost=float(weekly_cost[s_mask].sum()*n)
    t_sales=float(weekly_sales[target].sum()*n)
    t_cost=float(weekly_cost[target].sum()*n)
    units=data.loc[target,"Weekly_Units"]
    price=data.loc[target,"Unit_Price"]
    cost=data.loc[target,"Unit_Cost"]
    units_h=units*n
    t_gp=t_sales-t_cost
    baseline={"SKU Sales EUR":t_sales,"SKU COGS EUR":t_cost,"SKU GP EUR":t_gp,
              "Category Sales EUR":cat_sales,"Category COGS EUR":cat_cost,"Category GP EUR":cat_sales-cat_cost,
              "Supplier Sales EUR":supp_sales,"Supplier COGS EUR":supp_cost,"Supplier GP EUR":supp_sales-supp_cost,
              "Business Sales EUR":baseline_sales,"Business COGS EUR":baseline_cost,"Business GP EUR":baseline_sales-baseline_cost,
              "Category GM %":100*(cat_sales-cat_cost)/cat_sales if cat_sales>0 else np.nan,
              "Business GM %":100*(baseline_sales-baseline_cost)/baseline_sales if baseline_sales>0 else np.nan,
              "Selected Stores":int(data.loc[target,"Store"].nunique()),"Selected SKU rows":int(target.sum()),
              "Weeks":int(weeks)}
    scenarios=[]
    def add(label, changed_sales, changed_cost, selected_sales, selected_cost,
            supplier_sales, supplier_cost, conditional_funding=0.0, assumption="", feasible=True):
        delta_sales=float(changed_sales)
        delta_cogs=float(changed_cost)
        delta_gp=delta_sales-delta_cogs
        changed_cat_sales=cat_sales+delta_sales
        changed_cat_gp=cat_sales-cat_cost+delta_gp
        changed_biz_sales=baseline_sales+delta_sales
        changed_biz_gp=baseline_sales-baseline_cost+delta_gp
        after_cat_margin=100*changed_cat_gp/changed_cat_sales if changed_cat_sales>0 else np.nan
        after_biz_margin=100*changed_biz_gp/changed_biz_sales if changed_biz_sales>0 else np.nan
        allowed=bool(feasible and np.isfinite(after_cat_margin) and
                     after_cat_margin+1e-9>=float(category_margin_floor_pct))
        scenarios.append({
            "Scenario":label,"SKU Sales Δ EUR":float(selected_sales),
            "SKU COGS Δ EUR":float(selected_cost),"SKU GP Δ EUR":float(selected_sales-selected_cost),
            "Category Sales Δ EUR":delta_sales,"Category COGS Δ EUR":delta_cogs,
            "Category GP Δ EUR":delta_gp,"Category GM after %":after_cat_margin,
            "Category GM Δ pp":after_cat_margin-baseline["Category GM %"],
            "Business Sales Δ EUR":delta_sales,"Business COGS Δ EUR":delta_cogs,
            "Business GP Δ EUR":delta_gp,"Business GM after %":after_biz_margin,
            "Supplier Sales Δ EUR":float(supplier_sales),"Supplier COGS Δ EUR":float(supplier_cost),
            "Supplier GP Δ EUR":float(supplier_sales-supplier_cost),
            "Conditional new funding EUR":float(conditional_funding),
            "Conditional GP + support Δ EUR":float(delta_gp+conditional_funding),
            "Scenario basis":assumption,"Meets category GM floor":allowed,
            # Hypothetical funding is never ranked as operating GP. Buyer can
            # inspect it separately, but requesting support is not a booked gain.
            "Comparable for recommendation":allowed and delta_gp>0 and conditional_funding==0,
        })
    base_target_sales=t_sales
    base_target_cost=t_cost
    added_cost=t_cost*float(supplier_cost_increase_pct)/100
    add("Supplier asks cost increase",0,added_cost,0,added_cost,0,added_cost,
        assumption=f"Supplier requests +{supplier_cost_increase_pct:g}% on selected SKU cost; units and retail price fixed")
    saved_cost=-t_cost*float(cost_counteroffer_pct)/100
    add("Negotiate cost reduction",0,saved_cost,0,saved_cost,0,saved_cost,
        assumption=f"Negotiate -{cost_counteroffer_pct:g}% unit cost on selected SKU; units and retail price fixed")
    new_units=units_h*(1+float(price_volume_change_pct)/100)
    new_price=price*(1+float(retail_price_change_pct)/100)
    new_sales=float((new_units*new_price).sum())
    new_cost=float((new_units*cost).sum())
    ds,dc=new_sales-t_sales,new_cost-t_cost
    add("Change retail price",ds,dc,ds,dc,ds,dc,
        assumption=f"Retail price {retail_price_change_pct:+g}%; manually assumed volume {price_volume_change_pct:+g}%; NOT estimated elasticity")
    # A buyer's response to an actual supplier cost-rise request MUST apply the
    # proposed cost increase *together* with any retail-price/volume response.
    combo_cost=float((new_units*cost*(1+float(supplier_cost_increase_pct)/100)).sum())
    combo_delta_cogs=combo_cost-t_cost
    add("Accept increase + retail response",ds,combo_delta_cogs,ds,combo_delta_cogs,ds,combo_delta_cogs,
        assumption=f"Accept supplier cost +{supplier_cost_increase_pct:g}%, change retail {retail_price_change_pct:+g}%, and manually assume {price_volume_change_pct:+g}% units")
    add("Accept increase + funding offset",0,added_cost,0,added_cost,0,added_cost,
        conditional_funding=float(extra_funding_eur),
        assumption=f"Accept supplier cost +{supplier_cost_increase_pct:g}%; request extra funding €{extra_funding_eur:,.2f} as conditional compensation, NOT booked margin")
    add("Request incremental funding",0,0,0,0,0,0,conditional_funding=float(extra_funding_eur),
        assumption=f"One-off additional €{extra_funding_eur:,.2f} over selected horizon; conditional, not received/booked GP")
    if substitute_sku is not None and str(substitute_sku).strip() and str(substitute_sku).strip()!=str(sku):
        pair = data.loc[data["Category"].eq(str(category)) & data["SKU"].eq(str(substitute_sku))].copy()
        pair = pair.set_index("Store",drop=False)
        tdata = data.loc[target].copy()
        missing=set(tdata["Store"])-set(pair.index)
        if missing:
            raise ValueError("SKU mix substitution is missing replacement SKU in store(s): "+", ".join(sorted(missing)))
        fraction=float(mix_transfer_pct)/100
        removed_units=tdata["Weekly_Units"]*n*fraction
        removed_sales=float((removed_units*tdata["Unit_Price"]).sum())
        removed_cost=float((removed_units*tdata["Unit_Cost"]).sum())
        repl = pair.loc[tdata["Store"].tolist()]
        added_sales=float((removed_units.to_numpy()*repl["Unit_Price"].to_numpy()).sum())
        added_cogs=float((removed_units.to_numpy()*repl["Unit_Cost"].to_numpy()).sum())
        repl_same_supplier=repl["Supplier"].to_numpy()==str(supplier)
        supplier_added_sales=float((removed_units.to_numpy()*repl["Unit_Price"].to_numpy()*repl_same_supplier).sum())
        supplier_added_cost=float((removed_units.to_numpy()*repl["Unit_Cost"].to_numpy()*repl_same_supplier).sum())
        add("Transfer SKU mix",added_sales-removed_sales,added_cogs-removed_cost,
            -removed_sales,-removed_cost,supplier_added_sales-removed_sales,supplier_added_cost-removed_cost,
            assumption=f"Transfer {mix_transfer_pct:g}% of selected SKU units to {substitute_sku} in same stores; full transfer assumed, subject to capacity/availability checks")
    result=pd.DataFrame(scenarios)
    result["Decision rank"]=np.nan
    eligible=result.loc[result["Comparable for recommendation"]].sort_values(
        ["Category GP Δ EUR","Category GM after %"],ascending=[False,False])
    for rank, idx in enumerate(eligible.index,1):result.loc[idx,"Decision rank"]=rank
    return result,baseline


def sjb_negotiation_jbp_draft(row, baseline, supplier, sku, category, store, year, owner, due_date,
                             assumptions_note="", demo=False):
    """Create an auditable *Draft*; a scenario is never an approved JBP target."""
    if not str(owner).strip():
        raise ValueError("Provide a responsible owner before staging a JBP draft.")
    if not isinstance(row,dict):row=row.to_dict()
    scenario=str(row["Scenario"])
    note=(f"SCENARIO DRAFT; {scenario}; SKU={sku}; Category={category}; Store={store}; "
          f"Scope={baseline['Weeks']}W current snapshot annualization, NOT forecast; "
          f"Category ΔGP={row['Category GP Δ EUR']:,.2f} EUR; "
          f"Company ΔGP={row['Business GP Δ EUR']:,.2f} EUR; "
          f"Conditional incremental support={row['Conditional new funding EUR']:,.2f} EUR; "
          f"{row['Scenario basis']}; {assumptions_note}; "
          f"{'DEMO DATA; ' if demo else ''}not supplier-agreed or financially booked.")
    # Annual JBP base is always 52×weekly current SKU snapshot, not selected invoice period.
    annual_factor=52.0/float(baseline["Weeks"])
    proposed_sales=baseline["Supplier Sales EUR"]*annual_factor+row["Supplier Sales Δ EUR"]*annual_factor
    proposed_gp=baseline["Supplier GP EUR"]*annual_factor+row["Supplier GP Δ EUR"]*annual_factor
    return {"Supplier":str(supplier),"Plan Period":int(year),
            "Sales Target EUR":max(0,float(proposed_sales)),
            "GP Target EUR":float(proposed_gp),
            "Funding Ask EUR":float(row["Conditional new funding EUR"]),
            "Cost Saving Target EUR":max(0,-float(row["Supplier COGS Δ EUR"])*annual_factor),
            "Action":f"SCENARIO REVIEW — {scenario}: {sku} / {category}",
            "Owner":str(owner).strip(),"Due Date":str(due_date),"Status":"Draft","Notes":note}


def sjb_build_supplier_target_drafts(scorecard, assumptions, plan_period):
    """Generate *unapproved* annualized supplier targets from the selected snapshot.

    All figures are 52-week run-rate scenario arithmetic, not annual actuals or
    model-learned growth forecasts. Commercial funding is never treated as GP.
    Uses sjb_scenario_52w as the single source of scenario financial logic.
    """
    if scorecard is None or scorecard.empty:
        return pd.DataFrame()
    required = ["Supplier", "Weekly Net Sales EUR", "Weekly COGS EUR"]
    if any(c not in scorecard for c in required):
        raise ValueError("Missing supplier scorecard sales or cost columns")
    expected = ["Supplier", "Assumed Volume Change %", "Assumed Unit Cost Saving %",
                "NEW Unbooked Funding Ask EUR"]
    if assumptions is None or any(c not in assumptions for c in expected):
        raise ValueError("Incomplete supplier JBP scenario assumptions")
    a = assumptions[expected].copy()
    a["_match"] = a["Supplier"].fillna("").astype(str).str.strip().str.casefold()
    if not a["_match"].is_unique or a["_match"].eq("").any():
        raise ValueError("Duplicate or blank supplier in target assumptions")
    a = a.set_index("_match", drop=True)
    results=[]
    for _, row in scorecard.iterrows():
        name = str(row["Supplier"]).strip()
        key=name.casefold()
        if key not in a.index:
            raise ValueError("Missing target assumptions for supplier: " + name)
        inp=a.loc[key]
        def checked(label, minimum, maximum):
            value=pd.to_numeric(pd.Series([inp[label]]), errors="coerce").iloc[0]
            if pd.isna(value) or not np.isfinite(float(value)) or not minimum <= float(value) <= maximum:
                raise ValueError(f"{name}: {label} must be between {minimum:g} and {maximum:g}")
            return float(value)
        volume=checked("Assumed Volume Change %",-100,300)
        saving=checked("Assumed Unit Cost Saving %",0,100)
        funding=checked("NEW Unbooked Funding Ask EUR",0,1e12)
        weekly_sales=float(pd.to_numeric(pd.Series([row["Weekly Net Sales EUR"]]),errors="coerce").iloc[0])
        weekly_cogs=float(pd.to_numeric(pd.Series([row["Weekly COGS EUR"]]),errors="coerce").iloc[0])
        if not (np.isfinite(weekly_sales) and np.isfinite(weekly_cogs)) or weekly_sales < 0 or weekly_cogs < 0:
            raise ValueError(f"Invalid weekly sales or cost for {name}")
        case=sjb_scenario_52w(weekly_sales,weekly_cogs,volume,saving,funding)
        results.append({
            "Supplier":name, "Plan Period":int(plan_period),
            "SKU Count":int(row.get("SKU Count",0)),
            "Base Sales 52W EUR":case["Base Sales 52W EUR"],
            "Base COGS 52W EUR":case["Base COGS 52W EUR"],
            "Base GP 52W EUR":case["Base GP 52W EUR"],
            "Assumed Volume Change %":volume,
            "Assumed Unit Cost Saving %":saving,
            "Draft Sales Target EUR":case["Scenario Sales 52W EUR"],
            "Draft COGS EUR":case["Scenario COGS 52W EUR"],
            "Draft GP Target EUR":case["Scenario GP 52W EUR"],
            "Draft GP Delta EUR":case["Incremental Operating GP EUR"],
            "Draft Gross Margin %":case["Scenario Gross Margin %"],
            "Draft Cost Saving EUR":case["GP from cost saving assumption EUR"],
            "NEW Unbooked Funding Ask EUR":funding,
            "Illustrative Benefit incl. ASK EUR":case["Illustrative combined benefit EUR"],
            "Received Funding in SELECTED ledger period EUR":float(row.get("Funding Received EUR",0)),
            "Confirmed Funding in SELECTED ledger period EUR":float(row.get("Funding Confirmed EUR",0)),
            "Target Status":"DRAFT — assumptions, not approved / not a forecast",
        })
    return pd.DataFrame(results)



def sjb_policy_supplier_proposals(scorecard, margin_floor_pct=40., max_saving_pct=5.,
                                  assumed_volume_change_pct=0., funding_ask_rate_pct=0.):
    """Transparent margin-gap negotiation scenarios, NOT learned demand forecasts.

    Automatically size the unit-cost saving ASK needed to reach a configurable GP
    percentage, subject to a scenario cap. No forecast history or synthetic annual
    JBP amounts are used. Conditional NEW funding asks stay outside operating GP.
    """
    nums=[margin_floor_pct,max_saving_pct,assumed_volume_change_pct,funding_ask_rate_pct]
    try: nums=[float(x) for x in nums]
    except (TypeError,ValueError): raise ValueError('Policy parameters must be numeric')
    floor,cap,growth,rate=nums
    if not all(np.isfinite(x) for x in nums) or not (0<=floor<=100 and 0<=cap<=100
        and -100<=growth<=300 and 0<=rate<=100):
        raise ValueError('Policy parameters outside supported bounds')
    required=['Supplier','Weekly Net Sales EUR','Weekly COGS EUR']
    if scorecard is None or any(x not in scorecard for x in required):
        raise ValueError('Supplier scorecard missing required data')
    output=[]; evidence=[]
    for _,r in scorecard.iterrows():
        name=str(r['Supplier']).strip()
        sales=float(pd.to_numeric(pd.Series([r['Weekly Net Sales EUR']]),errors='coerce').iloc[0])
        cost=float(pd.to_numeric(pd.Series([r['Weekly COGS EUR']]),errors='coerce').iloc[0])
        if not name or not all(np.isfinite(x) for x in (sales,cost)) or sales<0 or cost<0:
            raise ValueError('Invalid supplier baseline for margin policy proposal')
        current=100*(sales-cost)/sales if sales>0 else np.nan
        if sales<=0 or cost<=0:
            required_pct=0.0
            status='No positive sales/COGS baseline — cannot infer saving requirement'
        else:
            # Solve (sales - cogs*(1-saving))/sales >= floor.
            # Explicitly keep any requested volume change neutral to margin ratio.
            required_pct=max(0.,100.*(1.-sales*(1.-floor/100.)/cost))
            if required_pct <= 1e-8: status='At or above policy margin floor; no saving ASK required'
            elif required_pct>cap+1e-8: status='Policy floor NOT reachable within cost-saving cap'
            else: status='Conditional negotiated saving needed for policy margin floor'
        proposed_pct=min(cap,required_pct)
        annual_cost=52.*cost*(1.+growth/100.)
        ask=max(0.,annual_cost*rate/100.)
        target_sales=52.*sales*(1.+growth/100.)
        target_cost=annual_cost*(1.-proposed_pct/100.)
        resulting_margin=100*(target_sales-target_cost)/target_sales if target_sales>0 else np.nan
        gp_gap=max(0., target_sales*floor/100.-(target_sales-target_cost)) if target_sales>0 else 0.
        output.append({'Supplier':name,'Assumed Volume Change %':growth,
                       'Assumed Unit Cost Saving %':round(proposed_pct,4),
                       'NEW Unbooked Funding Ask EUR':round(ask,2)})
        evidence.append({'Supplier':name,'Current GP Margin %':round(current,2) if np.isfinite(current) else np.nan,
                         'Policy Margin Floor %':floor,'Required Saving for Floor %':round(required_pct,4),
                         'Suggested Saving ASK %':round(proposed_pct,4),
                         'Modelled Result Margin %':round(resulting_margin,2) if np.isfinite(resulting_margin) else np.nan,
                         'Remaining GP Gap to Policy Floor EUR (52W)':round(gp_gap,2),
                         'Suggested NEW Funding ASK EUR (separate)':round(ask,2),
                         'Proposal Status':status,
                         'Evidence / Qualification':'52× current weekly store/SKU snapshot; policy maths, NOT a sales forecast or an agreed contract'})
    return pd.DataFrame(output),pd.DataFrame(evidence)


def sjb_normalize_verified_actuals(frame, as_of=None):
    """Buyer-supplied supplier-year finance totals, with explicit time coverage.

    Never labels an upload 'audited': Verified is only a USER assertion with a
    source reference, and the data is not inferred from supplier invoices or SKU
    run-rates. One consolidated record per supplier/year is required.
    """
    columns=['Supplier','Year','Period Start','Period End','Actual Sales EUR',
             'Actual COGS EUR','Verification Status','Source Reference']
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columns+['Actual GP EUR','Full Year Coverage'])
    if any(c not in frame for c in columns):
        raise ValueError('Actuals upload requires: '+', '.join(c for c in columns if c not in frame))
    a=frame[columns].copy()
    a['Supplier']=a['Supplier'].fillna('').astype(str).str.strip()
    if a['Supplier'].eq('').any(): raise ValueError('Actuals: Supplier cannot be empty')
    years=pd.to_numeric(a['Year'],errors='coerce')
    if years.isna().any() or (years%1).ne(0).any() or years.lt(2000).any() or years.gt(2100).any():
        raise ValueError('Actuals: Year must be a whole year from 2000 through 2100')
    a['Year']=years.astype(int)
    for key in ['Actual Sales EUR','Actual COGS EUR']:
        a[key]=pd.to_numeric(a[key],errors='coerce')
        if a[key].isna().any() or (~np.isfinite(a[key])).any() or a[key].lt(0).any():
            raise ValueError('Actuals: '+key+' must be a nonnegative finite number')
    for key in ['Period Start','Period End']:
        a[key]=pd.to_datetime(a[key],errors='coerce')
        if a[key].isna().any(): raise ValueError('Actuals: invalid '+key)
        if (a[key].dt.year != a['Year']).any():
            raise ValueError('Actuals: '+key+' must fall inside the row Year')
    if (a['Period Start'] > a['Period End']).any():
        raise ValueError('Actuals: Period Start is after Period End')
    if as_of is not None and (a['Period End'] > pd.Timestamp(as_of)).any():
        raise ValueError('Actuals: Period End exceeds selected evidence cut-off')
    a['Verification Status']=a['Verification Status'].fillna('').astype(str).str.strip()
    if not a['Verification Status'].isin(['Verified','Unverified']).all():
        raise ValueError('Actuals: Verification Status is Verified or Unverified')
    a['Source Reference']=a['Source Reference'].fillna('').astype(str).str.strip()
    if a.loc[a['Verification Status'].eq('Verified'),'Source Reference'].eq('').any():
        raise ValueError('Actuals: Verified requires a non-empty Source Reference')
    a['_Supplier_Key']=a['Supplier'].str.casefold()
    if a.duplicated(['_Supplier_Key','Year']).any():
        raise ValueError('Actuals: duplicate supplier/year; consolidate explicitly in your source')
    a['Actual GP EUR']=a['Actual Sales EUR']-a['Actual COGS EUR']
    a['Full Year Coverage']=(a['Period Start'].dt.month.eq(1)&a['Period Start'].dt.day.eq(1)&
                             a['Period End'].dt.month.eq(12)&a['Period End'].dt.day.eq(31))
    return a


def sjb_jbp_target_evidence(targets, scorecard, actuals, purchases, funding, year,
                            as_of, source_kind='uploaded', actions=None):
    """Reconcile annual asks with finance ACTUALS and supplier-support evidence.

    Never equates invoice purchases to customer sales or status-dependent funding
    with booked margin. An annual target remains a draft until approved.
    """
    year=int(year)
    if not (2000<=year<=2100): raise ValueError('Invalid follow-up year')
    cutoff=pd.Timestamp(as_of)
    if targets is None or targets.empty:
        return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    t=targets.copy()
    if 'Supplier' not in t: raise ValueError('JBP targets: Supplier missing')
    if source_kind=='scenario':
        colmap={'Draft Sales Target EUR':'Sales Target EUR','Draft GP Target EUR':'GP Target EUR',
                'NEW Unbooked Funding Ask EUR':'Funding Ask EUR','Draft Cost Saving EUR':'Cost Saving Target EUR'}
    else:
        colmap={'Draft Sales Target EUR':'Sales Target EUR','Draft GP Target EUR':'GP Target EUR',
                'Draft Funding Ask EUR':'Funding Ask EUR','Draft Cost Saving EUR':'Cost Saving Target EUR'}
    t=t.rename(columns={k:v for k,v in colmap.items() if k in t.columns and v not in t.columns})
    for name in ('Sales Target EUR','GP Target EUR','Funding Ask EUR','Cost Saving Target EUR'):
        if name not in t: t[name]=np.nan
        t[name]=pd.to_numeric(t[name],errors='coerce')
    if 'Plan Period' in t:
        t=t.loc[pd.to_numeric(t['Plan Period'],errors='coerce').eq(year)].copy()
    t['Supplier']=t['Supplier'].fillna('').astype(str).str.strip()
    t=t.loc[t['Supplier'].ne('')].copy()
    t['_Supplier_Key']=t['Supplier'].str.casefold()
    if t['_Supplier_Key'].duplicated().any():
        raise ValueError('More than one annual target for a supplier/year; reconcile before comparing')
    score={} if scorecard is None else {str(r['Supplier']).strip().casefold():r
             for _,r in scorecard.iterrows()}
    actual_lookup={} if actuals is None or actuals.empty else {
        (str(r['_Supplier_Key']),int(r['Year'])):r for _,r in actuals.iterrows()}
    # The funding ledger reports STAGES. Never add requested/confirmed/received.
    # Multiple entries with same agreement/status are flagged for reconciliation.
    f=funding.copy() if funding is not None else pd.DataFrame()
    p=purchases.copy() if purchases is not None else pd.DataFrame()
    lower=pd.Timestamp(year=year,month=1,day=1)
    upper=min(cutoff,pd.Timestamp(year=year,month=12,day=31))
    if not f.empty:
        f=f.loc[f['Funding_Date'].ge(lower)&f['Funding_Date'].le(upper)].copy()
        f['_Supplier_Key']=f['Supplier'].fillna('').astype(str).str.strip().str.casefold()
    if not p.empty:
        p=p.loc[p['Document_Date'].ge(lower)&p['Document_Date'].le(upper)].copy()
        p['_Supplier_Key']=p['Supplier'].fillna('').astype(str).str.strip().str.casefold()
    out=[]; funding_flags=[]
    for _,tr in t.iterrows():
        key=tr['_Supplier_Key']; name=tr['Supplier']; sr=score.get(key)
        a=actual_lookup.get((key,year))
        finance_stage='NO FINANCE ACTUALS PROVIDED'
        actual_sales=np.nan; actual_gp=np.nan; sales_pct=np.nan; gp_pct=np.nan
        coverage='Not provided'; ref='';
        if a is not None:
            coverage=str(a['Period Start'].date())+' to '+str(a['Period End'].date())
            ref=str(a['Source Reference'])
            finance_stage=('USER-MARKED VERIFIED — FULL YEAR' if bool(a['Full Year Coverage']) else
                           'USER-MARKED VERIFIED — PARTIAL YEAR') if a['Verification Status']=='Verified' else 'UNVERIFIED FINANCE UPLOAD'
            if a['Verification Status']=='Verified':
                actual_sales=float(a['Actual Sales EUR']); actual_gp=float(a['Actual GP EUR'])
                if bool(a['Full Year Coverage']):
                    ts=tr['Sales Target EUR'];tg=tr['GP Target EUR']
                    if pd.notna(ts) and ts>0: sales_pct=100*actual_sales/float(ts)
                    if pd.notna(tg) and tg>0: gp_pct=100*actual_gp/float(tg)
        fr=f.loc[f['_Supplier_Key'].eq(key)] if not f.empty else pd.DataFrame()
        pr=p.loc[p['_Supplier_Key'].eq(key)] if not p.empty else pd.DataFrame()
        stages={x:float(fr.loc[fr['Funding_Status'].eq(x),'Funding_Amount_EUR'].sum())
                if not fr.empty else np.nan for x in ['Requested','Confirmed','Received','Rejected']}
        demo_fund=bool(not fr.empty and 'Agreement_ID' in fr and fr['Agreement_ID'].fillna('').astype(str).str.contains(r'(?i)^DEMO',regex=True).any())
        demo_invoice=bool(not pr.empty and 'Document_ID' in pr and pr['Document_ID'].fillna('').astype(str).str.contains(r'(?i)^DEMO',regex=True).any())
        invoice=(float(pr.loc[pr['Transaction_Type'].isin(['Invoice','Credit Note']),'Net_Amount_EUR'].sum())
                 if not pr.empty and not demo_invoice else np.nan)
        duplicates=0
        duplicated_statuses=[]
        if not fr.empty and 'Agreement_ID' in fr:
            nonblank=fr.loc[fr['Agreement_ID'].fillna('').astype(str).str.strip().ne('')].copy()
            duplicate_rows=nonblank.loc[nonblank.duplicated(['Agreement_ID','Funding_Status'],keep=False)]
            duplicates=len(duplicate_rows)
            duplicated_statuses=duplicate_rows['Funding_Status'].unique().tolist()
        for bad_status in duplicated_statuses:
            stages[bad_status]=np.nan # not trusted without unique payment/event line identity
        if demo_fund:
            stages={status:np.nan for status in stages}  # DEMO not real proof of received support
        if duplicates:
            funding_flags.append({'Supplier':name,'Finding':'Repeated agreement/status lines — validate installments vs duplicates',
                                  'Number of Rows':duplicates})
        baseline=np.nan if sr is None or float(sr.get('SKU Count',0))<=0 else float(sr['Weekly Net Sales EUR'])*52.
        next_step=('RECONCILE SUPPLIER SKU MAPPING' if pd.isna(baseline) else
                   'VALIDATE FINANCE ACTUALS' if finance_stage in ['NO FINANCE ACTUALS PROVIDED','UNVERIFIED FINANCE UPLOAD'] else
                   'CHECK PARTIAL PERIOD COVERAGE' if finance_stage.endswith('PARTIAL YEAR') else
                   'REVIEW FULL-YEAR PERFORMANCE AND AGREEMENT')
        if duplicates: next_step='RESOLVE DUPLICATE FUNDING AGREEMENTS; '+next_step
        arows=actions.loc[actions['Supplier'].fillna('').astype(str).str.strip().str.casefold().eq(key)].copy() if actions is not None and not actions.empty and 'Supplier' in actions else pd.DataFrame()
        if not arows.empty and 'Plan Period' in arows:
            arows=arows.loc[pd.to_numeric(arows['Plan Period'],errors='coerce').eq(year)]
        owners=sorted(set(arows['Owner'].dropna().astype(str).str.strip())-{''}) if not arows.empty and 'Owner' in arows else []
        action_statuses=sorted(set(arows['Status'].dropna().astype(str).str.strip())-{''}) if not arows.empty and 'Status' in arows else []
        due=pd.to_datetime(arows['Due Date'],errors='coerce').dropna().min() if not arows.empty and 'Due Date' in arows else pd.NaT
        if not arows.empty and pd.notna(due) and due < cutoff and not set(action_statuses).issubset({'Completed'}):
            next_step='ACTION DUE DATE PASSED; '+next_step
        out.append({'Supplier':name,'Plan Year':year,'Target Type':('UNAPPROVED SCENARIO' if source_kind=='scenario' else 'SOURCE JBP TARGET — VERIFY APPROVAL'),
                    'Sales Target EUR':tr['Sales Target EUR'],'GP Target EUR':tr['GP Target EUR'],
                    'Funding Ask EUR (NOT receivable)':tr['Funding Ask EUR'],
                    'Cost Saving Target EUR (NOT achieved)':tr['Cost Saving Target EUR'],
                    'Snapshot Sales Run-Rate 52W EUR (NOT actual)':baseline,
                    'Finance Actuals Status':finance_stage,'Finance Period':coverage,
                    'Finance Sales EUR (VERIFIED input only)':actual_sales,
                    'Finance GP EUR (VERIFIED input only)':actual_gp,
                    'Full-Year Sales Target Attainment %':sales_pct,
                    'Full-Year GP Target Attainment %':gp_pct,
                    'Purchase Invoice Net EUR (NOT sales)':invoice,
                    'Funding Requested EUR (YTD)':stages['Requested'],
                    'Funding Confirmed EUR (YTD)':stages['Confirmed'],
                    'Funding Received EUR (YTD)':stages['Received'],
                    'Funding Rejected EUR (YTD)':stages['Rejected'],
                    'Funding Ledger Status':('NOT PROVIDED' if fr.empty else
                        'DEMO / SYNTHETIC — NOT PAYMENT EVIDENCE' if demo_fund else
                        'REVIEW DUPLICATE AGREEMENT STATUS' if duplicates else 'RECORDED — VERIFY AGAINST AGREEMENTS'),
                    'Purchase Evidence Status':('NOT PROVIDED' if pr.empty else 'DEMO / SYNTHETIC — NOT PURCHASE PROOF' if demo_invoice else 'RECORDS PROVIDED — VERIFY'),
                    '2026 Source Plan Action Count':len(arows),
                    'Action Owner(s)':'; '.join(owners), 'Action Status(es)':'; '.join(action_statuses),
                    'Next Action Due Date':str(due.date()) if pd.notna(due) else '',
                    'Next Follow-Up':next_step,'Finance Source Reference':ref,
                    'Comparability Note':('Supplier invoices are purchases, not customer sales. Funding statuses are mutually exclusive, not additive. '
                         'Sales/GP attainment requires user-marked verified FULL-YEAR finance evidence; not externally audited.')})
    details=pd.DataFrame(out).drop(columns=['_Supplier_Key'],errors='ignore')
    summary=pd.DataFrame([{'Metric':'JBP target suppliers','Value':len(details)},
        {'Metric':'Suppliers with user-verified FULL-YEAR financial evidence',
         'Value':int(details['Finance Actuals Status'].eq('USER-MARKED VERIFIED — FULL YEAR').sum())},
        {'Metric':'Suppliers without SKU run-rate mapping',
         'Value':int(details['Snapshot Sales Run-Rate 52W EUR (NOT actual)'].isna().sum())},
        {'Metric':'Suppliers requiring funding line review','Value':len(funding_flags)},
        {'Metric':'Evidence cutoff','Value':str(cutoff.date())},
        {'Metric':'Target source','Value':source_kind}])
    return details,summary,pd.DataFrame(funding_flags,columns=['Supplier','Finding','Number of Rows'])

# Working capital remains intact. New Supplier 360 uses the entire current
# Store × Category snapshot and an OPTIONAL purchase/funding transaction ledger.
if workspace == "Supplier / JBP":
    st.markdown("# Supplier / JBP — Supplier 360")
    st.caption("Supplier purchasing, margin contribution, trading support, working capital and business planning. No supplier web research or AI is required.")

    from pathlib import Path as _sj_Path
    _sj_folder=_sj_Path(__file__).resolve().parent
    _sj_year_upload=supplier_master_upload
    with st.expander("Data source & annual JBP selection (uploaded or linked)", expanded=False):
        st.caption("Select an uploaded JBP workbook or an explicitly linked, validated JBP workbook restored from the local cache. No arbitrary local files are discovered.")
        _sj_candidates,_sj_recommended=sjb_annual_source_labels(current_files,historical_files,_sj_year_upload,{},None)
        _sj_source_map={item[0]:item for item in _sj_candidates}
        _sj_options=["Current Store Data (sidebar) (NO JBP annual targets)"]+[item[0] for item in _sj_candidates]
        _sj_source_fingerprint=hashlib.sha256("|".join(
            f"{it[0]}:{hashlib.sha256(it[1][1].getvalue()).hexdigest()}" if it[1][0]=="upload" else it[0]
            for it in _sj_candidates).encode("utf-8")).hexdigest()[:12]
        _sj_source=st.selectbox("JBP year and data source",_sj_options,
            index=_sj_options.index(_sj_recommended) if _sj_recommended in _sj_options else 0,
            key="sjb_source_5964_"+_sj_source_fingerprint)
        _sj_source_info=_sj_source_map.get(_sj_source)
        if _sj_source_info:
            st.success(f"Selected JBP year {_sj_source_info[2]}; source: {_sj_source_info[0]}. All 2024/2025 supplier amounts are synthetic demo figures.")
        else:
            st.warning("Only the current store snapshot is selected. JBP targets and annual plans cannot load without an annual JBP workbook.")
        _sj_history_jbp=[item for item in _sj_candidates if item[3]=="history"]
        if _sj_history_jbp:
            st.warning("Annual JBP workbook(s) detected in the sidebar Historical Sales area. They can be used here for JBP, but they are NOT standard long-form Weekly Sales history. For Forecast / Commercial Intelligence, upload genuine historical sales sheets separately.")
        st.caption("No implicit local files. To change the active source, upload a workbook or update the saved link in Data Preparation Studio. JBP requires JBP Targets + JBP Action Plan tabs; without them those sections remain unpopulated.")

    _sj_book=None
    _sj_source_label="Current Store Data (sidebar)"
    if _sj_source_info is not None:
        try:
            _sj_location_type,_sj_location=_sj_source_info[1]
            if _sj_location_type=="upload":
                _sj_book=sjb_read_annual_book(BytesIO(_sj_location.getvalue()))
                _sj_source_label=_sj_location.name
            else:
                _sj_book=sjb_read_annual_book(_sj_location)
                _sj_source_label=_sj_location.name
        except Exception as _sj_err:
            st.error(f"Annual JBP workbook could not be loaded: {_sj_err}. Please select the correct file."); st.stop()

    _sj_snap=_sj_book["snapshot"].copy() if _sj_book is not None else raw.copy()
    if _sj_book is None:
        st.warning("No JBP annual targets uploaded. Upload a valid Supplier/JBP Master via the sidebar; the current snapshot alone does not invent JBP targets, actions, invoices or funding.")
    else:
        _sj_year=_sj_book.get("year")
        st.success(f"Loaded {_sj_source_label}: {len(_sj_snap):,} Store×SKU rows, {_sj_snap['Supplier'].nunique()} supplier(s); JBP actions: {len(_sj_book['actions'])}, targets: {len(_sj_book['targets'])}.")
        if "SYNTHETIC" in _sj_book.get("provenance","").upper() or _sj_year in (2024,2025):
            st.warning("2024/2025 are synthetic demonstration histories. Do not treat their supplier performance, plans or forecasts as real purchases or approved agreements.")
        elif _sj_year==2026:
            st.caption("2026 comes from your supplied source; historical source-GP and price/cost calculations have exceptions identified in Margin QA. The live scorecard calculates sales minus unit costs from Planogram Data.")
        _sj_missing_parts=[]
        if _sj_book["purchases"].empty: _sj_missing_parts.append("Purchase invoices / orders: none recorded")
        if _sj_book["funding"].empty: _sj_missing_parts.append("Supplier funding: none recorded")
        if _sj_book["profiles"].empty or not _sj_book["profiles"]["Contact_Email"].fillna("").astype(str).str.strip().ne("").any():
            _sj_missing_parts.append("Verified supplier contact details: not supplied")
        if _sj_missing_parts:
            st.info("Data readiness — " + " · ".join(_sj_missing_parts) + ". These are missing input records, not failed calculations.")
        _sj_snap_keys=set(_sj_snap["Supplier"].astype(str).str.strip().str.casefold())
        _sj_actions_all=_sj_book["actions"]
        _sj_unmapped=(sorted({str(x).strip() for x in _sj_actions_all["Supplier"].dropna()
                            if str(x).strip().casefold() not in _sj_snap_keys})
                      if "Supplier" in _sj_actions_all else [])
        if _sj_unmapped:
            st.warning(f"Supplier mapping review: {len(_sj_unmapped)} supplier(s) in annual JBP actions have no matching supplier in this workbook's current Planogram Data. Their plans are retained, but SKU-based sales/GP are not invented for them.")
            with st.expander("Unmatched annual supplier names — review before comparing"):
                st.dataframe(pd.DataFrame({"Unmatched Supplier (Annual JBP)":_sj_unmapped}),hide_index=True,width="stretch")
                st.caption("These names occur in uploaded JBP actions but have no matching supplier in the active SKU snapshot. "
                           "They may be naming differences, old/inactive suppliers, or valid suppliers without SKU records. "
                           "Verify stable supplier IDs before linking; never fabricate a financial match.")

    _scope_cols=st.columns([1,1,1])
    _sj_store=_scope_cols[0].selectbox("Store scope",["All Stores"]+sorted(_sj_snap["Store"].dropna().astype(str).unique().tolist()),key="sjb_store_5958")
    _sj_cat_options=(sorted(_sj_snap.loc[_sj_snap["Store"].astype(str).eq(_sj_store),"Category"].dropna().astype(str).unique().tolist())
                     if _sj_store!="All Stores" else sorted(_sj_snap["Category"].dropna().astype(str).unique().tolist()))
    _sj_cat=_scope_cols[1].selectbox("Category scope",["All Categories"]+_sj_cat_options,key="sjb_category_5958")
    _sj_weeks=_scope_cols[2].selectbox("Reporting period",[4,8,13,26,52],index=2,format_func=lambda x:f"{x} weeks",key="sjb_estweeks_5958")
    from datetime import timedelta as _sj_timedelta, date as _sj_date
    _sj_year_from_book=_sj_book.get("year") if _sj_book is not None else None
    _sj_default_end=(_sj_date.fromisocalendar(int(_sj_year_from_book),40,7) if _sj_year_from_book in (2024,2025,2026) else _sj_date.today())
    _sj_end=st.date_input("Transaction period end",value=_sj_default_end,key=f"sjb_end_5958_{_sj_source_label}_{_sj_year_from_book}")
    _sj_start=_sj_end-_sj_timedelta(weeks=int(_sj_weeks))
    st.caption(f"Transactions: {_sj_start.isoformat()} to {_sj_end.isoformat()} · Estimated COGS = snapshot weekly run-rate × {_sj_weeks} weeks, NOT invoice spend.")

    with st.expander("Upload additional purchases, funding and supplier profiles",expanded=False):
        st.markdown("An optional ledger upload overrides the annual workbook's Purchases, Funding and Supplier Profile tabs. Real invoices, POs and funding are always separate from estimated COGS and draft JBP asks.")
        _sj_upload=st.file_uploader("Purchase & funding Excel ledger",type=["xlsx"],key="sjb_ledger_5958")
        st.caption("Purchase records: Supplier, Document_Date, Transaction_Type, Net_Amount_EUR. Funding: Supplier, Funding_Date, Funding_Status, Funding_Amount_EUR. Please record one CURRENT status per agreement.")
        st.download_button("⬇ Download Ledger Input Template (.xlsx)",data=sjb_template_xlsx(),file_name="Supplier_JBP_Input_Template.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key="sjb_download_template_5958")
        st.caption("EUR ex VAT; funding amounts are TOTAL EUR, never €/unit. Blank Store / Category = company level, not duplicated across stores.")

    try:
        if _sj_upload is not None:
            _sj_purchase,_sj_funding,_sj_profiles=sjb_load_input_workbook(_sj_upload)
            if _sj_profiles.empty and _sj_book is not None:
                _sj_profiles=_sj_book["profiles"]
            st.caption("The separately uploaded ledger is in use. Missing supplier profile details are inherited from the annual JBP workbook.")
        elif _sj_book is not None:
            _sj_purchase,_sj_funding,_sj_profiles=_sj_book["purchases"],_sj_book["funding"],_sj_book["profiles"]
        else:
            _sj_purchase,_sj_funding,_sj_profiles=sjb_load_input_workbook(None)
    except Exception as ex:
        st.error(f"Ledger input error: {ex}"); st.stop()

    _sj_restricted=_sj_snap.copy()
    if _sj_store!="All Stores":_sj_restricted=_sj_restricted[_sj_restricted["Store"].astype(str).eq(_sj_store)]
    if _sj_cat!="All Categories":_sj_restricted=_sj_restricted[_sj_restricted["Category"].astype(str).eq(_sj_cat)]
    _sj_p=sjb_scope_ledger(_sj_purchase,_sj_store,_sj_cat,date_from=_sj_start,date_to=_sj_end,date_col="Document_Date")
    _sj_f=sjb_scope_ledger(_sj_funding,_sj_store,_sj_cat,date_from=_sj_start,date_to=_sj_end,date_col="Funding_Date")
    _sj_score=sjb_build_supplier_scorecard(_sj_restricted,_sj_p,_sj_f,weeks=_sj_weeks)
    if _sj_score.empty:
        st.warning("No supplier rows in this scope. Check the current store upload and ledger scope fields.")
        st.stop()
    if not _sj_profiles.empty:
        _sj_score=_sj_score.merge(_sj_profiles.drop(columns=["Supplier"]),on="_Supplier_Key",how="left")
    _sj_actual_invoice_cnt=int(_sj_score["Purchase Invoice Count"].sum())
    if _sj_book is None and supplier_defaults_used:
        st.warning("Supplier names or payment terms were missing in current data. Brand-based supplier names / 30-day payment terms are placeholders; correct your source before evaluating suppliers.")
    if _sj_actual_invoice_cnt==0:
        st.info("**No actual supplier invoices uploaded for this scope.** Supplier ranking uses estimated %d-week COGS (weekly units × unit cost), **not actual purchasing**. Purchase Amount and Purchase Share will remain unavailable."%_sj_weeks)
    else:
        st.success(f"Invoice-backed supplier purchase ranking: {_sj_actual_invoice_cnt} invoice rows. Purchase orders are shown separately, not counted as received purchases.")
    st.caption("Funding is a separate ledger. **Requested ≠ Confirmed ≠ Received**; no funding is silently included in baseline GP or Gross Margin. Blank Store/Category fields count only when their corresponding scope is All, avoiding double allocation.")

    with st.expander("Financial evidence KPIs — invoice, run-rate and funding (different bases)",expanded=False):
        _sjm1,_sjm2,_sjm3,_sjm4,_sjm5=st.columns(5)
        _sjm1.metric("Suppliers",f"{len(_sj_score):,}")
        _sjm2.metric("Actual Invoice Spend",f"€{_sj_score['Actual Invoice Spend EUR'].sum():,.0f}" if _sj_actual_invoice_cnt else "Not provided")
        _sjm3.metric(f"Est COGS {_sj_weeks}W",f"€{_sj_score[f'Est COGS {_sj_weeks}W EUR'].sum():,.0f}")
        _sjm4.metric("Received Supplier Support",f"€{_sj_score['Funding Received EUR'].sum():,.0f}" if not _sj_f.empty else "Not provided")
        _sjm5.metric("Confirmed (Not Received)",f"€{_sj_score['Funding Confirmed EUR'].sum():,.0f}" if not _sj_f.empty else "Not provided")
    _sj_decisions_tab,_sj_negotiation_tab,_sj_tab1,_sj_tab2,_sj_tab3,_sj_tab4,_sj_tab5=st.tabs([
        "🎯 Decision Cockpit", "🧮 Negotiation Lab", "Supplier Ranking", "Supplier Detail",
        "Purchases & Funding", "JBP Action Plan", "SKU Working Capital"
    ])
    with _sj_decisions_tab:
        st.markdown("### Commercial Decision Cockpit")
        st.caption(f"Selected scope: {_sj_store} / {_sj_cat} · Invoice/funding evidence: {_sj_start.isoformat()} – {_sj_end.isoformat()} · Current SKU measures: weekly snapshot run-rate. Rule-based review cues; not approved negotiations.")
        _dc_demo=bool((_sj_book is not None and "demo" in str(_sj_book.get("provenance","")).casefold())
            or (_sj_book is not None and "synthetic" in str(_sj_book.get("provenance","")).casefold())
            or (not _sj_p.empty and _sj_p["Document_ID"].fillna("").astype(str).str.match(r"(?i)^DEMO").any())
            or (not _sj_f.empty and _sj_f["Agreement_ID"].fillna("").astype(str).str.match(r"(?i)^DEMO").any()))
        if _dc_demo:
            st.warning("DEMO / TEST MODE — invoice, funding, historical results and commercial actions are not real supplier commitments. No commercial approvals from this screen.")
        else:
            st.info("Review mode: thresholds are user inputs. Recommendations require real-data reconciliation and buyer approval before use.")
        with st.expander("Decision assumptions — adjustable TEST settings",expanded=False):
            _dc_c1,_dc_c2,_dc_c3,_dc_c4=st.columns(4)
            _dc_cost=_dc_c1.slider("Illustrative unit-cost reduction %",0.0,5.0,2.0,0.5,key="sjb_dec_cost_5963")
            _dc_margin=_dc_c2.slider("Gross margin review floor %",0.0,60.0,40.0,1.0,key="sjb_dec_margin_5963")
            _dc_delivery=_dc_c3.slider("On-time delivery review floor %",0.0,100.0,90.0,5.0,key="sjb_dec_delivery_5963")
            _dc_buffer=_dc_c4.slider("Safety cover buffer (weeks)",0.0,4.0,1.0,0.5,key="sjb_dec_buffer_5963")
            st.caption("These values are analysis thresholds, NOT company policies, learned forecasts or negotiated agreements. Delivery flags require at least 5 observations for risk scoring; smaller samples appear as data-quality warnings. The cost case keeps weekly SKU units/prices/mix constant and annualizes them ×52.")
        _dc_actions=_sj_book.get("actions",pd.DataFrame()) if _sj_book is not None else pd.DataFrame()
        _dc_results=sjb_build_decision_cockpit(_sj_score,_sj_p,_sj_f,_dc_actions,
            cost_reduction_pct=_dc_cost,margin_floor_pct=_dc_margin,
            delivery_floor_pct=_dc_delivery,safety_weeks=_dc_buffer)
        _dc_risk=_dc_results[_dc_results["Risk count"].gt(0)]
        _dc_with_cost=_dc_results[_dc_results["Annualized cost basis 52W EUR"].gt(0)]
        _dc_k1,_dc_k2,_dc_k3,_dc_k4=st.columns(4)
        _dc_k1.metric("Suppliers analyzed",f"{len(_dc_results):,}")
        _dc_k2.metric("Suppliers with review flags",f"{len(_dc_risk):,}")
        _dc_k3.metric("Unmatched JBP suppliers",f"{len(_sj_unmapped) if _sj_book is not None else 0:,}")
        _dc_k4.metric("Cost-only 52W scenario",f"€{_dc_with_cost['Cost-only GP sensitivity 52W EUR'].sum():,.0f}" if len(_dc_with_cost) else "Not calculated")
        st.caption("Cost scenario = 52 × current weekly SKU cost × assumed cost reduction %. NOT forecast incremental GP, actual saving, booked GP, or invoice spend. Funding is excluded to avoid double counting.")
        _dc_l,_dc_r=st.columns(2,gap="large")
        with _dc_l:
            st.markdown("#### 1 · Top 5 priority reviews")
            if _dc_risk.empty:
                st.info("No suppliers currently breach the selected review thresholds. This is not a guarantee of no risk.")
            else:
                st.dataframe(_dc_risk.head(5)[["Supplier","Priority","Suggested action","Risk flags"]],
                    hide_index=True,width="stretch")
        with _dc_r:
            st.markdown("#### 2 · Top 5 cost negotiation scenarios")
            if _dc_with_cost.empty:
                st.info("There is no positive SKU-cost base in this selection.")
            else:
                _dc_opportunity=_dc_with_cost.sort_values("Cost-only GP sensitivity 52W EUR",ascending=False).head(5)
                st.dataframe(_dc_opportunity[["Supplier","Cost-only GP sensitivity 52W EUR","Gross Margin %"]],
                    hide_index=True,width="stretch",column_config={"Cost-only GP sensitivity 52W EUR":st.column_config.NumberColumn("52W assumed GP upside €",format="€%.0f"),"Gross Margin %":st.column_config.NumberColumn("Current GM %",format="%.1f")})
        with st.expander("Confirmed supplier funding — routine follow-up, NOT proof of overdue payment",expanded=False):
            _dc_funding_list=_dc_results[_dc_results["Funding follow-up"]].sort_values("Confirmed funding not received EUR",ascending=False)
            if _dc_funding_list.empty:
                st.info("No confirmed, not-yet-received funding records found in the selected scope. This does not prove all support has been paid.")
            else:
                st.dataframe(_dc_funding_list[["Supplier","Confirmed funding not received EUR","Supplier JBP status"]].head(5),hide_index=True,width="stretch")
            st.caption("Requested, confirmed and received ledger statuses are separate. No contractual due date was supplied; therefore no overdue amount is inferred.")
        st.divider()
        st.markdown("#### 3 · One supplier, one explainable decision")
        _dc_supplier=st.selectbox("Select supplier for management recommendation",_dc_results["Supplier"].tolist(),key="sjb_dec_supplier_5963")
        _dc_one=_dc_results.loc[_dc_results["Supplier"].eq(_dc_supplier)].iloc[0]
        st.markdown(f"**Suggested next step: {_dc_one['Suggested action']}** · {_dc_one['Priority']}")
        st.write(_dc_one["Evidence-based explanation"])
        st.write(f"**Owner / follow-up:** {_dc_one['Action owner / next step']}")
        _dc_a,_dc_b,_dc_c,_dc_d=st.columns(4)
        _dc_a.metric("Current gross margin",f"{_dc_one['Gross Margin %']:.1f}%" if pd.notna(_dc_one["Gross Margin %"]) else "No evidence")
        _dc_b.metric("Delivery performance",f"{_dc_one['On-time Delivery %']:.1f}%" if pd.notna(_dc_one["On-time Delivery %"]) else "No evidence")
        _dc_c.metric("Confirmed, not received",f"€{_dc_one['Confirmed funding not received EUR']:,.0f}" if pd.notna(_dc_one["Confirmed funding not received EUR"]) else "No evidence")
        _dc_d.metric("Assumed cost-only GP / 52W",f"€{_dc_one['Cost-only GP sensitivity 52W EUR']:,.0f}" if pd.notna(_dc_one["Cost-only GP sensitivity 52W EUR"]) else "No evidence")
        st.caption(f"**Data quality:** {_dc_one['Evidence status']}. **JBP status:** {_dc_one['Supplier JBP status']}. On-time uses {_dc_one['Delivery evidence count']} flagged delivery invoice(s). Delivery performance is scored only with at least 5 flags.")
        with st.expander("Show supplier-level evidence and every decision trigger",expanded=False):
            _dc_fields=["Supplier","Priority","Suggested action","Evidence-based explanation","Risk flags",
                "Gross Margin %","On-time Delivery %","Delivery evidence count","Stock Cover Weeks","Lead Time Days",
                "Confirmed funding not received EUR","Received funding EUR","Net invoice evidence EUR",
                "Cost-only GP sensitivity 52W EUR","Annualized cost basis 52W EUR","Supplier JBP status","Evidence status"]
            st.dataframe(_dc_results[_dc_fields],hide_index=True,width="stretch")
        st.download_button("⬇ Export decisions + underlying scorecard (.xlsx)",
            data=sjb_xlsx_report({"Decision Review TEST":_dc_results.drop(columns=["Risk count","Funding follow-up"]),
                "Original Supplier Scorecard":_sj_score.drop(columns=["_Supplier_Key"],errors="ignore"),
                "JBP Source Actions":_dc_actions,
                "Method & Assumptions":pd.DataFrame([
                    {"Item":"Model","Explanation":"Rule-based review cues, not statistical predictions or approved decisions"},
                    {"Item":"Transaction period","Explanation":f"{_sj_start.isoformat()} to {_sj_end.isoformat()}"},
                    {"Item":"Cost sensitivity","Explanation":f"52 * snapshot weekly COGS * {float(_dc_cost):.1f}% assumed unit cost saving"},
                    {"Item":"Gross margin floor","Explanation":f"User-defined {float(_dc_margin):.1f}%"},
                    {"Item":"Delivery threshold","Explanation":f"User-defined {float(_dc_delivery):.1f}%, minimum 5 delivery flags"},
                    {"Item":"Stock buffer","Explanation":f"Lead time + {float(_dc_buffer):.1f} week(s)"},
                    {"Item":"Demo status","Explanation":"DEMO — not for real financial decisions" if _dc_demo else "Not marked demo; independent source validation required"},
                    {"Item":"Invoices vs run rate","Explanation":"Invoice ledger period is not annualized or mixed with weekly SKU cost run rate"},
                    {"Item":"Funding accounting","Explanation":"Requested, confirmed and received are separate; no funding is added into snapshot GP"},
                ])}),file_name="Supplier_Decision_Cockpit_TEST.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key="sjb_dec_export_5963")
        st.caption("Workflow: review decision → inspect Supplier Detail and Purchases/Funding → test Scenario & QA inside JBP → assign owner and save JBP action. No automatic agreement is made.")
    with _sj_negotiation_tab:
        st.markdown("### SKU Negotiation & JBP Scenario Engine")
        st.caption("Choose a supplier SKU; enter a requested cost increase (e.g. +2%), then compare responses and combined counteroffers. "
                   "Category and entire-business effects are calculated from the same uploaded Planogram Data. "
                   "All effects are conditional run-rate sensitivities, never forecasts or agreed contracts.")
        st.info("Source: uploaded SKU weekly units × unit price/cost, not invoice totals. "
                "The negotiation horizon is selected separately from the invoice reporting period. "
                "No demo figures are generated when Excel data is absent.")
        _ng_available=_sj_restricted.copy()
        _ng_available["Supplier"]=_ng_available["Supplier"].fillna("").astype(str).str.strip()
        _ng_names=sorted(_ng_available.loc[_ng_available["Supplier"].ne(""),"Supplier"].unique())
        if not _ng_names:
            st.warning("No supplier-linked SKU data in the uploaded file for this Store / Category selection.")
        else:
            _ng_u1,_ng_u2,_ng_u3,_ng_u4=st.columns([1.3,1.3,1.3,1])
            _ng_supplier=_ng_u1.selectbox("Supplier",_ng_names,key="sjb_ng_supplier_5967")
            _ng_sup=_ng_available[_ng_available["Supplier"].eq(_ng_supplier)]
            _ng_cat=_ng_u2.selectbox("Category",sorted(_ng_sup["Category"].unique()),key="sjb_ng_cat_5967")
            _ng_incat=_ng_sup[_ng_sup["Category"].eq(_ng_cat)]
            _ng_skus=sorted(_ng_incat["SKU"].unique())
            _ng_sku=_ng_u3.selectbox("SKU",_ng_skus,key="sjb_ng_sku_5967")
            _ng_horizon=_ng_u4.selectbox("Scenario horizon",[4,13,26,52],index=3,
                                         format_func=lambda w:f"{w} weeks",key="sjb_ng_horizon_5967")
            _ng_source=_ng_incat[_ng_incat["SKU"].eq(_ng_sku)]
            _ng_stores=set(_ng_source["Store"].astype(str))
            _ng_product=(_ng_source["Product"].iloc[0] if "Product" in _ng_source.columns else _ng_sku)
            st.caption(f"Selected: {_ng_product} | {_ng_sku} | {_ng_supplier} | {_ng_cat} | "
                       f"{_sj_store} | {len(_ng_stores)} store(s). "
                       "If Store scope is All Stores, selected SKU changes in all matching stores.")
            st.markdown("**1 · Enter the supplier's proposal and your negotiation alternatives**")
            _ng_a,_ng_b,_ng_c=st.columns(3)
            _ng_raise=_ng_a.number_input("Supplier asks: unit-cost increase %",min_value=0.0,max_value=200.0,
                                          value=2.0,step=0.5,key="sjb_ng_increase_5967")
            _ng_reduce=_ng_b.number_input("Negotiated unit-cost REDUCTION %",min_value=0.0,max_value=100.0,
                                           value=2.0,step=0.5,key="sjb_ng_reduce_5967")
            _ng_support=_ng_c.number_input("Additional supplier funding ASK, total EUR",min_value=0.0,
                                            value=0.0,step=100.0,key="sjb_ng_support_5967")
            _ng_d,_ng_e,_ng_g=st.columns(3)
            _ng_retail=_ng_d.number_input("Retail price change %",min_value=-99.0,max_value=200.0,
                                          value=2.0,step=0.5,key="sjb_ng_retail_5967")
            _ng_vol=_ng_e.number_input("Assumed units change after retail price %",min_value=-100.0,max_value=1000.0,
                                       value=-2.0,step=0.5,key="sjb_ng_vol_5967",
                                       help="Manual assumption, not an inferred demand elasticity or forecast.")
            _ng_floor=_ng_g.number_input("Minimum category gross margin % (guardrail)",min_value=0.0,
                                         max_value=100.0,value=0.0,step=0.5,key="sjb_ng_floor_5967")
            _ng_alts=_sj_snap.loc[_sj_snap["Category"].astype(str).eq(_ng_cat) &
                _sj_snap["SKU"].astype(str).ne(_ng_sku)].copy()
            _ng_alt_codes=[]
            for _ng_csku,_ng_cgroup in _ng_alts.groupby("SKU"):
                if _ng_stores.issubset(set(_ng_cgroup["Store"].astype(str))):
                    _ng_alt_codes.append(str(_ng_csku))
            _ng_mix1,_ng_mix2=st.columns(2)
            _ng_sub=_ng_mix1.selectbox("SKU mix: transfer units to another SKU (optional)",
                ["No replacement"]+sorted(_ng_alt_codes),key="sjb_ng_sub_5967")
            _ng_mix=_ng_mix2.slider("SKU unit-transfer assumption %",0.0,100.0,20.0,5.0,
                key="sjb_ng_mix_5967")
            st.caption("A price change does not automatically cause a predicted demand change. "
                       "Enter your expected volume response manually. SKU mix assumes transferred demand "
                       "and available replenishment; it does not prove substitution or shelf feasibility.")
            try:
                _ng_table,_ng_baseline=sjb_negotiation_scenarios(_sj_snap,_ng_supplier,_ng_cat,_ng_sku,
                    store=_sj_store,weeks=int(_ng_horizon),supplier_cost_increase_pct=_ng_raise,
                    cost_counteroffer_pct=_ng_reduce,retail_price_change_pct=_ng_retail,
                    price_volume_change_pct=_ng_vol,extra_funding_eur=_ng_support,
                    substitute_sku=None if _ng_sub=="No replacement" else _ng_sub,
                    mix_transfer_pct=_ng_mix,category_margin_floor_pct=_ng_floor)
            except ValueError as _ng_error:
                st.error(f"Negotiation calculations blocked: {_ng_error}")
                _ng_table=pd.DataFrame()
            if not _ng_table.empty:
                st.markdown("**2 · Compare SKU / category / whole-company impacts**")
                _ng_viewcols=["Scenario","SKU GP Δ EUR","Category GP Δ EUR","Category GM Δ pp",
                    "Business GP Δ EUR","Supplier GP Δ EUR","Conditional new funding EUR",
                    "Conditional GP + support Δ EUR","Meets category GM floor","Decision rank"]
                st.dataframe(_ng_table[_ng_viewcols],hide_index=True,width="stretch",
                    column_config={c:st.column_config.NumberColumn(c,format="€%.0f") for c in
                     ["SKU GP Δ EUR","Category GP Δ EUR","Business GP Δ EUR",
                      "Supplier GP Δ EUR","Conditional new funding EUR","Conditional GP + support Δ EUR"]})
                _ng_raise_row=_ng_table.loc[_ng_table["Scenario"].eq("Supplier asks cost increase")].iloc[0]
                _ng_r1,_ng_r2,_ng_r3,_ng_r4=st.columns(4)
                _ng_r1.metric("Supplier's requested increase",f"+{_ng_raise:.1f}%")
                _ng_r2.metric(f"SKU GP impact / {_ng_horizon}W",f"€{_ng_raise_row['SKU GP Δ EUR']:,.0f}")
                _ng_r3.metric(f"Category GP impact / {_ng_horizon}W",f"€{_ng_raise_row['Category GP Δ EUR']:,.0f}")
                _ng_r4.metric(f"Company GP impact / {_ng_horizon}W",f"€{_ng_raise_row['Business GP Δ EUR']:,.0f}")
                st.caption("Category and company figures are whole-source denominators, including all stores. "
                    "A single SKU change cannot be applied twice to business totals. Cost-only impacts keep "
                    "prices and units fixed. Funding remains conditional and EXCLUDED from recognized GP.")
                _ng_rank=_ng_table[_ng_table["Decision rank"].eq(1)]
                if len(_ng_rank):
                    _ng_best=_ng_rank.iloc[0]
                    st.info(f"Highest positive, margin-eligible operating-GP SCENARIO under your assumptions: "
                        f"{_ng_best['Scenario']} — modeled category GP effect "
                        f"€{_ng_best['Category GP Δ EUR']:,.0f} / {_ng_horizon}W (excluding funding). "
                        "This is NOT an approved or probability-weighted optimum; feasibility and supplier terms must be validated.")
                else:
                    st.warning("No positive scenario meets the current category-margin guardrail. "
                               "Do not manufacture a positive JBP target.")
                _ng_detailed=_ng_table[["Scenario","Category Sales Δ EUR","Category COGS Δ EUR",
                    "Category GP Δ EUR","Category GM after %","Business Sales Δ EUR",
                    "Business GP Δ EUR","Business GM after %","Scenario basis"]]
                with st.expander("Financial bridge, formulas and full audit trail",expanded=False):
                    st.write("Uploaded baseline for the same horizon (EUR ex VAT)")
                    st.dataframe(pd.DataFrame([_ng_baseline]),hide_index=True,width="stretch")
                    st.dataframe(_ng_detailed,hide_index=True,width="stretch")
                    st.markdown("**Formulas:** Baseline SKU sales = weekly units × selling price × weeks. "
                                "Baseline GP = sales − (units × unit cost × weeks). "
                                "Supplier cost increase GP Δ = − selected SKU baseline COGS × requested %. "
                                "Retail price scenario recomputes both sales and COGS using manually assumed units. "
                                "Mix transfers units between same-category SKUs within matching stores. "
                                "Category/company GP Δ is the exact changed SKU contribution, not a percentage uplift "
                                "applied to every SKU. Funding is separate and conditional.")
                st.markdown("**3 · Scenario-derived annual JBP proposal (Draft only)**")
                _ng_choose=st.selectbox("Choose a scenario to prepare for JBP review",
                    _ng_table["Scenario"].tolist(),key="sjb_ng_choose_5967")
                _ng_chosen=_ng_table.loc[_ng_table["Scenario"].eq(_ng_choose)].iloc[0]
                _ng_year=int(_sj_year_from_book or _sj_end.year)
                _ng_ownercol,_ng_duecol=st.columns(2)
                _ng_owner=_ng_ownercol.text_input("Responsible buyer / owner (required)",
                    value="",key="sjb_ng_owner_5967")
                _ng_due=_ng_duecol.date_input("Review due date",value=_sj_end,
                    key="sjb_ng_due_5967")
                _ng_proposal=None
                if _ng_owner.strip():
                    _ng_proposal=sjb_negotiation_jbp_draft(_ng_chosen,_ng_baseline,
                        _ng_supplier,_ng_sku,_ng_cat,_sj_store,_ng_year,_ng_owner,_ng_due,
                        assumptions_note="Approval and buyer feasibility required; SKU range/cannibalization unknown",
                        demo=_dc_demo)
                    _ng_draftcols=st.columns(4)
                    _ng_draftcols[0].metric("Supplier annual SALES target (draft)",f"€{_ng_proposal['Sales Target EUR']:,.0f}")
                    _ng_draftcols[1].metric("Supplier annual GP target (draft)",f"€{_ng_proposal['GP Target EUR']:,.0f}")
                    _ng_draftcols[2].metric("Additional funding ASK (draft)",f"€{_ng_proposal['Funding Ask EUR']:,.0f}")
                    _ng_draftcols[3].metric("Cost saving ASK (draft)",f"€{_ng_proposal['Cost Saving Target EUR']:,.0f}")
                    st.caption("Automatically calculated from the selected scenario and 52×current weekly "
                               "supplier baseline. NOT a statistical sales forecast, supplier agreement, "
                               "confirmed funding or recommended target without buyer sign-off.")
                _ng_p_tag=(str(_sj_year_from_book or "current")+"_"+
                    str(_sj_source_label).replace(".","_").replace(" ","_")+"_"+_sj_source_fingerprint)
                if st.button("Add selected SCENARIO as DRAFT in JBP Action Plan",
                             disabled=not bool(_ng_owner.strip()),key="sjb_ng_stage_5967"):
                    _ng_to_add=sjb_negotiation_jbp_draft(_ng_chosen,_ng_baseline,
                        _ng_supplier,_ng_sku,_ng_cat,_sj_store,_ng_year,_ng_owner,_ng_due,
                        demo=_dc_demo)
                    _ng_queue=st.session_state.setdefault("sjb_ng_queue_5967",[])
                    _ng_queue.append({"plan_tag":_ng_p_tag,"token":len(_ng_queue)+1,
                                      "row":_ng_to_add})
                    st.success("Draft scenario queued for JBP Action Plan below. Review and SAVE / DOWNLOAD "
                               "the JBP file to persist it; nothing is approved or posted to invoices.")
                st.download_button("⬇ Export SKU negotiation comparison and evidence (.xlsx)",
                    data=sjb_xlsx_report({"Negotiation Scenarios":_ng_table,
                        "Uploaded Baseline":pd.DataFrame([_ng_baseline]),
                        "Selected Source SKUs":_sj_snap.loc[_sj_snap["Category"].astype(str).eq(_ng_cat) &
                            _sj_snap["SKU"].astype(str).eq(_ng_sku)].copy(),
                        "Method & Warnings":pd.DataFrame({"Important": [
                            "Scenario, not forecast: assumptions are manually entered",
                            "Whole category and business are computed from the same uploaded Planogram Data snapshot",
                            "Invoice ledger, Purchase Orders and recorded funding are NOT mixed into scenario GP",
                            "Only the selected supplier SKU and selected store scope change",
                            "Funding-only proposals are excluded from the automatic operating-GP ranking",
                            "Additional funding is conditional, never booked GP without verified settlement",
                            "2024/2025 histories may be synthetic; no real historical target model is inferred",
                            "Category/company impacts are based on unchanged portfolio aside from chosen SKU"]})}),
                    file_name="Supplier_SKU_Negotiation_Scenarios_TEST.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="sjb_ng_export_5967")
    with _sj_tab1:
        st.markdown("### Supplier Ranking — Sales / GP / Purchases / Support")
        _sj_showcols=["Spend Rank","Supplier","Rank Basis","Actual Invoice Spend EUR",f"Est COGS {_sj_weeks}W EUR", "Purchase Orders EUR","Sales Share %","Weekly Net Sales EUR","Weekly Gross Profit EUR","Gross Margin %","Actual Purchase Share %","Funding Requested EUR","Funding Confirmed EUR","Funding Received EUR","Payment Term Days","Lead Time Days","On-time Delivery %","Delivered / Ordered %","Stock Cover Weeks","Stores Carrying","SKU Count"]
        _sj_display=_sj_score[_sj_showcols].copy()
        if _sj_actual_invoice_cnt==0:
            _sj_display["Actual Invoice Spend EUR"]=np.nan
            _sj_display["Actual Purchase Share %"]=np.nan
        if _sj_p.empty:
            _sj_display["Purchase Orders EUR"]=np.nan
            _sj_display["On-time Delivery %"]=np.nan
            _sj_display["Delivered / Ordered %"]=np.nan
        if _sj_f.empty:
            for _scol in ("Funding Requested EUR","Funding Confirmed EUR","Funding Received EUR"):
                _sj_display[_scol]=np.nan
        st.dataframe(_sj_display,width="stretch",hide_index=True)
        st.caption("Funding Requested = an ask, Funding Confirmed = an approved-but-not-yet-received ledger stage, "
                   "Funding Received = recorded settlement. These mutually exclusive agreement states are NOT "
                   "cumulative cashflows. Reconcile by Agreement ID; do not calculate a receivable simply by "
                   "subtracting the displayed totals.")
        st.caption("Blank evidence cells mean no invoice / funding records were supplied, NOT verified zero spend or zero supplier support.")
        st.caption("Sales Share and GP are current snapshot run-rate measures. Invoices and funding come from the selected reporting period. The COGS run-rate estimate is NOT an actual purchase or a forecast.")
        _sj_ch= _sj_score.head(12).copy()
        _sj_chart_metric = "Actual Invoice Spend EUR" if _sj_actual_invoice_cnt else f"Est COGS {_sj_weeks}W EUR"
        if len(_sj_ch)>1:
            st.bar_chart(_sj_ch.set_index("Supplier")[_sj_chart_metric])
        st.download_button("⬇ Download Supplier 360 (.xlsx)",data=sjb_xlsx_report({"Supplier Scorecard":_sj_display,"Purchases":_sj_p,"Funding":_sj_f,"Supplier Profile":_sj_profiles}),file_name="Supplier_JBP_360.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key="sjb_score_export_5957")
    with _sj_tab2:
        st.markdown("### Selected Supplier — Commercial Profile")
        _sj_sup=st.selectbox("Supplier",_sj_score["Supplier"].tolist(),key="sjb_supplier_detail_5957")
        _sjd=_sj_score[_sj_score["Supplier"].eq(_sj_sup)].iloc[0]
        _sja,_sjb,_sjc,_sjd_col=st.columns(4)
        _sja.metric("Sales Share",f"{_sjd['Sales Share %']:.1f}%" if pd.notna(_sjd['Sales Share %']) else "—")
        _sjb.metric("Weekly GP",f"€{_sjd['Weekly Gross Profit EUR']:,.0f}")
        _sjc.metric("Gross Margin",f"{_sjd['Gross Margin %']:.1f}%" if pd.notna(_sjd['Gross Margin %']) else "—")
        _sjd_col.metric("Stock at Cost",f"€{_sjd['Inventory Cost EUR']:,.0f}")
        _sj_prof=_sj_profiles[_sj_profiles["_Supplier_Key"].eq(str(_sj_sup).casefold())] if not _sj_profiles.empty else pd.DataFrame()
        if not _sj_prof.empty:
            st.markdown("**Supplier Profile — annual workbook / uploaded ledger**")
            _sj_contact_data=any(_sj_prof[_c].fillna("").astype(str).str.strip().ne("").any() for _c in ("Contact_Name","Contact_Email") if _c in _sj_prof)
            if not _sj_contact_data:
                st.info("Supplier identity is present, but no verified contact names/emails are available. These profile fields still require buyer input.")
            st.dataframe(_sj_prof.drop(columns=["_Supplier_Key"],errors="ignore"),hide_index=True,width="stretch")
        else:
            st.info("Supplier contact, MOQ, quality, risk and contract data were not provided. Use the Supplier Profile worksheet in the input template.")
        st.markdown("**Commercial support (not automatically recognized in GP)**")
        st.dataframe(pd.DataFrame([{
            "Requested €":_sjd["Funding Requested EUR"] if not _sj_f.empty else np.nan,
            "Confirmed €":_sjd["Funding Confirmed EUR"] if not _sj_f.empty else np.nan,
            "Received €":_sjd["Funding Received EUR"] if not _sj_f.empty else np.nan,
            "Invoice Purchases €":_sjd["Actual Invoice Spend EUR"] if _sj_actual_invoice_cnt else np.nan,
            "Purchase Orders €":_sjd["Purchase Orders EUR"] if not _sj_p.empty else np.nan,
            "Payment Term Days":_sjd["Payment Term Days"],
            "Lead Time Days":_sjd["Lead Time Days"],"On-Time Delivery %":_sjd["On-time Delivery %"],
        }]),hide_index=True,width="stretch")
        st.caption("Requested funding is not an agreement; Confirmed is not cash received; Received is a separate "
                   "current agreement status. Invoice spend excludes purchase orders and includes negative credit "
                   "notes. Payment term is supplier credit days; lead time is replenishment time. "
                   "On-time delivery uses only valid flagged invoice rows and may have a small sample.")
        _sj_skus=_sj_restricted[_sj_restricted["Supplier"].astype(str).str.strip().str.casefold().eq(str(_sj_sup).casefold())].copy()
        _sj_skus["Weekly Net Sales EUR"] = pd.to_numeric(_sj_skus["Weekly_Units"],errors="coerce").fillna(0)*pd.to_numeric(_sj_skus["Unit_Price"],errors="coerce").fillna(0)
        _sj_skus["Weekly COGS EUR"] = pd.to_numeric(_sj_skus["Weekly_Units"],errors="coerce").fillna(0)*pd.to_numeric(_sj_skus["Unit_Cost"],errors="coerce").fillna(0)
        _sj_skus["Weekly GP EUR"]=_sj_skus["Weekly Net Sales EUR"]-_sj_skus["Weekly COGS EUR"]
        st.markdown("**Supplied Products**")
        st.dataframe(_sj_skus[["Store","Category","SKU","Product","Weekly_Units","Weekly Net Sales EUR","Weekly COGS EUR","Weekly GP EUR","Payment_Term_Days","Lead_Time_Days"]],hide_index=True,width="stretch")
        if _sj_skus.empty:st.info("Supplier is found in the purchase/funding ledger but not in the current product snapshot.")
    with _sj_tab3:
        st.markdown("### Purchases & Funding Evidence")
        _sp_tab1,_sp_tab2=st.tabs(["Purchase Ledger","Supplier Funding Ledger"])
        with _sp_tab1:
            st.dataframe(_sj_p.drop(columns=["_Supplier_Key"],errors="ignore"),hide_index=True,width="stretch")
            st.caption("Invoice/Credit Note = recorded purchase value; Purchase Order = order value, NOT necessarily still open. Actual receipt or open-balance status cannot be inferred from a PO.")
        with _sp_tab2:
            st.dataframe(_sj_f.drop(columns=["_Supplier_Key"],errors="ignore"),hide_index=True,width="stretch")
            st.caption("Agreement stages are mutually exclusive. Update status rather than add the same agreement again under another status; otherwise the report counts duplicate commitments.")
        st.download_button("⬇ Download Purchase & Funding Detail (.xlsx)",data=sjb_xlsx_report({"Purchases":_sj_p,"Funding":_sj_f}),file_name="Supplier_Purchases_Funding.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key="sjb_ledger_export_5957")
    with _sj_tab4:
        st.markdown("### Joint Business Plan — Annual Targets & Follow-up")
        st.caption("Draft commercial plans, NOT actual purchases, received support, or approved agreements. Values are taken from your selected annual workbook when present.")

        with st.expander("Annual JBP Target Planner — all suppliers (DRAFT)",expanded=True):
            st.info("Build a traceable supplier-by-supplier annual TARGET SCENARIO from the uploaded weekly SKU snapshot. "
                    "The system calculates the target amounts automatically; volume growth, cost saving and extra supplier support are explicitly entered assumptions, NOT predicted or agreed results. "
                    "2024/2025 master history is synthetic and is not used to infer growth.")
            _tp_year_options=sorted(set([int(_sj_date.today().year),int(_sj_date.today().year)+1,int(_sj_year_from_book or _sj_date.today().year)]))
            _tp_year=st.selectbox("Draft plan year",_tp_year_options,index=len(_tp_year_options)-1,key="sjb_tp_year_5974")
            _tp_source=_sj_score.loc[_sj_score["SKU Count"].gt(0),
                ["Supplier", "SKU Count", "Weekly Net Sales EUR", "Weekly COGS EUR", "Weekly Gross Profit EUR"]].copy()
            _tp_known={str(n).strip().casefold() for n in _tp_source['Supplier']}
            _tp_book_targets=_sj_book.get('targets',pd.DataFrame()) if _sj_book is not None else pd.DataFrame()
            if not _tp_book_targets.empty and 'Supplier' in _tp_book_targets:
                _tp_unmatched=_tp_book_targets.loc[
                    ~_tp_book_targets['Supplier'].fillna('').astype(str).str.strip().str.casefold().isin(_tp_known),
                    ['Supplier']].drop_duplicates().copy()
                if not _tp_unmatched.empty:
                    st.warning(f"{len(_tp_unmatched)} annual-plan supplier names have no active SKU baseline in the selected scope. "
                               "They are retained in the source JBP but EXCLUDED from invented run-rate targets.")
                    with st.expander("Unmatched JBP supplier names — reconcile before approval",expanded=False):
                        st.dataframe(_tp_unmatched,hide_index=True,width="stretch")
            if _sj_year_from_book and int(_tp_year)!=int(_sj_year_from_book):
                st.info(f"New draft period {_tp_year}; the uploaded JBP actions/targets belong to {_sj_year_from_book}. "
                        "They remain separate historical/source-period records and are not silently converted to the new year.")
            if _tp_source.empty:
                st.warning("No supplier SKU snapshot available to construct annualized JBP targets.")
            else:
                _tp_mode=st.radio("Supplier target input method",
                    ["Policy-derived negotiation suggestions (scenario)","Manual assumptions (start at zero)"],
                    horizontal=True,key="sjb_tp_mode_5975")
                _tp_floor,_tp_cap,_tp_growth,_tp_fundingrate=40.0,5.0,0.0,0.0
                if _tp_mode.startswith("Policy-derived"):
                    st.caption("AUTO-SIZED NEGOTIATION ASK: supplier-specific cost reduction mathematically required to approach "
                               "your margin floor. This is not an achievable-growth prediction, approved saving, or forecast.")
                    _tp_controls=st.columns(4)
                    _tp_floor=_tp_controls[0].number_input("Policy gross margin floor %",0.0,75.0,40.0,1.0,key="sjb_tp_floor_5975")
                    _tp_cap=_tp_controls[1].number_input("Negotiation saving cap %",0.0,25.0,5.0,0.5,key="sjb_tp_cap_5975")
                    _tp_growth=_tp_controls[2].number_input("Volume planning assumption %",-50.0,100.0,0.0,1.0,key="sjb_tp_growth_5975")
                    _tp_fundingrate=_tp_controls[3].number_input("NEW support ASK % of annual COGS",0.0,10.0,0.0,0.5,key="sjb_tp_support_5975")
                    _tp_assumptions,_tp_evidence=sjb_policy_supplier_proposals(
                        _tp_source,_tp_floor,_tp_cap,_tp_growth,_tp_fundingrate)
                    _tp_insufficient=int(_tp_evidence['Proposal Status'].str.contains('NOT reachable').sum())
                    st.info(f"Calculated conditional cost-saving requests for {len(_tp_evidence)} active suppliers. "
                            f"{_tp_insufficient} cannot meet the chosen margin floor under the saving cap. "
                            "NEW funding ASK stays separate from operating GP and is not recognized income.")
                    st.dataframe(_tp_evidence,hide_index=True,width="stretch")
                else:
                    _tp_evidence=pd.DataFrame()
                    _tp_assumptions=_tp_source[["Supplier"]].copy()
                    _tp_assumptions["Assumed Volume Change %"]=0.0
                    _tp_assumptions["Assumed Unit Cost Saving %"]=0.0
                    _tp_assumptions["NEW Unbooked Funding Ask EUR"]=0.0
                    st.caption("Manual baseline starts at zero; enter your own assumptions. No automated demand forecast is implied.")
                _tp_key="sjb_tp_editor_5975_"+_sj_source_fingerprint+"_"+str(_sj_store)+"_"+str(_sj_cat)+"_"+str(_tp_year)+"_"+str(_tp_mode)+"_"+str((_tp_floor,_tp_cap,_tp_growth,_tp_fundingrate))
                st.caption("Editable drafts: proposal figures remain assumptions to validate with suppliers; changing them does NOT edit the original JBP workbook.")
                _tp_edited=st.data_editor(_tp_assumptions,hide_index=True,width="stretch",num_rows="fixed",key=_tp_key,
                    disabled=["Supplier"],column_config={
                        "Assumed Volume Change %":st.column_config.NumberColumn("Assumed Volume Change %",min_value=-100.0,max_value=300.0,format="%.1f"),
                        "Assumed Unit Cost Saving %":st.column_config.NumberColumn("Assumed Unit Cost Saving %",min_value=0.0,max_value=100.0,format="%.1f"),
                        "NEW Unbooked Funding Ask EUR":st.column_config.NumberColumn("NEW Unbooked Funding Ask EUR",min_value=0.0,format="€%.0f")})
                try:
                    _tp_drafts=sjb_build_supplier_target_drafts(_tp_source.merge(
                        _sj_score[["Supplier","Funding Received EUR","Funding Confirmed EUR"]],on="Supplier",how="left"),
                        _tp_edited,_tp_year)
                except (ValueError,KeyError,TypeError) as _tp_error:
                    st.error("JBP Target Planner input check: " + str(_tp_error))
                    _tp_drafts=pd.DataFrame()
                if not _tp_drafts.empty:
                    _tp_a,_tp_b,_tp_c,_tp_d=st.columns(4)
                    _tp_a.metric("Annualized baseline sales",f"€{_tp_drafts['Base Sales 52W EUR'].sum():,.0f}")
                    _tp_b.metric("Draft sales target",f"€{_tp_drafts['Draft Sales Target EUR'].sum():,.0f}")
                    _tp_c.metric("Draft operating GP improvement",f"€{_tp_drafts['Draft GP Delta EUR'].sum():+,.0f}")
                    _tp_d.metric("NEW supplier funding ask",f"€{_tp_drafts['NEW Unbooked Funding Ask EUR'].sum():,.0f}")
                    st.dataframe(_tp_drafts,hide_index=True,width="stretch")
                    _tp_notes=pd.DataFrame([
                        {"Rule":"Source","Meaning":f"{_sj_source_label}; store {_sj_store}; category {_sj_cat}; 52× weekly snapshot, NOT booked annual actuals"},
                        {"Rule":"Volume","Meaning":"Assumed scenario change to each supplier's weekly units; price and product mix fixed"},
                        {"Rule":"Cost saving","Meaning":"Applied to assumed future units × existing unit cost; not a negotiated saving"},
                        {"Rule":"Operating GP","Meaning":"Draft sales − draft COGS. NO supplier funding is added to operating GP"},
                        {"Rule":"Funding","Meaning":"NEW funding ask is hypothetical, separate from requested/confirmed/received funding ledger states"},
                        {"Rule":"Ledger period","Meaning":f"Received/confirmed columns refer ONLY to {_sj_start.isoformat()} through {_sj_end.isoformat()}, not automatically annualized"},
                        {"Rule":"Policy-derived saving","Meaning":"Cost saving ASK solves a buyer-entered gross-margin floor from current sales and cost, capped by buyer setting; it is NOT a negotiated rate"},
                        {"Rule":"Unreachable margin floor","Meaning":"Remaining 52-week GP gap is disclosed when the suggested saving cap prevents reaching the policy margin floor"},
                        {"Rule":"Supplier mapping","Meaning":"Annual-plan names without active SKU snapshot are NOT given made-up annual sales/COGS or targets"},
                        {"Rule":"Historical evidence","Meaning":"2024/2025 source history is demo; this model does not infer growth from it"},
                        {"Rule":"Status","Meaning":"Draft only. Buyer and supplier approval required before any contractual or financial use"},
                    ])
                    st.download_button("⬇ Download scenario-based JBP target drafts (.xlsx)",
                        data=sjb_xlsx_report({**{"Supplier Target Drafts":_tp_drafts,
                                                "Editable Assumptions":_tp_edited,
                                                "Calculation Method":_tp_notes},
                                              **({"Policy Recommendation QA":_tp_evidence} if not _tp_evidence.empty else {}),
                                              **({"Unmatched JBP Suppliers":_tp_unmatched} if '_tp_unmatched' in locals() and not _tp_unmatched.empty else {})}),
                        file_name=f"Supplier_JBP_Target_Drafts_{_tp_year}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="sjb_tp_download_5975_"+str(_tp_year)+"_"+str(_sj_store)+"_"+str(_sj_cat))
                    st.caption("Exports are DRAFT scenarios only. They do not overwrite JBP Targets, JBP Action Plan, invoice/funding ledgers or the Planogram snapshot.")

        with st.expander("JBP Target vs Actual Evidence + Funding Follow-up (NEW)",expanded=True):
            st.caption("JBP target values are plans. Customer sales and operating GP are NOT inferred from invoices, supplier funding, or weekly shelf run-rates. "
                       "Attainment percentages require buyer-marked verified FULL-YEAR finance data with an explicit source reference.")
            _ft_options=[]
            _ft_targets=pd.DataFrame()
            if _sj_book is not None and not _sj_book['targets'].empty:
                _ft_options.append('Uploaded JBP targets (source workbook)')
            if '_tp_drafts' in locals() and not _tp_drafts.empty:
                _ft_options.append('New scenario-based draft (not agreed)')
            if not _ft_options:
                st.info('Upload a JBP source with targets or generate a draft above before tracking the plan.')
            else:
                _ft_basis=st.radio('Targets to review',_ft_options,horizontal=True,key='sjb_ft_basis_5976')
                _ft_scenario=_ft_basis.startswith('New scenario')
                _ft_year=int(_tp_year if _ft_scenario else (_sj_year_from_book or _sj_end.year))
                _ft_targets=_tp_drafts.copy() if _ft_scenario else _sj_book['targets'].copy()
                _ft_cutoff=_sj_end
                st.caption(f'Plan year: {_ft_year} · Evidence cutoff: {_ft_cutoff.isoformat()} · JBP scope: {_sj_store} / {_sj_cat}. '
                           'Invoices and funding are selected for the entire plan year to cutoff, independently of the 13-week ranking period.')
                _ft_tpl=pd.DataFrame(columns=['Supplier','Year','Period Start','Period End','Actual Sales EUR',
                                                'Actual COGS EUR','Verification Status','Source Reference'])
                st.download_button('⬇ Blank finance actuals input template (.xlsx)',
                    data=sjb_xlsx_report({'Actuals':_ft_tpl}),file_name='JBP_Finance_Actuals_Template.xlsx',
                    mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',key='sjb_ft_template_5976')
                _ft_upload=st.file_uploader('Optional FINANCE annual/YTD actuals (Actuals sheet, XLSX only)',
                                           type=['xlsx'],key='sjb_ft_actuals_5976')
                _ft_actuals=pd.DataFrame()
                if _ft_upload is not None:
                    try:
                        _ft_read=pd.read_excel(BytesIO(_ft_upload.getvalue()),sheet_name='Actuals')
                        _ft_actuals=sjb_normalize_verified_actuals(_ft_read,as_of=_ft_cutoff)
                        st.info('Verified means user-marked with a source reference; no independent audit is performed. '
                                'Partial-year data cannot establish full-year attainment.')
                    except (ValueError,KeyError,TypeError) as _ft_err:
                        st.error('Finance evidence rejected: '+str(_ft_err))
                        _ft_actuals=pd.DataFrame()
                # Never allocate unscoped agreement lines to a specific store/category.
                _ft_f=sjb_scope_ledger(_sj_funding,_sj_store,_sj_cat,date_from=_sj_date(_ft_year,1,1),
                    date_to=_ft_cutoff,date_col='Funding_Date')
                _ft_p=sjb_scope_ledger(_sj_purchase,_sj_store,_sj_cat,date_from=_sj_date(_ft_year,1,1),
                    date_to=_ft_cutoff,date_col='Document_Date')
                if _sj_store!='All Stores' or _sj_cat!='All Categories':
                    st.warning('Finance actuals are accepted only for All Stores / All Categories because the template does not '
                               'contain location/category allocations. Select full scope to use uploaded finance totals.')
                    _ft_actuals=pd.DataFrame()
                try:
                    _ft_result,_ft_summary,_ft_flags=sjb_jbp_target_evidence(
                        _ft_targets,_sj_score,_ft_actuals,_ft_p,_ft_f,_ft_year,_ft_cutoff,
                        source_kind='scenario' if _ft_scenario else 'uploaded',
                        actions=_sj_book['actions'] if _sj_book is not None else pd.DataFrame())
                except (ValueError,KeyError,TypeError) as _ft_err:
                    st.error('JBP follow-up validation: '+str(_ft_err))
                    _ft_result,_ft_summary,_ft_flags=pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
                if not _ft_result.empty:
                    _ft_a,_ft_b,_ft_c,_ft_d=st.columns(4)
                    _ft_a.metric('Suppliers in annual plan',len(_ft_result))
                    _ft_b.metric('Full-year finance verified (user marked)',int(_ft_result['Finance Actuals Status'].eq('USER-MARKED VERIFIED — FULL YEAR').sum()))
                    _ft_c.metric('Supplier mappings missing',int(_ft_result['Snapshot Sales Run-Rate 52W EUR (NOT actual)'].isna().sum()))
                    _ft_d.metric('Funding agreement reviews',len(_ft_flags))
                    st.dataframe(_ft_result,hide_index=True,width='stretch')
                    if not _ft_flags.empty:
                        st.warning('Repeated agreement/status records detected: reconcile duplicate agreements or separate installments.')
                        st.dataframe(_ft_flags,hide_index=True,width='stretch')
                    _ft_export={'JBP Follow-up Evidence':_ft_result,'Control Summary':_ft_summary,
                                'Funding Review Flags':_ft_flags,
                                'Finance Actuals Source':_ft_actuals.drop(columns=['_Supplier_Key'],errors='ignore')}
                    st.download_button('⬇ Export JBP evidence follow-up (.xlsx)',
                        data=sjb_xlsx_report(_ft_export),
                        file_name=f'JBP_Target_Evidence_Followup_{_ft_year}.xlsx',
                        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                        key='sjb_ft_export_5976_'+str(_ft_year)+'_'+str(_ft_scenario))
                st.caption('Control: a draft funding ASK is never booked as GP, funding Received is not added to Confirmed/Requested, '
                           'and invoice purchases are never substituted for customer net sales or annual realized GP.')
        with st.expander("🔎 Calculation QA & JBP Scenario Lab — trace one supplier (TEST)",expanded=False):
            st.info("INFRASTRUCTURE TEST: supplier arithmetic, scoped invoices and funding are verified below. Any growth, saving and extra support are manual assumptions; no model-derived sales target or approved agreement is claimed.")
            _qa_options=_sj_score.loc[_sj_score["SKU Count"].gt(0),"Supplier"].astype(str).tolist()
            if _qa_options:
                _qa_default=next((i for i,s in enumerate(_qa_options) if str(s).casefold()=="private label supply"),0)
                _qa_supplier=st.selectbox("Supplier to audit",_qa_options,index=_qa_default,key="sjb_qa_supplier_5962")
                _qa_score_row=_sj_score[_sj_score["Supplier"].eq(_qa_supplier)].iloc[0]
                _qa_checks,_qa_sku,_qa_p,_qa_f,_qa_base=sjb_audit_supplier(
                    _sj_restricted,_sj_p,_sj_f,_qa_score_row,_qa_supplier)
                _qa_demo=bool((_sj_book is not None and "demo" in str(_sj_book.get("provenance","")).casefold())
                    or (not _sj_p.empty and _sj_p["Document_ID"].fillna("").astype(str).str.contains(r"(?i)^DEMO",regex=True).any())
                    or (not _sj_f.empty and _sj_f["Agreement_ID"].fillna("").astype(str).str.contains(r"(?i)^DEMO",regex=True).any()))
                if _qa_demo:
                    st.warning("DEMO / SYNTHETIC TRANSACTIONS DETECTED — use for testing only; not for financial approval or supplier negotiation.")
                st.caption(f"Audit basis: {_sj_store} / {_sj_cat}; snapshot weekly run-rate; purchases and funding from {_sj_start.isoformat()} through {_sj_end.isoformat()}. Source: {_sj_source_label}.")
                _qa1,_qa2,_qa3,_qa4=st.columns(4)
                _qa1.metric("Weekly Sales",f"€{_qa_base['Weekly Net Sales EUR']:,.2f}")
                _qa2.metric("Weekly COGS",f"€{_qa_base['Weekly COGS EUR']:,.2f}")
                _qa3.metric("Weekly GP",f"€{_qa_base['Weekly Gross Profit EUR']:,.2f}")
                _qa4.metric("Recomputed GM",f"{_qa_base['Gross Margin %']:.2f}%" if pd.notna(_qa_base['Gross Margin %']) else "—")
                _qa_failed=int(_qa_checks["Status"].eq("CHECK").sum())
                _qa_passed=int(_qa_checks["Status"].eq("PASS").sum())
                _qa_missing=int(_qa_checks["Status"].eq("NO EVIDENCE").sum())
                if _qa_failed: st.error(f"{_qa_failed} value(s) differ from Supplier Ranking. Resolve these before decision use.")
                else: st.success(f"{_qa_passed} recomputation checks passed; {_qa_missing} indicator(s) have no evidence (not zero).")
                st.dataframe(_qa_checks,hide_index=True,width="stretch")
                with st.expander("Source-line evidence — SKU, invoices and funding",expanded=False):
                    st.markdown("**SKU-by-SKU arithmetic (weeks, ex-VAT)**")
                    st.dataframe(_qa_sku,hide_index=True,width="stretch")
                    st.markdown("**In-scope invoices, POs, credit notes (not all purchase orders count as spend)**")
                    st.dataframe(_qa_p.drop(columns=["_Supplier_Key"],errors="ignore"),hide_index=True,width="stretch")
                    st.markdown("**In-scope supplier support by current status (not added to baseline GP)**")
                    st.dataframe(_qa_f.drop(columns=["_Supplier_Key"],errors="ignore"),hide_index=True,width="stretch")
                _qa_yr_targets=_sj_book["targets"] if _sj_book is not None else pd.DataFrame()
                _qa_yr_target=_qa_yr_targets[_qa_yr_targets["Supplier"].fillna("").astype(str).str.strip().str.casefold().eq(str(_qa_supplier).casefold())] if not _qa_yr_targets.empty and "Supplier" in _qa_yr_targets else pd.DataFrame()
                if not _qa_yr_target.empty:
                    st.markdown("**Excel JBP target (input, NOT system-optimized)**")
                    _qa_target_columns=[c for c in ["Supplier","Annualized Sales Basis EUR","Draft Sales Target EUR","Draft GP Target EUR","Draft Funding Ask EUR","Draft Cost Saving EUR","Plan Status"] if c in _qa_yr_target.columns]
                    st.dataframe(_qa_yr_target[_qa_target_columns],hide_index=True,width="stretch")
                    st.caption("Excel's annual target and source-period sales may have a different date basis than the 52-week snapshot run-rate; no target-achievement ratio is inferred here.")
                st.markdown("**What-if scenario — manually chosen assumptions (52-week constant mix, NOT a forecast)**")
                _qa_c1,_qa_c2,_qa_c3=st.columns(3)
                _qa_growth=_qa_c1.slider("Volume change %",min_value=-20,max_value=30,value=5,step=1,key="sjb_qa_growth_5962")
                _qa_saving=_qa_c2.slider("Unit cost saving %",min_value=0,max_value=15,value=2,step=1,key="sjb_qa_cost_5962")
                _qa_extra=_qa_c3.number_input("NEW, not-yet-booked support €",min_value=0.0,value=0.0,step=100.0,key="sjb_qa_support_5962")
                _qa_case=sjb_scenario_52w(_qa_base["Weekly Net Sales EUR"],_qa_base["Weekly COGS EUR"],_qa_growth,_qa_saving,_qa_extra)
                _qa_col1,_qa_col2,_qa_col3=st.columns(3)
                _qa_col1.metric("Base annualized GP",f"€{_qa_case['Base GP 52W EUR']:,.0f}")
                _qa_col2.metric("Scenario annualized GP",f"€{_qa_case['Scenario GP 52W EUR']:,.0f}")
                _qa_col3.metric("Scenario GP delta",f"€{_qa_case['Incremental Operating GP EUR']:+,.0f}")
                _qa_bridge=pd.DataFrame([{"Driver":"Weekly SKU GP × 52 (baseline)","Amount EUR":_qa_case["Base GP 52W EUR"]},
                    {"Driver":"Extra GP from ASSUMED volume","Amount EUR":_qa_case["GP from volume assumption EUR"]},
                    {"Driver":"Extra GP from ASSUMED cost reduction","Amount EUR":_qa_case["GP from cost saving assumption EUR"]},
                    {"Driver":"Scenario GP before supplier support","Amount EUR":_qa_case["Scenario GP 52W EUR"]},
                    {"Driver":"Additional proposed UNBOOKED funding (separate)","Amount EUR":_qa_case["Additional proposed unbooked funding EUR"]},
                    {"Driver":"Illustrative combined benefit vs baseline (not booked GP)","Amount EUR":_qa_case["Illustrative combined benefit EUR"]}])
                st.dataframe(_qa_bridge,hide_index=True,width="stretch")
                st.caption("Assumptions: volume scales proportionally for each current SKU, prices and SKU mix stay fixed; cost saving applies to new volume. Any supplier support is NEW and not booked; received/confirmed/requested funding is NOT automatically added again. 2024/2025 synthetic history is NOT used to learn growth. Displayed recommendations are not an approved JBP.")
                _qa_notes=pd.DataFrame([{"Control":"Snapshot SKU count","Value":len(_qa_sku)},
                    {"Control":"Invoice + credit note rows","Value":len(_qa_p[_qa_p["Transaction_Type"].isin(["Invoice","Credit Note"])])},
                    {"Control":"PO rows (excluded from invoice spend)","Value":len(_qa_p[_qa_p["Transaction_Type"].eq("Purchase Order")])},
                    {"Control":"Funding rows","Value":len(_qa_f)},
                    {"Control":"Transaction start","Value":_sj_start.isoformat()},
                    {"Control":"Transaction end","Value":_sj_end.isoformat()},
                    {"Control":"Data type","Value":"DEMO / SYNTHETIC" if _qa_demo else "Requires provenance verification"},
                    {"Control":"Decision readiness","Value":"TEST ONLY — independent real-data reconciliation required"}])
                st.download_button("⬇ Download selected supplier QA & scenario (.xlsx)",
                    data=sjb_xlsx_report({"QA Reconciliation":_qa_checks,"SKU Evidence":_qa_sku,
                        "Invoice PO Evidence":_qa_p,"Funding Evidence":_qa_f,
                        "Scenario Bridge":_qa_bridge,"Assumptions":_qa_notes}),
                    file_name="Supplier_JBP_Calculation_QA_TEST.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key="sjb_qa_export_5962")
            else:
                st.info("No SKU-linked supplier exists in the current scope; source matching is required first.")
        _sj_targets=_sj_book["targets"] if _sj_book is not None else pd.DataFrame()
        _sj_annual=_sj_book["annual_history"] if _sj_book is not None else pd.DataFrame()
        _sj_threey_kpi=_sj_book.get("three_year_kpi",pd.DataFrame()) if _sj_book is not None else pd.DataFrame()
        _sj_threey_targets=_sj_book.get("three_year_targets",pd.DataFrame()) if _sj_book is not None else pd.DataFrame()
        _sj_threey_actions=_sj_book.get("three_year_actions",pd.DataFrame()) if _sj_book is not None else pd.DataFrame()
        if not _sj_threey_kpi.empty:
            st.markdown("**2024–2026 Supplier Performance — Master Excel**")
            st.caption("2024/2025 = synthetic example data; 2026 = provided source. Net Sales and Recalc GP are historical period amounts, not actual purchase invoices. Percentages in this master are ratios, not percentage points.")
            _sj_trend_cols=[c for c in ["Year","Supplier","Net Sales EUR","COGS EUR","Recalc GP EUR","Gross Margin %","Business Sales Share %","Data Status"] if c in _sj_threey_kpi]
            _sj_threey_view=_sj_threey_kpi[_sj_trend_cols].copy()
            for _sj_pct_name in ("Gross Margin %","Business Sales Share %"):
                if _sj_pct_name in _sj_threey_view.columns:
                    _sj_threey_view[_sj_pct_name]=pd.to_numeric(_sj_threey_view[_sj_pct_name],errors="coerce")*100.0
            st.dataframe(_sj_threey_view,hide_index=True,width="stretch")
            with st.expander("2024–2026 JBP targets and historical action comparison",expanded=False):
                if not _sj_threey_targets.empty:
                    st.markdown("**Annual draft targets (not agreed funding or confirmed orders)**")
                    st.dataframe(_sj_threey_targets,hide_index=True,width="stretch")
                if not _sj_threey_actions.empty:
                    st.markdown("**Historical / draft action records**")
                    st.dataframe(_sj_threey_actions,hide_index=True,width="stretch")
        if not _sj_targets.empty:
            st.markdown("**Annual draft JBP targets (from Excel, read-only)**")
            _sj_score_supplier_keys=set(_sj_score["Supplier"].astype(str).str.strip().str.casefold())
            if _sj_store=="All Stores" and _sj_cat=="All Categories":
                _sj_targets_view=_sj_targets.copy()
            else:
                _sj_targets_view=sjb_filter_jbp_frame(_sj_targets,_sj_score["Supplier"].tolist())
            _sj_targets_view["Supplier Mapping Status"] = np.where(
                _sj_targets_view["Supplier"].fillna("").astype(str).str.strip().str.casefold().isin(_sj_score_supplier_keys),
                "Current snapshot match", "Not in selected snapshot — verify supplier mapping")
            st.dataframe(_sj_targets_view,hide_index=True,width="stretch")
            if not _sj_annual.empty and "Supplier" in _sj_annual:
                st.markdown("**Source-period supplier results (year-labelled, not invoice purchases)**")
                _sj_hist_view=(_sj_annual.copy() if _sj_store=="All Stores" and _sj_cat=="All Categories"
                               else sjb_filter_jbp_frame(_sj_annual,_sj_score["Supplier"].tolist()))
                _sj_hcols=[c for c in ["Supplier","Year","Net Sales EUR","COGS EUR","Source GP EUR","GP QA Rows","Provenance"] if c in _sj_hist_view]
                st.dataframe(_sj_hist_view[_sj_hcols],hide_index=True,width="stretch")
            st.caption("Annual target and source-period figures have different time bases; compare only after aligning their dates. Supplied 2026 source GP has Margin QA exceptions.")
        else:
            st.info("No JBP Targets sheet is loaded. Select the annual 2024/2025/2026 JBP workbook above to populate draft targets.")
        if _sj_book is not None:
            _sj_t1,_sj_t2,_sj_t3=st.columns(3)
            _sj_t1.metric("Annual Target Suppliers",len(_sj_targets))
            _sj_t2.metric("Annual Plan Actions",len(_sj_book["actions"]))
            _sj_t3.metric("Source Year",str(_sj_year_from_book) if _sj_year_from_book else "Unknown")
        _sj_expected_cols=["Supplier","Plan Period","Sales Target EUR","GP Target EUR","Funding Ask EUR","Cost Saving Target EUR","Action","Owner","Due Date","Status","Notes"]
        _sj_plan_tag=(str(_sj_year_from_book or "current")+"_"+str(_sj_source_label).replace(".","_").replace(" ","_")
                      +"_"+_sj_source_fingerprint)
        _sj_plan_key="sjb_actions_v5958_"+_sj_plan_tag
        _sj_saved_path=_sj_folder/f"Supplier_JBP_Actions_{_sj_year_from_book or 'current'}.xlsx"
        if _sj_plan_key not in st.session_state:
            _sj_uploaded_actions=_sj_book["actions"] if _sj_book is not None else pd.DataFrame()
            st.session_state[_sj_plan_key]=_sj_uploaded_actions.reindex(columns=_sj_expected_cols)
        # Only explicitly selected, source-fingerprinted negotiation proposals enter
        # the editable action table. Never mutate source Excel or accept a draft as agreed.
        _ng_pending=st.session_state.get("sjb_ng_queue_5967",[])
        _ng_applied=st.session_state.setdefault("sjb_ng_applied_5967",set())
        _ng_changed=False
        for _ng_item in _ng_pending:
            _ng_identity=(str(_ng_item["plan_tag"]),int(_ng_item["token"]))
            if _ng_item["plan_tag"]!=_sj_plan_tag or _ng_identity in _ng_applied:
                continue
            _ng_new_row=pd.DataFrame([_ng_item["row"]]).reindex(columns=_sj_expected_cols)
            st.session_state[_sj_plan_key]=pd.concat(
                [st.session_state[_sj_plan_key],_ng_new_row],ignore_index=True)
            _ng_applied.add(_ng_identity)
            _ng_changed=True
        if _ng_changed:
            _ng_revkey="sjb_ng_revision_5967_"+_sj_plan_tag
            st.session_state[_ng_revkey]=st.session_state.get(_ng_revkey,0)+1
            st.success("New negotiation draft(s) added to JBP Action Plan. Download or save to persist them.")
        _ng_rev=st.session_state.get("sjb_ng_revision_5967_"+_sj_plan_tag,0)
        # Local saved files never override freshly uploaded JBP actions.
        # Build allowed Supplier options BEFORE st.data_editor returns its edited frame.
        # Reading _sj_action in the column_config argument raises NameError on a fresh page.
        # Keep unmatched annual JBP suppliers in the options so legacy plans remain editable.
        _sj_editor_source = st.session_state[_sj_plan_key]
        _sj_editor_names = set(_sj_score["Supplier"].dropna().astype(str).str.strip())
        if "Supplier" in _sj_editor_source.columns:
            _sj_editor_names.update(_sj_editor_source["Supplier"].dropna().astype(str).str.strip())
        if not _sj_targets.empty and "Supplier" in _sj_targets.columns:
            _sj_editor_names.update(_sj_targets["Supplier"].dropna().astype(str).str.strip())
        _sj_editor_supplier_options = sorted(name for name in _sj_editor_names if name and name.lower() != "nan")
        st.markdown("**Editable JBP action plan**")
        _sj_action=st.data_editor(_sj_editor_source,num_rows="dynamic",hide_index=True,width="stretch",key="sjb_actions_editor_v5967_"+_sj_plan_tag+"_"+str(_ng_rev),column_config={
            "Supplier":st.column_config.SelectboxColumn("Supplier",options=_sj_editor_supplier_options),
            "Status":st.column_config.SelectboxColumn("Status",options=["Draft","To Negotiate","In Progress","Agreed","Completed","Blocked"]),
            "Sales Target EUR":st.column_config.NumberColumn("Sales Target EUR",min_value=0.0),
            "GP Target EUR":st.column_config.NumberColumn("GP Target EUR",min_value=0.0),
            "Funding Ask EUR":st.column_config.NumberColumn("Funding Ask EUR",min_value=0.0),
            "Cost Saving Target EUR":st.column_config.NumberColumn("Cost Saving Target EUR",min_value=0.0),
        })
        st.session_state[_sj_plan_key]=_sj_action.copy()
        _sj_actions_report={"Supplier Scorecard":_sj_display,"JBP Action Plan":_sj_action,"Purchases":_sj_p,"Funding":_sj_f,"Supplier Profile":_sj_profiles}
        if not _sj_targets.empty: _sj_actions_report["JBP Targets"]=_sj_targets
        if not _sj_annual.empty: _sj_actions_report["Annual Supplier Source"]=_sj_annual
        if not _sj_threey_kpi.empty:
            _sj_export_3y=_sj_threey_kpi.copy()
            for _sj_pct_name in ("Gross Margin %","Markup %","Business Sales Share %"):
                if _sj_pct_name in _sj_export_3y.columns:
                    _sj_export_3y[_sj_pct_name]=pd.to_numeric(_sj_export_3y[_sj_pct_name],errors="coerce")*100.0
            _sj_actions_report["3Y Supplier KPI"]=_sj_export_3y
        if not _sj_threey_targets.empty: _sj_actions_report["3Y JBP Targets"]=_sj_threey_targets
        if not _sj_threey_actions.empty: _sj_actions_report["3Y JBP Actions"]=_sj_threey_actions
        _sj_act1,_sj_act2=st.columns(2)
        with _sj_act1:
            st.download_button("⬇ Download JBP Plan (.xlsx)",data=sjb_xlsx_report(_sj_actions_report),file_name="Supplier_JBP_Action_Plan.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key="sjb_plan_download_5958_"+_sj_plan_tag)
        with _sj_act2:
            if st.button("💾 Save JBP Actions to Planogram folder",key="sjb_plan_save_5958_"+_sj_plan_tag):
                try:
                    from pathlib import Path as _SJ_Path
                    _sj_path=_sj_saved_path
                    _sj_bytes=sjb_xlsx_report({"JBP Action Plan":_sj_action})
                    _sj_path.write_bytes(_sj_bytes)
                    st.success(f"Saved: {_sj_path.name}")
                except Exception as _sj_exc:
                    st.error(f"Save failed: {_sj_exc}. Use the Excel download instead.")
        st.caption("Saved JBP actions are NOT auto-loaded; use uploaded JBP data as the active evidence. Funding Ask in JBP targets/actions does NOT count as confirmed/received funding until evidence is entered in the Funding ledger. Saving creates a separate actions workbook; original annual Excel remains unchanged.")
    with _sj_tab5:
        st.markdown(f"### SKU Working Capital — {_sj_store} / {_sj_cat}")
        st.caption("This uses the same annual JBP source and scope as the Supplier 360 scorecard. Working capital measures below are re-derived from source unit cost and stock, not purchase invoice totals.")
        _supplier_sku_table=_sj_restricted.copy()
        for _wc_col in ("Weekly_Units","Unit_Cost","Current_Stock_Units","Payment_Term_Days","Lead_Time_Days"):
            _supplier_sku_table[_wc_col]=pd.to_numeric(_supplier_sku_table[_wc_col],errors="coerce").fillna(0)
        _supplier_sku_table["Weekly COGS EUR"]=_supplier_sku_table["Weekly_Units"]*_supplier_sku_table["Unit_Cost"]
        _supplier_sku_table["Current Stock Cost EUR"]=_supplier_sku_table["Current_Stock_Units"]*_supplier_sku_table["Unit_Cost"]
        _supplier_sku_table["Stock Cover Weeks"] = np.where(_supplier_sku_table["Weekly COGS EUR"]>0,_supplier_sku_table["Current Stock Cost EUR"]/_supplier_sku_table["Weekly COGS EUR"],np.nan)
        _supplier_sku_table["Cash Gap Days"] = _supplier_sku_table["Stock Cover Weeks"]*7-_supplier_sku_table["Payment_Term_Days"]
        _supplier_sku_table=_supplier_sku_table[["Store","Category","SKU","Product","Supplier","Weekly_Units","Unit_Cost","Current_Stock_Units","Weekly COGS EUR","Current Stock Cost EUR","Payment_Term_Days","Lead_Time_Days","Stock Cover Weeks","Cash Gap Days"]]
        st.dataframe(_supplier_sku_table,hide_index=True,width="stretch")
        st.download_button("⬇ Download SKU Working Capital (.xlsx)",data=dataframe_to_xlsx_bytes(_supplier_sku_table,"Working Capital"),file_name=f"{store}_{category}_working_capital.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key="sjb_wc_export_5957")
    st.stop()



# =========================================================
# V5.9.39 — OBSERVATIONAL STORE-ADJUSTED PRICE RESPONSE MODEL
# Uses weekly Store x SKU data; no causal effect is claimed.
# If price variation is missing, the optimizer MUST show fallback.
# =========================================================
@st.cache_data(show_spinner=False, max_entries=12)
def promo_learn_demand_from_history(history_df, category_value):
    """Estimate SKU price response using *within-store* historical variation.

    Store fixed effects separate growing store coverage from price response.
    Calendar trend, seasonal terms and observed-store age are controls.
    Returns conservative fallback flags when real historical price evidence
    is missing, so an assumption is never passed off as a trained estimate.
    """
    fields = ["SKU", "Demand Method", "Elasticity Learned", "Promo Event Uplift %",
              "History Rows", "History Weeks", "History Stores", "Price Levels",
              "Price Range %", "Promo Rows", "Non-Promo Rows", "OOS Rows Excluded",
              "Price Source", "Model Note", "Backtest Model WAPE %", "Backtest Reference WAPE %"]
    empty = pd.DataFrame(columns=fields)
    if history_df is None or history_df.empty:
        return empty
    needed = {"Store", "Category", "SKU", "Week_Start"}
    if not needed.issubset(history_df.columns):
        return empty
    qty_col = next((v for v in ("Units_Sold", "Weekly_Units") if v in history_df.columns), None)
    if not qty_col:
        return empty
    h = history_df[history_df["Category"].astype(str).eq(str(category_value))].copy()
    if h.empty:
        return empty
    h["Store"] = h["Store"].astype(str)
    h["SKU"] = h["SKU"].astype(str)
    h["_Date"] = pd.to_datetime(h["Week_Start"], errors="coerce")
    h["_Units"] = pd.to_numeric(h[qty_col], errors="coerce")
    h = h.dropna(subset=["_Date", "_Units"])
    h = h[(h["_Units"] > 0) & np.isfinite(h["_Units"])].copy()
    if h.empty:
        return empty

    h["_Price"] = np.nan
    h["_PriceSource"] = "Missing"
    # A weekly actual selling price is best. Revenue / Units is next.
    # Base_Unit_Price is intentionally NOT a proxy for promotional price.
    for column in ("Actual_Unit_Price", "Unit_Price"):
        if column in h:
            value = pd.to_numeric(h[column], errors="coerce")
            valid = h["_Price"].isna() & value.gt(0) & np.isfinite(value)
            h.loc[valid, "_Price"] = value.loc[valid]
            h.loc[valid, "_PriceSource"] = column
    if "Revenue" in h:
        revenue = pd.to_numeric(h["Revenue"], errors="coerce")
        per_unit = revenue / h["_Units"].replace(0, np.nan)
        # Revenue / Units supersedes generic Unit_Price, but not actual price.
        valid = per_unit.gt(0) & np.isfinite(per_unit) & h["_PriceSource"].ne("Actual_Unit_Price")
        h.loc[valid, "_Price"] = per_unit.loc[valid]
        h.loc[valid, "_PriceSource"] = "Revenue / Units"
    h["_Promo"] = pd.to_numeric(h["Promo_Flag"], errors="coerce").fillna(0).gt(0).astype(float) if "Promo_Flag" in h else 0.0
    h["_OOS"] = pd.to_numeric(h["OOS_Days"], errors="coerce").fillna(0).gt(0) if "OOS_Days" in h else False
    h = h.dropna(subset=["_Price"])
    h = h[h["_Price"].gt(0)].copy()
    if h.empty:
        return empty
    # Multiple source files can contain exactly the same weekly rows. Do not
    # sum duplicate records from repeated uploads and inflate demand.
    h = h.sort_values(["Store", "SKU", "_Date"]).drop_duplicates(
        subset=["Store", "SKU", "_Date", "_Units", "_Price", "_Promo"], keep="last"
    )
    grouped = h.groupby(["Store", "SKU", "_Date"], as_index=False).agg(
        _Units=("_Units", "sum"),
        _Revenue=("_Units", "size"),
        _Price=("_Price", "mean"),
        _Promo=("_Promo", "max"),
        _OOS=("_OOS", "max"),
        _PriceSource=("_PriceSource", "first"),
    )
    # If rows correspond to separate store-week transactions, use a
    # sales-weighted price rather than unweighted mean.
    h["_Value"] = h["_Price"] * h["_Units"]
    sums = h.groupby(["Store", "SKU", "_Date"], as_index=False)[["_Units", "_Value"]].sum()
    sums["_WeightedPrice"] = sums["_Value"] / sums["_Units"].replace(0,np.nan)
    grouped = grouped.drop(columns=["_Units", "_Price", "_Revenue"]).merge(
        sums[["Store", "SKU", "_Date", "_Units", "_WeightedPrice"]],
        on=["Store", "SKU", "_Date"], how="inner"
    ).rename(columns={"_WeightedPrice":"_Price"})
    rows=[]
    for sku, original in grouped.groupby("SKU", sort=False):
        bad_oos = int(original["_OOS"].sum())
        g = original[~original["_OOS"]].copy()
        n=int(len(g)); weeks=int(g["_Date"].nunique()); stores=int(g["Store"].nunique())
        levels=int(g["_Price"].round(2).nunique())
        span=float(100*(g["_Price"].max()/g["_Price"].min()-1)) if n else 0
        promo=int(g["_Promo"].sum()); nonpromo=n-promo
        r = {"SKU":str(sku), "Demand Method":"Assumption fallback", "Elasticity Learned":np.nan,
             "Promo Event Uplift %":np.nan, "History Rows":n, "History Weeks":weeks,
             "History Stores":stores, "Price Levels":levels, "Price Range %":span,
             "Promo Rows":promo, "Non-Promo Rows":nonpromo,
             "OOS Rows Excluded":bad_oos,
             "Price Source":", ".join(sorted(g["_PriceSource"].unique())) if n else "—",
             "Model Note":"", "Backtest Model WAPE %":np.nan,
             "Backtest Reference WAPE %":np.nan}
        # We require changes WITHIN the same store, not price differences
        # between cheap and expensive stores (store-mix confounding).
        within_stores = sum(int(j["_Price"].round(2).nunique()>=3 and
                               j["_Price"].max()/j["_Price"].min()>=1.04)
                            for _,j in g.groupby("Store")) if n else 0
        if n < 24 or weeks < 16 or levels < 3 or span < 4 or not within_stores:
            r["Model Note"]="Insufficient observations or within-store price changes"
            rows.append(r); continue
        # Guard against single large bulk changes / errors and unstable price
        # series; the bounds are observational quality filters, not forecasts.
        x=g.copy().sort_values(["Store", "_Date"])
        x["_LogPrice"] = np.log(x["_Price"])
        x["_LogUnits"] = np.log(x["_Units"])
        day=(x["_Date"]-x["_Date"].min()).dt.days.astype(float)
        x["_Trend"] = day/365.25
        x["_SeasonSin"] = np.sin(2*np.pi*x["_Date"].dt.dayofyear/365.25)
        x["_SeasonCos"] = np.cos(2*np.pi*x["_Date"].dt.dayofyear/365.25)
        start=x.groupby("Store")["_Date"].transform("min")
        x["_Age"] = np.log1p((x["_Date"]-start).dt.days.clip(lower=0)/7.0)
        predictors=["_LogPrice", "_Promo", "_Trend", "_SeasonSin", "_SeasonCos", "_Age"]
        # De-mean within store = store fixed effects; do not treat chain-wide
        # store growth as a price response.
        xy=x[["_LogUnits"]+predictors] - x.groupby("Store")[["_LogUnits"]+predictors].transform("mean")
        xx=xy[predictors].to_numpy(dtype=float)
        yy=xy["_LogUnits"].to_numpy(dtype=float)
        price_sd=float(np.std(xx[:,0]))
        if price_sd < .012:
            r["Model Note"]="Not enough within-store price variation after controls"
            rows.append(r); continue
        # Promo effect separately identifiable only when enough observations
        # in both regimes, and promo/price not nearly perfectly collinear.
        promo_ok = promo>=6 and nonpromo>=12 and float(np.std(xx[:,1]))>.10
        if promo_ok:
            corr=float(np.corrcoef(xx[:,0],xx[:,1])[0,1])
            if not np.isfinite(corr) or abs(corr)>=.90:
                r["Model Note"]="Price/promotion too confounded to estimate separately; fallback"
                rows.append(r); continue
            promo_ok=bool(abs(corr)<.85)
        if not promo_ok: xx[:,1]=0.0
        penalty=np.diag([.04, 1.25, 1.0, 1.0, 1.0, 1.0])
        try:
            beta=np.linalg.solve(xx.T@xx+penalty, xx.T@yy)
        except np.linalg.LinAlgError:
            r["Model Note"]="Unstable regression matrix"; rows.append(r); continue
        elas=float(beta[0])
        # Positive or extreme elasticity is insufficient evidence, NOT a
        # license to overwrite with an invented learned coefficient.
        if not np.isfinite(elas) or not -4.0 <= elas <= -0.08:
            r["Model Note"]="Price association outside credible range; fallback"
            rows.append(r); continue
        # Hold out the most recent 4 distinct calendar weeks. Estimate the
        # response from earlier dates, compare on relative weekly prediction
        # error against the store-specific simple weekly run rate.
        unique_dates=sorted(x["_Date"].unique())
        if len(unique_dates)>=16:
            hold=set(unique_dates[-4:]); test=x["_Date"].isin(hold)
            train=x[~test]; val=x[test]
            if len(train)>=18 and len(val)>=4:
                pm=train.groupby("Store")[["_LogUnits"]+predictors].mean()
                tr=train.join(pm, on="Store",rsuffix="_mean")
                va=val.join(pm, on="Store",rsuffix="_mean")
                trX=np.column_stack([tr[c]-tr[f"{c}_mean"] for c in predictors])
                trY=(tr["_LogUnits"]-tr["_LogUnits_mean"]).to_numpy()
                if not promo_ok: trX[:,1]=0.0
                try:
                    btest=np.linalg.solve(trX.T@trX+penalty,trX.T@trY)
                    vaX=np.column_stack([va[c]-va[f"{c}_mean"] for c in predictors])
                    if not promo_ok: vaX[:,1]=0.0
                    valid=va["_LogUnits_mean"].notna().to_numpy()
                    if valid.any():
                        pred=np.exp(np.clip(va.loc[valid,"_LogUnits_mean"].to_numpy()+vaX[valid]@btest,-10,17))
                        actual=va.loc[valid,"_Units"].to_numpy()
                        simple=np.exp(va.loc[valid,"_LogUnits_mean"].to_numpy())
                        denom=max(float(actual.sum()),1.0)
                        r["Backtest Model WAPE %"]=float(100*np.abs(actual-pred).sum()/denom)
                        r["Backtest Reference WAPE %"]=float(100*np.abs(actual-simple).sum()/denom)
                        if r["Backtest Model WAPE %"] > r["Backtest Reference WAPE %"]*1.15+5:
                            r["Model Note"]="Held-out model worse than store run-rate; fallback"
                            rows.append(r); continue
                except (ValueError,np.linalg.LinAlgError,KeyError):
                    pass
        r["Demand Method"]="Historical fitted (observational)"
        r["Elasticity Learned"]=elas
        if promo_ok:
            # Promo-event uplift beyond the price term; observational only.
            r["Promo Event Uplift %"]=float(100*np.clip(np.exp(beta[1])-1,-.30,1.00))
            r["Model Note"]="Store-adjusted price and promo association; not causal"
        else:
            r["Model Note"]="Store-adjusted price association; promo not separable"
        rows.append(r)
    return pd.DataFrame(rows,columns=fields)


def promo_build_demand_hierarchy(fitted_models, active_skus, fallback_elasticity=-1.5,
                                 min_peer_skus=3, min_peer_rows=120):
    """SKU historical -> quality-gated CATEGORY historical pool -> assumption.

    Category estimate is an evidence-weighted pooling of independent fitted
    SKU price associations, NOT an estimate of a particular SKU's elasticity.
    Crucially, no assumption-fallback SKU enters the category evidence pool.
    Do not share SKU-specific promo-event uplift with other products.

    Returns (all-SKU model map, evidence overview for UI diagnostics).
    """
    active_skus = sorted({str(x) for x in active_skus})
    source = fitted_models if fitted_models is not None else pd.DataFrame()
    fitted = []
    original = {}
    if not source.empty:
        for row in source.to_dict("records"):
            sku = str(row.get("SKU", ""))
            if sku not in active_skus:
                continue
            original[sku] = row
            if not str(row.get("Demand Method", "")).startswith("Historical fitted"):
                continue
            e = pd.to_numeric(pd.Series([row.get("Elasticity Learned")]), errors="coerce").iloc[0]
            n = pd.to_numeric(pd.Series([row.get("History Rows")]), errors="coerce").iloc[0]
            if pd.notna(e) and np.isfinite(e) and -4.0 <= float(e) <= -.08 and pd.notna(n) and float(n)>0:
                fitted.append((sku, float(e), int(n)))

    pooled = None
    peer_total_rows = sum(k[2] for k in fitted)
    if len(fitted) >= int(min_peer_skus) and peer_total_rows >= int(min_peer_rows):
        elast = np.array([k[1] for k in fitted], dtype=float)
        # One dominant SKU cannot control the category borrowing coefficient.
        weights = np.sqrt(np.minimum(np.array([k[2] for k in fitted],dtype=float), 200.0))
        median = float(np.median(elast))
        robust_elast = np.clip(elast, median-.75, median+.75)
        pooled = float(np.clip(np.average(robust_elast, weights=weights),-4.0,-.08))

    models = {}
    for sku in active_skus:
        base = dict(original.get(sku, {}))
        if any(x[0] == sku for x in fitted):
            base["Demand Method"] = "Historical fitted (observational)"
            base["Demand Tier"] = "SKU historical"
            base["Elasticity Used"] = float(base["Elasticity Learned"])
            base["Model Note"] = str(base.get("Model Note", "")) or "SKU observed within-store price response"
        elif pooled is not None:
            base["Demand Method"] = "Category pooled (observational)"
            base["Demand Tier"] = "Category historical"
            base["Elasticity Used"] = pooled
            base["Elasticity Learned"] = pooled
            # No category-borrowed event uplift: these are specific to the SKU.
            base["Promo Event Uplift %"] = np.nan
            prior = str(base.get("Model Note", ""))
            base["Model Note"] = (
                f"Category proxy from {len(fitted)} reliable peer SKUs "
                f"({peer_total_rows} history rows); not SKU-calibrated."
                + (f" SKU: {prior}." if prior else "")
            )
        else:
            base["Demand Method"] = "Assumption fallback"
            base["Demand Tier"] = "Assumption"
            base["Elasticity Used"] = float(fallback_elasticity)
            base["Elasticity Learned"] = np.nan
            base["Promo Event Uplift %"] = np.nan
            base["Model Note"] = (str(base.get("Model Note", "")) or "No reliable historical price evidence") + "; insufficient category peers"
        base["Peer Fitted SKU Count"] = len(fitted)
        models[sku] = base
    overview = {"sku_count": len(fitted),
                "category_count": sum(x["Demand Tier"]=="Category historical" for x in models.values()),
                "assumption_count": sum(x["Demand Tier"]=="Assumption" for x in models.values()),
                "peer_history_rows": peer_total_rows,
                "category_elasticity": pooled,
                "min_peer_skus": min_peer_skus, "min_peer_rows": min_peer_rows}
    return models, overview


def promo_response_factor(price_ratio, sku, model_map=None, fallback_elasticity=-1.5,
                          add_promo_event=False):
    """Three-tier price response, with promo uplift only from this SKU's evidence."""
    model = (model_map or {}).get(str(sku), {})
    method = str(model.get("Demand Method", "Assumption fallback"))
    sku_fit = method.startswith("Historical fitted")
    category_fit = method.startswith("Category pooled")
    raw_e = model.get("Elasticity Learned", np.nan)
    try:
        e = float(raw_e)
        if not np.isfinite(e) or not -4.0 <= e <= -.08:
            raise ValueError("Unreliable coefficient")
        if not (sku_fit or category_fit):
            raise ValueError("Assumption mode")
    except (TypeError, ValueError):
        e = float(fallback_elasticity)
        sku_fit, category_fit = False, False
    ratio = float(np.clip(price_ratio, .05, 20.0))
    factor = float(np.clip(ratio**e, .10, 10.0))
    if sku_fit and add_promo_event and ratio < .98:
        uplift = model.get("Promo Event Uplift %", np.nan)
        if pd.notna(uplift) and np.isfinite(float(uplift)):
            factor *= float(1.0 + np.clip(float(uplift)/100.0,-.3,1.0))
    label = "SKU historical" if sku_fit else ("Category historical proxy" if category_fit else "Assumption fallback")
    return factor, label, e

# =========================================================
# V5.9.38 — PURE TESTABLE STORE GROWTH & MARGIN PILOT ENGINE
# =========================================================
def promo_store_first_sales(history_df):
    """First OBSERVED positive sale, NOT the official store opening date.

    A store present in the first available history week has an unknown
    opening date (left-censored). Missing weeks are not assumed closed.
    """
    result_cols = ["Store", "First Observed Sale", "Estimated Age Weeks", "Start Evidence"]
    if history_df is None or history_df.empty or not {"Store", "Week_Start"}.issubset(history_df.columns):
        return pd.DataFrame(columns=result_cols)
    h = history_df[[c for c in ["Store", "Week_Start", "Units_Sold", "Weekly_Units"] if c in history_df.columns]].copy()
    h["Week_Start"] = pd.to_datetime(h["Week_Start"], errors="coerce")
    h = h.dropna(subset=["Store", "Week_Start"])
    if h.empty:
        return pd.DataFrame(columns=result_cols)
    h["Store"] = h["Store"].astype(str)
    ucol = "Units_Sold" if "Units_Sold" in h else ("Weekly_Units" if "Weekly_Units" in h else None)
    if ucol is not None:
        h = h[pd.to_numeric(h[ucol], errors="coerce").fillna(0) > 0]
    if h.empty:
        return pd.DataFrame(columns=result_cols)
    earliest = pd.Timestamp(h["Week_Start"].min())
    latest = pd.Timestamp(h["Week_Start"].max())
    out = h.groupby("Store", as_index=False)["Week_Start"].min().rename(columns={"Week_Start": "First Observed Sale"})
    out["Estimated Age Weeks"] = (latest - out["First Observed Sale"]).dt.days // 7
    out["Start Evidence"] = np.where(
        out["First Observed Sale"] <= earliest + pd.Timedelta(weeks=4),
        "History boundary — opening unknown", "First recorded sale — estimated",
    )
    return out[result_cols].sort_values("First Observed Sale")


def promo_margin_optimization_pilot(sku_df, target_pct, elasticity=-1.0,
                                    max_change_pct=10.0, max_skus=6,
                                    min_sales_factor=0.90, min_gp_factor=1.0,
                                    future_store_factor=1.0, demand_params=None, add_promo_event=False):
    """Greedy, constrained illustrative SKU repricing, not demand calibration.

    sku_df needs SKU, Units, Sales, CostTotal. Store growth is a separately
    declared external factor, applied to baseline units/revenue/cost equally.
    No unnegotiated supplier funding is assumed.
    """
    x = sku_df[["SKU", "Units", "Sales", "CostTotal"]].copy()
    x[["Units", "Sales", "CostTotal"]] = x[["Units", "Sales", "CostTotal"]].apply(pd.to_numeric, errors="coerce").fillna(0)
    x = x.groupby("SKU", as_index=False)[["Units", "Sales", "CostTotal"]].sum()
    x = x[(x["Units"] > 0) & (x["Sales"] > 0)].copy()
    if x.empty:
        return [], (0., 0., float("nan")), (0., 0., float("nan"))
    scale = float(max(future_store_factor, 0.0))
    x[["Units", "Sales", "CostTotal"]] *= scale
    b_sales = float(x["Sales"].sum())
    b_cost = float(x["CostTotal"].sum())
    b_gp = b_sales - b_cost
    if b_sales <= 0:
        return [], (b_sales, b_gp, float("nan")), (b_sales, b_gp, float("nan"))
    # Include near-continuous 0.25 pp steps so reachable targets do not
    # trigger the same coarse 2.5/5/10% price recommendation.
    cap = float(max_change_pct)
    choices = sorted(set([cap, -cap] + [k * 0.25 for k in range(-int(cap/0.25), int(cap/0.25)+1) if k]))
    chosen = {}
    demand_params = demand_params or {}
    cur_sales, cur_gp = b_sales, b_gp
    target = float(target_pct) / 100.0
    for _ in range(int(max_skus)):
        if cur_sales > 0 and (cur_gp / cur_sales) >= target - 1e-10:
            break
        best = None
        for row in x.itertuples(index=False):
            if row.SKU in chosen:
                continue
            old_sale = float(row.Sales)
            old_cost = float(row.CostTotal)
            old_gp = old_sale - old_cost
            for chg in choices:
                ratio = 1.0 + chg / 100.0
                if ratio <= 0:
                    continue
                response, demand_method, used_elasticity = promo_response_factor(
                    ratio, row.SKU, demand_params, elasticity, add_promo_event
                )
                new_units = float(row.Units) * response
                new_sales = old_sale * ratio * response
                new_cost = old_cost * response
                new_gp = new_sales - new_cost
                trial_sales = cur_sales - old_sale + new_sales
                trial_gp = cur_gp - old_gp + new_gp
                if trial_sales <= 0 or trial_sales < b_sales * float(min_sales_factor) - 1e-7:
                    continue
                if trial_gp < b_gp * float(min_gp_factor) - 1e-7:
                    continue
                gain = trial_gp / trial_sales - cur_gp / cur_sales
                if gain <= 1e-9:
                    continue
                # If a single action can reach the requested target, prefer
                # the SMALLER price move; otherwise maximize achievable gain.
                # This makes feasible changes in target yield distinct SKU prices.
                reached = trial_gp / trial_sales >= target - 1e-10
                key = (2, -abs(chg), gain) if reached else (1, gain, -abs(chg))
                if best is None or key > best[0]:
                    best = (key, row.SKU, chg, new_units, new_sales, new_gp, trial_sales, trial_gp, float(row.Units), old_sale, old_gp, demand_method, used_elasticity)
        if best is None:
            break
        _, sku, chg, new_units, new_sales, new_gp, cur_sales, cur_gp, bu, bs, bg, demand_method, used_elasticity = best
        chosen[sku] = {
            "SKU": sku, "Price Change %": chg, "Baseline Units": bu,
            "Forecast Units": new_units,
            "Demand Method": demand_method, "Elasticity Used": used_elasticity,
            "Baseline Sales €": bs, "Forecast Sales €": new_sales,
            "Baseline GP €": bg, "Forecast GP €": new_gp,
            "SKU Margin %": new_gp / new_sales * 100 if new_sales > 0 else np.nan,
            "Category Margin After Step %": cur_gp / cur_sales * 100,
        }
    return list(chosen.values()), (b_sales, b_gp, 100.0*b_gp/b_sales), (cur_sales, cur_gp, 100.0*cur_gp/cur_sales)



def promo_build_actionable_plan(sku_df, price_recommendations, target_pct,
                                future_store_factor=1.0, max_skus=5,
                                funding_cap_per_unit=0.75):
    """Build CONDITIONAL supplier funding asks, never booked funding.

    First respects the optimizer's price-only recommendations and their
    existing sales/GP floors. A second, transparent negotiation stage can
    ask suppliers for additional EUR per unit, up to the user-approved cap.
    Funding is not assumed agreed and is shown only in conditional metrics.
    This is a planning heuristic, not a supplier-acceptance forecast.
    """
    base = sku_df[["SKU", "Units", "Sales", "CostTotal"]].copy()
    base["SKU"] = base["SKU"].astype(str)
    for c in ("Units", "Sales", "CostTotal"):
        base[c] = pd.to_numeric(base[c], errors="coerce").fillna(0).clip(lower=0)
    base = base.groupby("SKU", as_index=False)[["Units", "Sales", "CostTotal"]].sum()
    base = base[(base["Units"] > 0) & (base["Sales"] > 0)].copy()
    if base.empty:
        return pd.DataFrame(), {"price_sales":0.,"price_gp":0.,"funding_total":0.,
                                "conditional_gp":0.,"conditional_margin":float("nan"),
                                "required_funding":0.,"unfunded_gap":0.,
                                "eligible_funding_units":0.,"funding_cap_per_unit":float(funding_cap_per_unit),
                                "funding_cap_total":0.,"uncapped_needed_per_unit":float("nan"),
                                "funding_cap_binding":False}
    sf = max(0.0, float(future_store_factor))
    base[["Units", "Sales", "CostTotal"]] *= sf
    suggested = {str(r["SKU"]):r for r in price_recommendations}
    lines = []
    for r in base.itertuples(index=False):
        sku = str(r.SKU)
        old_units, old_sales, old_cost = float(r.Units), float(r.Sales), float(r.CostTotal)
        old_price = old_sales / old_units if old_units else 0.
        rec = suggested.get(sku)
        change_pct = float(rec.get("Price Change %", 0.)) if rec else 0.
        new_units = float(rec["Forecast Units"]) if rec else old_units
        new_sales = float(rec["Forecast Sales €"]) if rec else old_sales
        new_gp = float(rec["Forecast GP €"]) if rec else old_sales-old_cost
        new_price = new_sales/new_units if new_units > 0 else old_price * (1+change_pct/100)
        lines.append({
            "SKU":sku, "Action":("Price increase" if change_pct > 1e-8 else
                                    "Promotion discount" if change_pct < -1e-8 else "Funding review"),
            "Current Price €":old_price, "Recommended Price €":new_price,
            "Price Change %":change_pct,
            "Discount %":max(0.,-change_pct),
            "Baseline Units":old_units, "Forecast Units":new_units,
            "Forecast Sales €":new_sales, "Forecast GP € (Price Only)":new_gp,
            "SKU Margin % (Price Only)":new_gp/new_sales*100 if new_sales>0 else 0.,
            "Demand Method":str(rec.get("Demand Method", "Baseline (no price change)")) if rec else "Baseline (no price change)",
            "Funding Ask €/Unit":0., "Total Funding Ask €":0.,
        })
    price_sales = sum(d["Forecast Sales €"] for d in lines)
    price_gp = sum(d["Forecast GP € (Price Only)"] for d in lines)
    required = max(0., price_sales*float(target_pct)/100.-price_gp)
    slots = max(0, min(int(max_skus), len(lines)))
    cap = max(0., float(funding_cap_per_unit))
    selected = [d for d in lines if d["SKU"] in suggested]
    selected.sort(key=lambda d: -d["Forecast Units"])
    extras = [d for d in lines if d["SKU"] not in suggested]
    extras.sort(key=lambda d: -d["Forecast Units"])
    selected = (selected+extras)[:slots] if required > 1e-9 else selected[:slots]
    eligible_units = sum(max(0.,d["Forecast Units"]) for d in selected)
    ask_rate = min(cap, required/eligible_units) if eligible_units>0 and required>0 else 0.
    for d in selected:
        d["Funding Ask €/Unit"] = ask_rate
        d["Total Funding Ask €"] = ask_rate*max(0.,d["Forecast Units"])
        if d["SKU"] not in suggested and ask_rate>0:
            d["Action"]="Negotiate supplier funding"
        elif ask_rate>0:
            d["Action"] += " + funding ask"
    funding_total = sum(d["Total Funding Ask €"] for d in selected)
    for d in selected:
        d["Uncapped Funding Needed €/Unit (illustrative)"] = (
            required / eligible_units if eligible_units > 0 else float("nan")
        )
        d["Forecast GP € (If Funded)"] = d["Forecast GP € (Price Only)"]+d["Total Funding Ask €"]
        d["SKU Margin % (If Funded)"] = (
            d["Forecast GP € (If Funded)"]/d["Forecast Sales €"]*100
            if d["Forecast Sales €"]>0 else 0.
        )
    conditional_gp=price_gp+funding_total
    # V5.9.42: the capped funding request can remain IDENTICAL when the target
    # rises above what the allowed supplier support can deliver. Expose the
    # uncapped mathematical need separately so the target change is visible.
    theoretical_per_unit = required / eligible_units if eligible_units > 0 else float("nan")
    funding_max_under_cap = cap * eligible_units
    summary={
        "price_sales":price_sales, "price_gp":price_gp,
        "funding_total":funding_total, "conditional_gp":conditional_gp,
        "conditional_margin":conditional_gp/price_sales*100 if price_sales>0 else float("nan"),
        "required_funding":required, "unfunded_gap":max(0.,required-funding_total),
        "eligible_funding_units":eligible_units,
        "funding_cap_per_unit":cap,
        "funding_cap_total":funding_max_under_cap,
        "uncapped_needed_per_unit":theoretical_per_unit,
        "funding_cap_binding":bool(required > funding_max_under_cap + .01),
    }
    return pd.DataFrame(selected), summary

# =========================================================
# PROMO INTELLIGENCE WORKSPACE — V5.9.29
# Category Margin Scenario is now network-first:
# SKU change -> selected category impact -> all-category network summary -> store detail.
# Scenario assumptions remain sandboxed and do not write back to Forecast / Inventory / Planogram.
# =========================================================
if workspace == "Promo Intelligence":
    st.markdown("# Promo Intelligence")
    st.caption(
        "SKU-level commercial scenarios with direct category-margin impact. "
        "Use All Stores for a network scenario or choose one branch to see how a local change flows into the network result."
    )

    _promo_tab1, _promo_tab2, _promo_tab3 = st.tabs(
        ["Manual Promotion", "Historical Performance", "Smart Margin Optimizer"]
    )

    # =========================================================
    # CATEGORY MARGIN SCENARIO — SIMPLE NETWORK-FIRST VERSION
    # =========================================================
    with _promo_tab1:
        st.markdown("### Commercial Scenario Simulator")
        st.caption(
            "Run price increase, price decrease / promotion, volume, supplier cost support and funding scenarios "
            "in one place. The first result is the TOTAL category impact; the second result is the changed SKU's own economics."
        )

        # =========================================================
        # 1) SCENARIO SCOPE
        # =========================================================
        _cms_store_options = ["All Stores"] + sorted(
            raw["Store"].dropna().astype(str).unique().tolist()
        )
        _cms_category_options = ["All Categories"] + sorted(
            raw["Category"].dropna().astype(str).unique().tolist()
        )

        _cms_s1, _cms_s2, _cms_s3 = st.columns([1.15, 1.35, 0.9])
        with _cms_s1:
            _cms_store_scope = st.selectbox(
                "Scenario Store Scope",
                _cms_store_options,
                index=0,
                key="cms_v5927_store_scope",
                help="All Stores applies the scenario across the network. A single store changes only that branch."
            )
        with _cms_s2:
            _cms_category_scope = st.selectbox(
                "Scenario Category",
                _cms_category_options,
                index=(
                    _cms_category_options.index(str(category))
                    if str(category) in _cms_category_options else 0
                ),
                key="cms_v5927_category_scope",
            )
        with _cms_s3:
            _cms_horizon = st.selectbox(
                "Scenario Horizon",
                [1, 2, 4, 8, 13],
                index=1,
                format_func=lambda x: f"{x} week" if x == 1 else f"{x} weeks",
                key="cms_v5927_horizon",
            )

        with st.expander("Advanced demand assumptions / forecast quality", expanded=False):
            st.caption("Manual Units always overrides Auto Forecast. A historical model is used only when the uploaded history contains enough valid within-store price changes.")
            # Shared demand assumptions, also used by Smart Margin Optimizer.
            st.markdown("##### Promotion Demand Assumption")
            _cms_elasticity = st.number_input(
                "Fallback assumed elasticity (only for SKUs without reliable history)",
                min_value=-10.0, max_value=0.0, value=-1.5, step=0.1,
                key="cms_v5933_elasticity",
                help="Used ONLY if SKU-level learned price response is unavailable. This is an assumption.",
            )
            _cms_promo_event = st.checkbox(
                "Experiment: include separately estimated promotional-event uplift",
                value=False, key="cms_v5939_event_uplift",
                help="Off by default to avoid double-counting uplift already present in the baseline forecast. Only available when promo flags can be separately estimated."
            )
            st.caption("Historical price response is observational, not causal. Historical promo effect is disabled by default to avoid double-counting in a baseline already containing promos.")

        # =========================================================
        # 2) BUILD ALL-STORE / ALL-CATEGORY P50 BASELINE
        # =========================================================
        def _cms_build_allstore_baseline(_raw_df, _history_df, _horizon_weeks):
            _src = _raw_df.copy()
            _src["Store"] = _src["Store"].astype(str)
            _src["Category"] = _src["Category"].astype(str)
            _src["SKU"] = _src["SKU"].astype(str)
            _src["Product"] = _src.get("Product", _src["SKU"]).fillna("").astype(str)
            _src["Brand"] = _src.get("Brand", "").fillna("").astype(str)

            if "Supplier" not in _src.columns:
                _src["Supplier"] = ""
            _src["Supplier"] = _src["Supplier"].fillna("").astype(str)

            for _c in [
                "Weekly_Units", "Unit_Price", "Unit_Cost",
                "Current_Stock_Units", "On_Order_Qty", "Safety_Stock_Units"
            ]:
                if _c not in _src.columns:
                    _src[_c] = 0.0
                _src[_c] = pd.to_numeric(_src[_c], errors="coerce").fillna(0.0)

            _parts = []
            for (_st, _cat), _g in _src.groupby(["Store", "Category"], sort=False):
                _g = _g.copy()
                _skus = tuple(_g["SKU"].astype(str).tolist())

                try:
                    _sm, _mm, _fu, _hi = _cached_forecast_foundation(
                        _history_df,
                        str(_st),
                        str(_cat),
                        _skus,
                        horizon_weeks=max(13, int(_horizon_weeks)),
                        backtest_weeks=8,
                    )
                except Exception:
                    _sm, _fu = pd.DataFrame(), pd.DataFrame()

                _p50_map = {}
                if _sm is not None and not _sm.empty and {"SKU", "Forecast_P50"}.issubset(_sm.columns):
                    _p50_map = dict(
                        zip(
                            _sm["SKU"].astype(str),
                            pd.to_numeric(_sm["Forecast_P50"], errors="coerce")
                        )
                    )

                _future_map = {}
                if _fu is not None and not _fu.empty and {"SKU", "Forecast_P50"}.issubset(_fu.columns):
                    _ff = _fu.copy()
                    _ff["SKU"] = _ff["SKU"].astype(str)
                    if "Week_Start" in _ff.columns:
                        _ff["Week_Start"] = pd.to_datetime(_ff["Week_Start"], errors="coerce")
                        _ff = _ff.sort_values("Week_Start")
                    for _sku, _sg in _ff.groupby("SKU", sort=False):
                        _future_map[str(_sku)] = (
                            pd.to_numeric(_sg["Forecast_P50"], errors="coerce")
                            .dropna()
                            .to_numpy(dtype=float)
                        )

                _baseline_units = []
                for _, _r in _g.iterrows():
                    _sku = str(_r["SKU"])
                    _fallback = _p50_map.get(_sku, np.nan)
                    if pd.isna(_fallback):
                        _fallback = float(_r.get("Weekly_Units", 0) or 0)
                    _vals = _future_map.get(_sku, np.asarray([], dtype=float))
                    _baseline_units.append(
                        _forecast_sum_for_weeks(
                            _vals,
                            float(_horizon_weeks),
                            fallback_weekly=float(_fallback or 0.0),
                        )
                    )

                _g["Baseline Units"] = pd.to_numeric(
                    pd.Series(_baseline_units, index=_g.index), errors="coerce"
                ).fillna(0.0)
                _g["Baseline Sales €"] = _g["Baseline Units"] * _g["Unit_Price"]
                _g["Baseline Cost €"] = _g["Baseline Units"] * _g["Unit_Cost"]
                _g["Baseline Gross Margin €"] = (
                    _g["Baseline Units"] * (_g["Unit_Price"] - _g["Unit_Cost"])
                )
                _parts.append(_g)

            if not _parts:
                return pd.DataFrame()
            return pd.concat(_parts, ignore_index=True, sort=False)

        with st.spinner("Building category commercial baseline..."):
            _cms_all = _cms_build_allstore_baseline(raw, history_raw, int(_cms_horizon))

        if _cms_all.empty:
            st.warning("No current data is available for the Commercial Scenario Simulator.")
        else:
            _cms_learned = promo_learn_demand_from_history(history_raw, _cms_category_scope) if _cms_category_scope != "All Categories" else pd.DataFrame()
            _cms_skus_active = _cms_all.loc[
                _cms_all["Category"].astype(str).eq(str(_cms_category_scope)), "SKU"
            ].astype(str).unique().tolist() if _cms_category_scope != "All Categories" else []
            _cms_demand_map, _cms_evidence = promo_build_demand_hierarchy(
                _cms_learned, _cms_skus_active, _cms_elasticity
            )
            if _cms_category_scope != "All Categories":
                st.caption(
                    f"Auto demand method: {_cms_evidence['sku_count']} SKU historical · "
                    f"{_cms_evidence['category_count']} category historical proxy · "
                    f"{_cms_evidence['assumption_count']} assumption fallback. "
                    "Manual Units always overrides Auto Forecast."
                )
            else:
                st.caption("All Categories: each applied Auto Forecast SKU is evaluated against its own category history; insufficient data uses explicitly labelled assumptions.")
            # Products available for editing inside the selected scenario scope.
            _scope_mask = pd.Series(True, index=_cms_all.index)
            if _cms_store_scope != "All Stores":
                _scope_mask &= _cms_all["Store"].astype(str).eq(str(_cms_store_scope))
            if _cms_category_scope != "All Categories":
                _scope_mask &= _cms_all["Category"].astype(str).eq(str(_cms_category_scope))

            _cms_scope_rows = _cms_all[_scope_mask].copy()

            def _cms_weighted_avg(_g, _value_col, _weight_col="Baseline Units"):
                _weights = pd.to_numeric(_g[_weight_col], errors="coerce").fillna(0.0)
                _vals = pd.to_numeric(_g[_value_col], errors="coerce").fillna(0.0)
                _w = float(_weights.sum())
                if _w > 0:
                    return float((_vals * _weights).sum() / _w)
                return float(_vals.mean()) if len(_vals) else 0.0

            # =====================================================
            # 3) PRODUCT SCENARIO INPUT
            # =====================================================
            _cms_product_rows = []
            for (_cat, _sku), _g in _cms_scope_rows.groupby(["Category", "SKU"], sort=True):
                _bs = float(_g["Baseline Sales €"].sum())
                _bg = float(_g["Baseline Gross Margin €"].sum())
                _bu = float(_g["Baseline Units"].sum())

                _cms_product_rows.append({
                    "Apply": False,
                    "Scenario Type": "Manual / Combined",
                    "Category": str(_cat),
                    "SKU": str(_sku),
                    "Product": str(_g["Product"].iloc[0]) if len(_g) else "",
                    "Supplier": str(_g["Supplier"].iloc[0]) if len(_g) else "",
                    "Stores": int(_g["Store"].nunique()),
                    "Baseline Units": _bu,
                    "Regular Selling Price €": _cms_weighted_avg(_g, "Unit_Price"),
                    "Current Unit Cost €": _cms_weighted_avg(_g, "Unit_Cost"),
                    "Baseline Sales €": _bs,
                    "Baseline GM €": _bg,
                    "SKU Baseline Margin %": (_bg / _bs * 100.0) if _bs > 0 else np.nan,

                    # Flexible manual scenario inputs:
                    # Scenario Selling Price > 0 overrides Price Change %.
                    # Entered Scenario Units (including 0) takes demand priority; leave blank for automatic selection.
                    "Scenario Selling Price €": 0.0,
                    "Price Change %": 0.0,
                    "Scenario Units": np.nan,
                    "Units Input Mode": "Manual Units",
                    "Target Net Sales €": 0.0,
                    "Unit Change %": 0.0,
                    "Supplier Cost Discount %": 0.0,
                    "Funding Type": "None",
                    "Funding Value": 0.0,
                })

            _cms_products = pd.DataFrame(_cms_product_rows)

            _cms_k1, _cms_k2, _cms_k3, _cms_k4 = st.columns(4)
            _cms_k1.metric("Products in Scope", f"{len(_cms_products):,}")
            _cms_k2.metric(
                "Stores in Scope",
                f"{_cms_scope_rows['Store'].nunique():,}" if not _cms_scope_rows.empty else "0"
            )
            _cms_k3.metric("Scenario Horizon", f"{_cms_horizon}W")
            _cms_k4.metric(
                "Scope Baseline GM €",
                f"€{_cms_scope_rows['Baseline Gross Margin €'].sum():,.0f}"
                if not _cms_scope_rows.empty else "€0"
            )

            st.markdown("#### 1. Product Scenario Inputs")
            st.caption(
                "**Automatic SKU calculation:** Enter any ex-VAT price, Price Change %, Scenario Units, "
                "Target Net Sales, Unit Change %, Supplier Cost Discount or Funding. The SKU activates automatically "
                "without ticking Apply, and ALL entered financial inputs work together. "
                "For demand: entered Scenario Units (including zero) > Target Net Sales > Unit Change % > "
                "Auto Forecast if price changed > unchanged baseline units for funding-only changes. "
                "For price: direct Scenario Selling Price overrides Price Change %, never both discounts at once. "
                "Funding Value > 0 with Type None means fixed TOTAL campaign € (not €/unit); "
                "other funding types remain selectable. All funding is proposed, not confirmed."
            )

            # V5.9.37 — reliable, explicit manual entry independent of data_editor
            # cell-commit behaviour. Saved overrides persist in the current session
            # across reruns and apply to exactly the selected store/category/horizon.
            _manual_scope_key = f"{_cms_store_scope}|{_cms_category_scope}|{_cms_horizon}"
            _manual_scenarios = st.session_state.setdefault("cms_v5936_manual_scenarios", {})
            _bulk_scenarios = st.session_state.setdefault("cms_v5936_bulk_scenarios", {})
            _scope_bulk = _bulk_scenarios.setdefault(_manual_scope_key, {})
            _editable_fields = [
                "Scenario Type", "Scenario Selling Price €", "Price Change %",
                "Scenario Units", "Target Net Sales €", "Unit Change %",
                "Supplier Cost Discount %", "Funding Type", "Funding Value",
            ]
            # Restore stored user inputs. Later, grid edits replace older Quick records only for edited SKUs.
            for _j, _rr in _cms_products.iterrows():
                _rid = f"{_rr['Category']}|{_rr['SKU']}"
                for _field, _val in _scope_bulk.get(_rid, {}).items():
                    if _field in _cms_products.columns:
                        _cms_products.at[_j, _field] = _val
                _manual_key = f"{_manual_scope_key}|{_rid}"
                if _manual_key in _manual_scenarios:
                    _record = _manual_scenarios[_manual_key]
                    for _field, _val in _record.items():
                        if _field in _cms_products.columns:
                            _cms_products.at[_j, _field] = _val
                if str(_cms_products.at[_j, "Units Input Mode"]) == "Auto Forecast (Assumption)":
                    _cms_products.at[_j, "Units Input Mode"] = "Auto Forecast (Historical / Fallback)"

            with st.expander("Quick Manual Promotion — exact units + price (recommended)", expanded=True):
                st.caption(
                    "Choose an SKU, enter the promotional price and expected TOTAL units for the selected stores. "
                    "Click Apply manual scenario. This saves the SKU scenario and updates BOTH SKU economics "
                    "and the full category margin; no additional checkbox or Units Input Mode is required. "
                    "You can repeat this for multiple products."
                )
                _quick_choices = _cms_products[["Category", "SKU", "Product"]].to_dict("records")
                _quick_labels = [f"{r['Category']} · {r['SKU']} · {r['Product']}" for r in _quick_choices]
                _quick_choice = st.selectbox(
                    "Product to edit", range(len(_quick_labels)),
                    format_func=lambda _i: _quick_labels[_i],
                    key=f"cms_v5936_quick_choice_{_manual_scope_key}",
                )
                _quick_row = _cms_products.iloc[int(_quick_choice)]
                _quick_rid = f"{_quick_row['Category']}|{_quick_row['SKU']}"
                _quick_saved_key = f"{_manual_scope_key}|{_quick_rid}"
                _saved_quick = _manual_scenarios.get(_quick_saved_key, {})
                with st.form(key=f"cms_v5936_quick_form_{_manual_scope_key}_{_quick_rid}"):
                    _quick_col1, _quick_col2, _quick_col3, _quick_col4 = st.columns(4)
                    with _quick_col1:
                        _quick_price = st.number_input(
                            "Scenario Price € ex VAT", min_value=0.01,
                            value=float(_saved_quick.get("Scenario Selling Price €") or _quick_row["Regular Selling Price €"]),
                            step=0.01, format="%.2f",
                        )
                    with _quick_col2:
                        _quick_units = st.number_input(
                            "Expected Scenario Units (exact)", min_value=0.0,
                            value=float(_saved_quick.get("Scenario Units", _quick_row["Baseline Units"])) if pd.notna(_saved_quick.get("Scenario Units", _quick_row["Baseline Units"])) else float(_quick_row["Baseline Units"]),
                            step=1.0, format="%.0f",
                        )
                    with _quick_col3:
                        _quick_funding = st.number_input(
                            "Supplier Funding €/Unit", min_value=0.0,
                            value=(float(_quick_row.get("Funding Value", 0.0))
                                   if str(_quick_row.get("Funding Type", "None")) == "Fixed €/Unit" else 0.0),
                            step=0.05, format="%.2f",
                        )
                    with _quick_col4:
                        _quick_cost_discount = st.number_input(
                            "Supplier Cost Discount %", min_value=0.0, max_value=100.0,
                            value=float(_quick_row.get("Supplier Cost Discount %", 0.0)),
                            step=0.5, format="%.1f",
                        )
                    _quick_submit = st.form_submit_button("Apply manual promotion to category", type="primary")
                if _quick_submit:
                    _manual_scenarios[_quick_saved_key] = {
                        "Apply": True,
                        "Scenario Type": "Promotion",
                        "Scenario Selling Price €": float(_quick_price),
                        "Price Change %": 0.0,
                        "Units Input Mode": "Manual Units",
                        "Scenario Units": float(_quick_units),
                        "Target Net Sales €": 0.0,
                        "Unit Change %": 0.0,
                        "Supplier Cost Discount %": float(_quick_cost_discount),
                        # Quick form edits €/unit support. Any previously entered
                        # advanced-grid campaign/percent support survives a
                        # price or units update unless explicitly replaced.
                        "Funding Type": (
                            "Fixed €/Unit" if _quick_funding > 0 else
                            (str(_quick_row.get("Funding Type", "None"))
                             if float(_quick_row.get("Funding Value", 0.0)) > 0
                             and str(_quick_row.get("Funding Type", "None")) != "Fixed €/Unit"
                             else "None")
                        ),
                        "Funding Value": (
                            float(_quick_funding) if _quick_funding > 0 else
                            (float(_quick_row.get("Funding Value", 0.0))
                             if float(_quick_row.get("Funding Value", 0.0)) > 0
                             and str(_quick_row.get("Funding Type", "None")) != "Fixed €/Unit"
                             else 0.0)
                        ),
                    }
                    st.session_state["cms_v5936_manual_editor_revision"] = (
                        st.session_state.get("cms_v5936_manual_editor_revision", 0) + 1
                    )
                    st.rerun()
                if _quick_saved_key in _manual_scenarios:
                    st.success(
                        f"Active: {_quick_row['SKU']} — "
                        f"{_saved_quick.get('Scenario Units', 0):,.0f} units at "
                        f"€{_saved_quick.get('Scenario Selling Price €', 0):.2f}. "
                        "This scenario is used in SKU, category, store and business calculations."
                    )
                    if st.button("Remove this SKU manual promotion", key=f"cms_v5936_remove_{_quick_saved_key}"):
                        _manual_scenarios.pop(_quick_saved_key, None)
                        _scope_bulk.pop(_quick_rid, None)
                        st.session_state["cms_v5936_manual_editor_revision"] = (
                            st.session_state.get("cms_v5936_manual_editor_revision", 0) + 1
                        )
                        st.rerun()
                _active_manual = [
                    (k.rsplit("|", 1)[-1], v["Scenario Units"], v["Scenario Selling Price €"])
                    for k, v in _manual_scenarios.items() if k.startswith(_manual_scope_key + "|")
                ]
                if _active_manual:
                    st.caption(
                        "Saved manual SKU scenarios: " + ", ".join(
                            f"{sku}: {units:,.0f} @ €{price:.2f}"
                            for sku, units, price in _active_manual
                        )
                    )
            st.caption("Advanced multi-SKU grid: edits replace older Quick Manual entries for that SKU. "
                       "Each edited SKU activates automatically. Funding, price, units and cost discount combine and update every summary.")
            # V5.9.37: Reserve the result immediately below Quick Manual Promotion.
            # It is populated below, only after the exact store/SKU/category
            # calculation is complete, to avoid an inconsistent preview formula.
            _quick_manual_result_here = st.empty()

            _cms_editor_cols = [
                "Scenario Type", "Category", "SKU", "Product", "Stores",
                "Baseline Units", "Regular Selling Price €", "Current Unit Cost €",
                "Baseline Sales €", "Baseline GM €", "SKU Baseline Margin %",
                "Scenario Selling Price €", "Price Change %",
                "Scenario Units", "Target Net Sales €", "Unit Change %",
                "Supplier Cost Discount %", "Funding Type", "Funding Value",
            ]

            _cms_edited = st.data_editor(
                _cms_products[_cms_editor_cols],
                width="stretch",
                hide_index=True,
                num_rows="fixed",
                disabled=[
                    "Category", "SKU", "Product", "Stores",
                    "Baseline Units", "Regular Selling Price €", "Current Unit Cost €",
                    "Baseline Sales €", "Baseline GM €", "SKU Baseline Margin %",
                ],
                column_config={
                    "Scenario Type": st.column_config.SelectboxColumn(
                        options=[
                            "Manual / Combined",
                            "Price Increase",
                            "Price Decrease",
                            "Promotion",
                            "Volume Only",
                            "Supplier Support",
                        ],
                        help="Scenario Type is a label for the commercial case. Calculations use the price, units, cost and funding inputs."
                    ),
                    "Baseline Units": st.column_config.NumberColumn(format="%.0f"),
                    "Regular Selling Price €": st.column_config.NumberColumn(format="€%.2f"),
                    "Current Unit Cost €": st.column_config.NumberColumn(format="€%.2f"),
                    "Baseline Sales €": st.column_config.NumberColumn(format="€%.0f"),
                    "Baseline GM €": st.column_config.NumberColumn(format="€%.0f"),
                    "SKU Baseline Margin %": st.column_config.NumberColumn(format="%.2f%%"),
                    "Scenario Selling Price €": st.column_config.NumberColumn(
                        min_value=0.0,
                        step=0.01,
                        format="€%.2f",
                        help="0 = derive from Price Change %. Enter the actual promo / new selling price here when known."
                    ),
                    "Price Change %": st.column_config.NumberColumn(
                        min_value=-95.0,
                        max_value=500.0,
                        step=0.5,
                        format="%.1f",
                        help="Positive = price increase. Negative = price decrease / promo."
                    ),
                    "Target Net Sales €": st.column_config.NumberColumn(
                        min_value=0.0, step=100.0, format="€%.2f",
                        help="If Scenario Units is blank, a positive target computes units as Net Sales target / ex-VAT scenario price."
                    ),
                    "Scenario Units": st.column_config.NumberColumn(
                        min_value=0.0,
                        step=1.0,
                        format="%.0f",
                        help="Leave BLANK for demand forecast/baseline. Enter a number (including zero) to use exactly that TOTAL quantity across selected stores. Overrides other unit inputs."
                    ),
                    "Unit Change %": st.column_config.NumberColumn(
                        min_value=-100.0,
                        max_value=5000.0,
                        step=1.0,
                        format="%.1f",
                        help="If Scenario Units is blank and Target Net Sales is zero, nonzero % changes baseline units."
                    ),
                    "Supplier Cost Discount %": st.column_config.NumberColumn(
                        min_value=0.0,
                        max_value=100.0,
                        step=0.5,
                        format="%.1f"
                    ),
                    "Funding Type": st.column_config.SelectboxColumn(
                        options=[
                            "None",
                            "% of Sales",
                            "% of Price Reduction",
                            "Fixed €/Unit",
                            "Fixed Campaign Amount",
                        ]
                    ),
                    "Funding Value": st.column_config.NumberColumn(
                        min_value=0.0,
                        step=0.1,
                        format="%.2f",
                        help="Enter support in units defined by Funding Type. With None and a positive value, the amount is interpreted as one fixed campaign TOTAL (€) and flagged below."
                    ),
                },
                key=f"cms_v5936_editor_{_cms_store_scope}_{_cms_category_scope}_{_cms_horizon}_{st.session_state.get('cms_v5936_manual_editor_revision', 0)}",
            )

            # V5.9.44: The latest *grid edit* wins over an older Quick Manual
            # record. Previously the old Quick record silently restored price,
            # funding and discounts on the next widget rerun. An unchanged grid
            # row, however, must not erase a saved Quick Manual scenario.
            _grid_override_skus = []
            for _i_ed, _edited_record in _cms_edited.iterrows():
                _rid = f"{_edited_record['Category']}|{_edited_record['SKU']}"
                _manual_key = f"{_manual_scope_key}|{_rid}"
                _has_manual = _manual_key in _manual_scenarios
                _changed_in_grid = any(
                    not promo_editor_values_equal(
                        _edited_record[_f], _cms_products.iloc[_i_ed][_f]
                    ) for _f in _editable_fields
                )
                if _has_manual and _changed_in_grid:
                    _manual_scenarios.pop(_manual_key, None)
                    _grid_override_skus.append(str(_edited_record['SKU']))
                if (not _has_manual) or _changed_in_grid:
                    _scope_bulk[_rid] = {
                        _f: _edited_record[_f] for _f in _editable_fields
                    }
            if _grid_override_skus:
                st.info(
                    "Advanced grid changes replaced older Quick Manual entries for: "
                    + ", ".join(_grid_override_skus)
                    + ". The edited prices, units, cost discounts and funding now feed ALL tables."
                )

            # All scenario fields are additive in the financial model. A unit-input
            # precedence rule affects ONLY demand, never cost discount or funding.
            _cms_edited = _cms_edited.copy()
            _resolved = [promo_detect_scenario_inputs(r) for _, r in _cms_edited.iterrows()]
            _cms_edited["Apply"] = [r["apply"] for r in _resolved]
            _cms_edited["Units Input Mode"] = [r["mode"] for r in _resolved]
            _cms_edited["Auto Input Trigger"] = [r["trigger"] for r in _resolved]
            _active_skus = _cms_edited.loc[_cms_edited["Apply"], "SKU"].astype(str).tolist()
            if _active_skus:
                st.success(f"Auto-calculated {len(_active_skus)} SKU(s): " + ", ".join(_active_skus[:12])
                           + (" …" if len(_active_skus)>12 else "")
                           + ". All price, unit, cost discount and funding inputs feed SKU → category → store → total.")
            _funding_inferred = _cms_edited.loc[
                _cms_edited["Apply"]
                & _cms_edited["Funding Type"].astype(str).eq("None")
                & pd.to_numeric(_cms_edited["Funding Value"],errors="coerce").fillna(0).gt(0)
            ]
            if not _funding_inferred.empty:
                st.warning("Funding Value without Funding Type is automatically a FIXED TOTAL (€) per SKU, "
                           "not €/unit: " + ", ".join(_funding_inferred["SKU"].astype(str)))
            _price_conflicts = _cms_edited.loc[[r["price_conflict"] for r in _resolved]]
            if not _price_conflicts.empty:
                st.info("Both new price and Price Change % are entered for: "
                        + ", ".join(_price_conflicts["SKU"].astype(str))
                        + ". Direct Scenario Selling Price is used; the percent is NOT applied again.")
            _demand_conflicts = _cms_edited.loc[[r["demand_conflict"] for r in _resolved]]
            if not _demand_conflicts.empty:
                st.info("Multiple demand inputs found for: "
                        + ", ".join(_demand_conflicts["SKU"].astype(str))
                        + ". Priority: Scenario Units > Target Net Sales > Unit Change %. Other financial inputs remain active.")

            # =====================================================
            # 4) APPLY SCENARIOS BACK TO STORE-SKU BASELINE
            # =====================================================
            _cms_detail = _cms_all.copy()
            _cms_detail["Scenario Units"] = _cms_detail["Baseline Units"].astype(float)
            _cms_detail["Scenario Sales €"] = _cms_detail["Baseline Sales €"].astype(float)
            _cms_detail["Scenario Gross Margin €"] = _cms_detail["Baseline Gross Margin €"].astype(float)
            _cms_detail["Scenario Cost €"] = _cms_detail["Baseline Cost €"].astype(float)
            _cms_detail["Supplier Funding €"] = 0.0
            _cms_detail["Cost Saving at Scenario Units €"] = 0.0
            _cms_detail["Supplier Cost Discount %"] = 0.0
            _cms_detail["Funding Input Value"] = 0.0
            _cms_detail["Funding Type Applied"] = "None"
            _cms_detail["Funding Type Auto-Resolved"] = False
            _cms_detail["Scenario Selling Price €"] = _cms_detail["Unit_Price"]
            _cms_detail["Scenario Unit Cost €"] = _cms_detail["Unit_Cost"]
            _cms_detail["Scenario Applied"] = False
            _cms_detail["Scenario Type"] = "Baseline"
            _cms_detail["Units Input Method"] = "Baseline"
            _cms_detail["Demand Estimate Source"] = "Baseline"

            _cms_applied = _cms_edited[
                _cms_edited["Apply"].fillna(False).astype(bool)
            ].copy()

            for _, _er in _cms_applied.iterrows():
                _cat = str(_er["Category"])
                _sku = str(_er["SKU"])
                _scenario_type = str(_er.get("Scenario Type", "Manual / Combined"))

                _m = (
                    _cms_detail["Category"].astype(str).eq(_cat)
                    & _cms_detail["SKU"].astype(str).eq(_sku)
                )
                if _cms_store_scope != "All Stores":
                    _m &= _cms_detail["Store"].astype(str).eq(str(_cms_store_scope))

                if not _m.any():
                    continue

                _idx = _cms_detail.index[_m]
                _base_units = pd.to_numeric(
                    _cms_detail.loc[_idx, "Baseline Units"], errors="coerce"
                ).fillna(0.0)
                _current_price = pd.to_numeric(
                    _cms_detail.loc[_idx, "Unit_Price"], errors="coerce"
                ).fillna(0.0)
                _current_cost = pd.to_numeric(
                    _cms_detail.loc[_idx, "Unit_Cost"], errors="coerce"
                ).fillna(0.0)

                _price_override = max(
                    float(pd.to_numeric(pd.Series([_er.get("Scenario Selling Price €", 0)]), errors="coerce").fillna(0).iloc[0]),
                    0.0
                )
                _price_change = float(
                    pd.to_numeric(pd.Series([_er.get("Price Change %", 0)]), errors="coerce").fillna(0).iloc[0]
                ) / 100.0

                if _price_override > 0:
                    # Direct selling-price input is an absolute selling price across the affected store scope.
                    _scenario_price = pd.Series(_price_override, index=_idx, dtype=float)
                else:
                    _scenario_price = (_current_price * (1.0 + _price_change)).clip(lower=0.0)

                _cost_discount = max(
                    float(pd.to_numeric(pd.Series([_er.get("Supplier Cost Discount %", 0)]), errors="coerce").fillna(0).iloc[0]),
                    0.0
                ) / 100.0
                _scenario_cost = (_current_cost * (1.0 - _cost_discount)).clip(lower=0.0)

                _units_override = max(
                    float(pd.to_numeric(pd.Series([_er.get("Scenario Units", 0)]), errors="coerce").fillna(0).iloc[0]),
                    0.0
                )
                _unit_change = float(
                    pd.to_numeric(pd.Series([_er.get("Unit Change %", 0)]), errors="coerce").fillna(0).iloc[0]
                ) / 100.0

                _units_mode = str(_er.get("Units Input Mode", "Auto Forecast (Historical / Fallback)"))
                # All Categories scope lazily trains ONLY a SKU's applied category.
                # This prevents an All Categories editor from silently ignoring history.
                _sku_models = _cms_demand_map
                if _cms_category_scope == "All Categories" and _units_mode.startswith("Auto Forecast"):
                    _trained_cat = promo_learn_demand_from_history(history_raw, _cat)
                    _cat_skus = _cms_all.loc[_cms_all["Category"].astype(str).eq(str(_cat)), "SKU"].astype(str).unique()
                    _sku_models, _ = promo_build_demand_hierarchy(_trained_cat, _cat_skus, _cms_elasticity)
                _demand_src = "Manual / exact inputs"
                _target_net_sales = max(
                    float(pd.to_numeric(pd.Series([_er.get("Target Net Sales €", 0)]), errors="coerce").fillna(0).iloc[0]), 0.0
                )
                if _units_mode in ("Manual Units", "Target Net Sales"):
                    # Entered quantity or net sales is a network-wide total for the selected store scope.
                    # Preserve baseline unit shares when distributing to individual stores.
                    _w = _base_units.copy()
                    if float(_w.sum()) <= 0:
                        _w = pd.Series(1.0, index=_idx)
                    _w = _w / float(_w.sum())
                    if _units_mode == "Manual Units":
                        _scenario_units = _w * _units_override
                    else:
                        # Allocation by baseline shares, with store-specific scenario price if applicable.
                        # For a single direct promo price, this exactly meets Target Net Sales.
                        _weighted_price = float((_w * _scenario_price).sum())
                        _target_units = (_target_net_sales / _weighted_price) if _weighted_price > 0 else 0.0
                        _scenario_units = _w * _target_units
                elif _units_mode == "Unit Change %":
                    _scenario_units = (_base_units * (1.0 + _unit_change)).clip(lower=0.0)
                elif _units_mode == "Baseline Units":
                    _scenario_units = _base_units.copy()
                    _demand_src = "Unchanged units; supplier support / cost only"
                else:
                    # Historical price-response model when available; otherwise
                    # *labelled* fallback. Keep per-store price ratio and baseline.
                    _responses = []
                    for _si in _idx:
                        _old = float(_current_price.loc[_si])
                        _new = float(_scenario_price.loc[_si])
                        _ratio = _new/_old if _old > 0 else 1.0
                        _factor, _method, _e = promo_response_factor(
                            _ratio, _sku, _sku_models, _cms_elasticity, _cms_promo_event
                        )
                        _responses.append(_factor)
                    _scenario_units = (_base_units * pd.Series(_responses, index=_idx)).clip(lower=0.0)
                    _demand_src = promo_response_factor(1.0, _sku, _sku_models, _cms_elasticity)[1]

                _scenario_sales = _scenario_units * _scenario_price
                _gm_before_funding = _scenario_units * (_scenario_price - _scenario_cost)

                _fund_val = max(
                    float(pd.to_numeric(pd.Series([_er.get("Funding Value", 0)]), errors="coerce").fillna(0).iloc[0]),
                    0.0
                )
                _fund_type, _fund_auto = promo_resolve_funding_type(
                    _er.get("Funding Type", "None"), _fund_val
                )

                if _fund_type == "% of Sales":
                    _funding = _scenario_sales * (_fund_val / 100.0)
                elif _fund_type == "% of Price Reduction":
                    _funding = (
                        _scenario_units
                        * (_current_price - _scenario_price).clip(lower=0.0)
                        * (_fund_val / 100.0)
                    )
                elif _fund_type == "Fixed €/Unit":
                    _funding = _scenario_units * _fund_val
                elif _fund_type == "Fixed Campaign Amount":
                    _w = _scenario_sales.copy()
                    if float(_w.sum()) <= 0:
                        _w = _scenario_units.copy()
                    if float(_w.sum()) <= 0:
                        _w = pd.Series(1.0, index=_idx)
                    _w = _w / float(_w.sum())
                    _funding = _w * _fund_val
                else:
                    _funding = pd.Series(0.0, index=_idx, dtype=float)

                _scenario_gm = _gm_before_funding + _funding

                _cms_detail.loc[_idx, "Scenario Units"] = _scenario_units.to_numpy(dtype=float)
                _cms_detail.loc[_idx, "Scenario Sales €"] = _scenario_sales.to_numpy(dtype=float)
                _cms_detail.loc[_idx, "Scenario Gross Margin €"] = _scenario_gm.to_numpy(dtype=float)
                _cms_detail.loc[_idx, "Scenario Cost €"] = (_scenario_units * _scenario_cost).to_numpy(dtype=float)
                _cms_detail.loc[_idx, "Supplier Funding €"] = _funding.to_numpy(dtype=float)
                _cms_detail.loc[_idx, "Cost Saving at Scenario Units €"] = (
                    _scenario_units * (_current_cost - _scenario_cost)
                ).to_numpy(dtype=float)
                _cms_detail.loc[_idx, "Supplier Cost Discount %"] = _cost_discount * 100.0
                _cms_detail.loc[_idx, "Funding Input Value"] = _fund_val
                _cms_detail.loc[_idx, "Funding Type Applied"] = _fund_type
                _cms_detail.loc[_idx, "Funding Type Auto-Resolved"] = bool(_fund_auto)
                _cms_detail.loc[_idx, "Scenario Selling Price €"] = _scenario_price.to_numpy(dtype=float)
                _cms_detail.loc[_idx, "Scenario Unit Cost €"] = _scenario_cost.to_numpy(dtype=float)
                _cms_detail.loc[_idx, "Scenario Applied"] = True
                _cms_detail.loc[_idx, "Scenario Type"] = _scenario_type
                _cms_detail.loc[_idx, "Units Input Method"] = _units_mode
                _cms_detail.loc[_idx, "Demand Estimate Source"] = _demand_src

            # Independent accounting identity: GP = Net Sales - Purchase Cost + Funding.
            _scenario_gp_check = (
                _cms_detail["Scenario Sales €"] - _cms_detail["Scenario Cost €"]
                + _cms_detail["Supplier Funding €"]
            )
            if not np.allclose(
                _scenario_gp_check.to_numpy(dtype=float),
                _cms_detail["Scenario Gross Margin €"].to_numpy(dtype=float),
                rtol=1e-10, atol=0.01,
            ):
                st.error("Financial reconciliation FAILED: scenario GP differs from sales - cost + funding.")

            _cms_detail["Incremental Units"] = (
                _cms_detail["Scenario Units"] - _cms_detail["Baseline Units"]
            )
            _cms_detail["Incremental Sales €"] = (
                _cms_detail["Scenario Sales €"] - _cms_detail["Baseline Sales €"]
            )
            _cms_detail["Incremental Gross Margin €"] = (
                _cms_detail["Scenario Gross Margin €"] - _cms_detail["Baseline Gross Margin €"]
            )
            _cms_detail["Incremental Cost €"] = (
                _cms_detail["Scenario Cost €"] - _cms_detail["Baseline Cost €"]
            )

            # V5.9.44: same applied store/SKU rows feed the category and exports.
            if not _cms_applied.empty:
                _sup1, _sup2, _sup3, _sup4 = st.columns(4)
                _sup1.metric("Supplier Funding INCLUDED €", f"€{_cms_detail['Supplier Funding €'].sum():,.2f}")
                _sup2.metric("Unit Cost Discount Savings €", f"€{_cms_detail['Cost Saving at Scenario Units €'].sum():,.2f}")
                _sup3.metric("Applied SKUs", f"{len(_cms_applied):,}")
                _sup4.metric("Scenario Effective GP €", f"€{_cms_detail['Scenario Gross Margin €'].sum():,.0f}")
                st.caption(
                    "Supplier Cost Discount and Funding change effective GP and margins, not sales/units. "
                    "These totals are from the EXACT rows feeding category, store and Excel reports."
                )

            # V5.9.37: prominent verified BEFORE / AFTER figures, right below
            # the Quick Manual Promotion entry form (not 3 tables down).
            if _quick_saved_key in _manual_scenarios:
                _manual_rec = _manual_scenarios[_quick_saved_key]
                _sku_mask = (
                    _cms_detail["Category"].astype(str).eq(str(_quick_row["Category"]))
                    & _cms_detail["SKU"].astype(str).eq(str(_quick_row["SKU"]))
                    & _cms_detail["Scenario Applied"].astype(bool)
                )
                _sku_now = _cms_detail.loc[_sku_mask]
                _cat_now = _cms_detail.loc[
                    _cms_detail["Category"].astype(str).eq(str(_quick_row["Category"]))
                ]
                with _quick_manual_result_here.container(border=True):
                    st.markdown("#### MANUAL PROMOTION RESULT — SKU + TOTAL CATEGORY")
                    if _sku_now.empty or _cat_now.empty:
                        st.error("This manual promotion is saved but was not applied to the selected store/category scope.")
                    else:
                        _entered_units = float(_manual_rec["Scenario Units"])
                        _used_units = float(_sku_now["Scenario Units"].sum())
                        _sku_base_cost = float(_sku_now["Baseline Cost €"].sum())
                        _sku_new_cost = float(_sku_now["Scenario Cost €"].sum())
                        _cat_base_cost = float(_cat_now["Baseline Cost €"].sum())
                        _cat_new_cost = float(_cat_now["Scenario Cost €"].sum())
                        _sku_base_sales = float(_sku_now["Baseline Sales €"].sum())
                        _sku_base_gp = float(_sku_now["Baseline Gross Margin €"].sum())
                        _sku_new_sales = float(_sku_now["Scenario Sales €"].sum())
                        _sku_new_gp = float(_sku_now["Scenario Gross Margin €"].sum())
                        _cat_base_sales = float(_cat_now["Baseline Sales €"].sum())
                        _cat_base_gp = float(_cat_now["Baseline Gross Margin €"].sum())
                        _cat_new_sales = float(_cat_now["Scenario Sales €"].sum())
                        _cat_new_gp = float(_cat_now["Scenario Gross Margin €"].sum())
                        _sku_base_pct = (100 * _sku_base_gp / _sku_base_sales) if _sku_base_sales > 0 else float('nan')
                        _sku_new_pct = (100 * _sku_new_gp / _sku_new_sales) if _sku_new_sales > 0 else float('nan')
                        _cat_base_pct = (100 * _cat_base_gp / _cat_base_sales) if _cat_base_sales > 0 else float('nan')
                        _cat_new_pct = (100 * _cat_new_gp / _cat_new_sales) if _cat_new_sales > 0 else float('nan')
                        _sku_base_markup = (100 * _sku_base_gp / _sku_base_cost) if _sku_base_cost > 0 else float('nan')
                        _sku_new_markup = (100 * _sku_new_gp / _sku_new_cost) if _sku_new_cost > 0 else float('nan')
                        _cat_base_markup = (100 * _cat_base_gp / _cat_base_cost) if _cat_base_cost > 0 else float('nan')
                        _cat_new_markup = (100 * _cat_new_gp / _cat_new_cost) if _cat_new_cost > 0 else float('nan')
                        _price_used = (_sku_new_sales / _used_units) if _used_units > 0 else float(_manual_rec["Scenario Selling Price €"])
                        if abs(_used_units - _entered_units) > 0.001:
                            st.error(f"Units mismatch: entered {_entered_units:,.0f}, but USED {_used_units:,.0f}. Please check store scope.")
                        else:
                            st.success(f"CONFIRMED: {_quick_row['SKU']} — {_used_units:,.0f} units at €{_price_used:,.2f}. Both results use this exact scenario.")
                        _u1, _u2, _u3 = st.columns(3)
                        _u1.metric("Manual units ENTERED", f"{_entered_units:,.0f}")
                        _u2.metric("Scenario units USED", f"{_used_units:,.0f}")
                        _u3.metric("Scenario price USED", f"€{_price_used:,.2f}")
                        st.markdown("**1 — Selected SKU (product own margin)**")
                        _s1, _s2, _s3 = st.columns(3)
                        _s1.metric("SKU Margin % BEFORE", f"{_sku_base_pct:.2f}%")
                        _s2.metric("SKU Margin % AFTER", f"{_sku_new_pct:.2f}%", f"{_sku_new_pct-_sku_base_pct:+.2f} pp", delta_color="off")
                        _s3.metric("SKU Gross Profit AFTER", f"€{_sku_new_gp:,.0f}", f"€{_sku_new_gp-_sku_base_gp:+,.0f}", delta_color="off")
                        _m1, _m2 = st.columns(2)
                        _m1.metric("SKU Markup % BEFORE · Cost-Based", "—" if pd.isna(_sku_base_markup) else f"{_sku_base_markup:.2f}%")
                        _m2.metric("SKU Markup % AFTER · Cost-Based", "—" if pd.isna(_sku_new_markup) else f"{_sku_new_markup:.2f}%",
                                   "—" if pd.isna(_sku_new_markup) or pd.isna(_sku_base_markup) else f"{_sku_new_markup-_sku_base_markup:+.2f} pp", delta_color="off")
                        st.markdown("**2 — Total Category (all SKU, including other applied scenarios)**")
                        _c1, _c2, _c3 = st.columns(3)
                        _c1.metric("Category Margin % BEFORE", f"{_cat_base_pct:.2f}%")
                        _c2.metric("Category Margin % AFTER", f"{_cat_new_pct:.2f}%", f"{_cat_new_pct-_cat_base_pct:+.2f} pp", delta_color="off")
                        _c3.metric("Category Gross Profit AFTER", f"€{_cat_new_gp:,.0f}", f"€{_cat_new_gp-_cat_base_gp:+,.0f}", delta_color="off")
                        _cm1, _cm2 = st.columns(2)
                        _cm1.metric("Category Markup % BEFORE · Cost-Based", "—" if pd.isna(_cat_base_markup) else f"{_cat_base_markup:.2f}%")
                        _cm2.metric("Category Markup % AFTER · Cost-Based", "—" if pd.isna(_cat_new_markup) else f"{_cat_new_markup:.2f}%",
                                    "—" if pd.isna(_cat_new_markup) or pd.isna(_cat_base_markup) else f"{_cat_new_markup-_cat_base_markup:+.2f} pp", delta_color="off")
                        # Explain mix dilution using the exact scenario data on screen.
                        _extra_sales = _cat_new_sales - _cat_base_sales
                        _extra_gp = _cat_new_gp - _cat_base_gp
                        if _extra_sales > .01 and _cat_base_sales > .01:
                            _incremental_rate = 100.0 * _extra_gp / _extra_sales
                            if _cat_new_pct < _cat_base_pct - .005:
                                st.info(
                                    f"Why margin % fell: additional sales €{_extra_sales:,.0f} produced "
                                    f"additional GP €{_extra_gp:,.0f}, an incremental margin of "
                                    f"{_incremental_rate:.2f}%. This is below the existing category "
                                    f"margin {_cat_base_pct:.2f}%, so category margin rate declined. "
                                    "Higher GP € does not always mean higher GP/Sales %."
                                )
                            else:
                                st.caption(
                                    f"Category incremental margin = €{_extra_gp:,.0f} / "
                                    f"€{_extra_sales:,.0f} = {_incremental_rate:.2f}%. "
                                    f"Baseline category margin = {_cat_base_pct:.2f}%."
                                )
                        st.caption(
                            "The values above reflect the SAVED promotion. Edit the Quick Manual form and press "
                            "'Apply manual promotion to category' to save a NEW price, quantity or funding."
                        )
                        st.caption(
                            "Exact formulas: SKU Sales = Units × Price; SKU GP = Units × (Price − Unit Cost) + Supplier Funding. "
                            "Category Gross Margin % = sum(GP) ÷ sum(Net Sales) × 100; "
                            "Category Markup % = sum(GP) ÷ sum(Purchase Cost) × 100. "
                            "Both use EX-VAT inputs and include all applied promotions."
                        )

            # V5.9.37: visible input-to-calculation proof from SAME row-level
            # values that feed the SKU and category financial summaries.
            if not _cms_applied.empty:
                st.markdown("##### Live Scenario Verification — entered vs USED values")
                _proof_rows = []
                for _, _p in _cms_applied.iterrows():
                    _pk = (
                        _cms_detail["Category"].astype(str).eq(str(_p["Category"]))
                        & _cms_detail["SKU"].astype(str).eq(str(_p["SKU"]))
                        & _cms_detail["Scenario Applied"].astype(bool)
                    )
                    _pg = _cms_detail.loc[_pk]
                    if _pg.empty:
                        continue
                    _ps = float(_pg["Scenario Sales €"].sum())
                    _pgp = float(_pg["Scenario Gross Margin €"].sum())
                    _bs = float(_pg["Baseline Sales €"].sum())
                    _bg = float(_pg["Baseline Gross Margin €"].sum())
                    _catg = _cms_detail.loc[
                        _cms_detail["Category"].astype(str).eq(str(_p["Category"]))
                    ]
                    _cbs = float(_catg["Baseline Sales €"].sum())
                    _cbg = float(_catg["Baseline Gross Margin €"].sum())
                    _css = float(_catg["Scenario Sales €"].sum())
                    _csg = float(_catg["Scenario Gross Margin €"].sum())
                    _mode = str(_p["Units Input Mode"])
                    _effective_units = float(_pg["Scenario Units"].sum())
                    _requested_units = float(_p["Scenario Units"]) if pd.notna(_p["Scenario Units"]) else np.nan
                    _proof_rows.append({
                        "SKU": str(_p["SKU"]),
                        "Units Mode": _mode,
                        "Automatic Activation": str(_p["Auto Input Trigger"]),
                        "Demand Evidence": str(_pg["Demand Estimate Source"].iloc[0]),
                        "Entered Units": _requested_units if _mode == "Manual Units" else np.nan,
                        "USED Units": _effective_units,
                        "Promo Price €": _ps / _effective_units if _effective_units > 0 else float(_p["Scenario Selling Price €"]),
                        "Cost Discount % USED": float(_pg["Supplier Cost Discount %"].iloc[0]),
                        "Unit Cost € USED": float(_pg["Scenario Cost €"].sum() / _effective_units) if _effective_units > 0 else np.nan,
                        "Funding Type USED": str(_pg["Funding Type Applied"].iloc[0]),
                        "Funding Value Entered": float(_p.get("Funding Value", 0)),
                        "Supplier Funding € USED": float(_pg["Supplier Funding €"].sum()),
                        "Cost Saving at Scenario Units €": float(_pg["Cost Saving at Scenario Units €"].sum()),
                        "Scenario GP € USED": _pgp,
                        "Incremental GP €": _pgp - _bg,
                        "SKU GM % Before": _bg / _bs * 100 if _bs > 0 else np.nan,
                        "SKU GM % After": _pgp / _ps * 100 if _ps > 0 else np.nan,
                        "Category GM % Before": _cbg / _cbs * 100 if _cbs > 0 else np.nan,
                        "Category GM % After": _csg / _css * 100 if _css > 0 else np.nan,
                        "Category Margin Change pp": (
                            (_csg / _css - _cbg / _cbs) * 100
                            if _css > 0 and _cbs > 0 else np.nan
                        ),
                    })
                    if _mode == "Manual Units" and abs(_effective_units - _requested_units) > 0.51:
                        st.error(f"Manual SKU {str(_p['SKU'])}: entered {_requested_units:,.0f} units but calculation used {_effective_units:,.0f}.")
                if _proof_rows:
                    _proof = pd.DataFrame(_proof_rows)
                    st.dataframe(_proof.style.format({
                        "Entered Units": "{:,.0f}", "USED Units": "{:,.0f}",
                        "Promo Price €": "€{:,.2f}",
                        "Cost Discount % USED": "{:.2f}%",
                        "Unit Cost € USED": "€{:,.2f}",
                        "Funding Value Entered": "{:,.2f}",
                        "Supplier Funding € USED": "€{:,.2f}",
                        "Cost Saving at Scenario Units €": "€{:,.2f}",
                        "Scenario GP € USED": "€{:,.2f}",
                        "Incremental GP €": "€{:+,.2f}",
                        "SKU GM % Before": "{:.2f}%", "SKU GM % After": "{:.2f}%",
                        "Category GM % Before": "{:.2f}%", "Category GM % After": "{:.2f}%",
                        "Category Margin Change pp": "{:+.2f}",
                    }), hide_index=True, width="stretch")
                    st.caption(
                        "FUNDING AND DISCOUNT ARE LIVE: Price/units determine Net Sales; "
                        "Cost Discount reduces Unit Cost and raises GP; Funding adds to effective GP. "
                        "Fixed Campaign Amount is a TOTAL per applied SKU, allocated across its stores. "
                        "Funding values are scenario assumptions, not confirmed receipts."
                    )
                    st.caption(
                        "The SKU and category percentages here are calculated from the SAME applied units, "
                        "prices, costs and funding as the detail tables below. Units alone change GP €; "
                        "with unchanged price/cost/funding per unit, SKU GM % may stay constant."
                    )

            # =====================================================
            # 5) FIRST RESULT: TOTAL CATEGORY IMPACT
            # =====================================================
            def _cms_summary_by(_frame, _group_cols):
                _rows = []
                for _keys, _g in _frame.groupby(_group_cols, sort=True):
                    if not isinstance(_keys, tuple):
                        _keys = (_keys,)
                    _row = {c: v for c, v in zip(_group_cols, _keys)}

                    _bu = float(_g["Baseline Units"].sum())
                    _su = float(_g["Scenario Units"].sum())
                    _bs = float(_g["Baseline Sales €"].sum())
                    _ss = float(_g["Scenario Sales €"].sum())
                    _bg = float(_g["Baseline Gross Margin €"].sum())
                    _sg = float(_g["Scenario Gross Margin €"].sum())
                    _bc = float(_g["Baseline Cost €"].sum())
                    _sc = float(_g["Scenario Cost €"].sum())

                    _base_margin = (_bg / _bs * 100.0) if _bs > 0 else np.nan
                    _scenario_margin = (_sg / _ss * 100.0) if _ss > 0 else np.nan
                    _required_scenario_gm = (
                        _ss * (_bg / _bs) if _bs > 0 else np.nan
                    )
                    _margin_gap = (
                        _sg - _required_scenario_gm
                        if pd.notna(_required_scenario_gm) else np.nan
                    )

                    _row.update({
                        "Category Baseline Units": _bu,
                        "Category Scenario Units": _su,
                        "Category Incremental Units": _su - _bu,
                        "Category Baseline Sales €": _bs,
                        "Category Scenario Sales €": _ss,
                        "Category Incremental Sales €": _ss - _bs,
                        "Category Baseline GM €": _bg,
                        "Category Scenario GM €": _sg,
                        "Category Baseline Cost €": _bc,
                        "Category Scenario Cost €": _sc,
                        "Category Incremental Cost €": _sc-_bc,
                        "Category Baseline Markup %": (100.0*_bg/_bc) if _bc > 0 else np.nan,
                        "Category Scenario Markup %": (100.0*_sg/_sc) if _sc > 0 else np.nan,
                        "Category Markup Change pp": ((100.0*_sg/_sc)-(100.0*_bg/_bc)) if _sc > 0 and _bc > 0 else np.nan,
                        "Incremental Category GM €": _sg - _bg,
                        "Category GM Growth %": (
                            ((_sg / _bg) - 1.0) * 100.0 if _bg > 0 else np.nan
                        ),
                        "Category Baseline Margin %": _base_margin,
                        "Category Scenario Margin %": _scenario_margin,
                        "Category Margin Change pp": (
                            _scenario_margin - _base_margin
                            if pd.notna(_scenario_margin) and pd.notna(_base_margin)
                            else np.nan
                        ),
                        "Required Incremental GM to Hold Margin €": (
                            _required_scenario_gm - _bg
                            if pd.notna(_required_scenario_gm) else np.nan
                        ),
                        "Margin Protection Gap €": _margin_gap,
                        "Funding Needed to Hold Margin €": (
                            max(-_margin_gap, 0.0)
                            if pd.notna(_margin_gap) else np.nan
                        ),
                        "Supplier Funding €": float(_g["Supplier Funding €"].sum()),
                        "Cost Saving at Scenario Units €": float(_g["Cost Saving at Scenario Units €"].sum()),
                    })
                    _rows.append(_row)
                return pd.DataFrame(_rows)

            # V5.9.29: check replacement model using only the changed rows' deltas.
            # All untouched store/SKU rows MUST remain at baseline.
            _cms_untouched = _cms_detail.loc[~_cms_detail["Scenario Applied"]]
            _cms_tolerance = 0.01
            _cms_untouched_ok = all(
                abs(float((_cms_untouched[scenario] - _cms_untouched[baseline]).sum())) <= _cms_tolerance
                and bool(((_cms_untouched[scenario] - _cms_untouched[baseline]).abs() <= _cms_tolerance).all())
                for scenario, baseline in [
                    ("Scenario Units", "Baseline Units"),
                    ("Scenario Sales €", "Baseline Sales €"),
                    ("Scenario Gross Margin €", "Baseline Gross Margin €"),
                    ("Scenario Cost €", "Baseline Cost €"),
                ]
            )
            _cms_baseline_totals = _cms_detail[[
                "Baseline Units", "Baseline Sales €", "Baseline Gross Margin €"
            ]].sum()
            _cms_scenario_totals = _cms_detail[[
                "Scenario Units", "Scenario Sales €", "Scenario Gross Margin €"
            ]].sum()
            _cms_applied_rows = _cms_detail.loc[_cms_detail["Scenario Applied"]]
            _cms_reconciliation = {
                "Units": float(_cms_scenario_totals["Scenario Units"] - _cms_baseline_totals["Baseline Units"] - _cms_applied_rows["Incremental Units"].sum()),
                "Sales €": float(_cms_scenario_totals["Scenario Sales €"] - _cms_baseline_totals["Baseline Sales €"] - _cms_applied_rows["Incremental Sales €"].sum()),
                "GM €": float(_cms_scenario_totals["Scenario Gross Margin €"] - _cms_baseline_totals["Baseline Gross Margin €"] - _cms_applied_rows["Incremental Gross Margin €"].sum()),
                "Cost €": float(_cms_detail["Scenario Cost €"].sum() - _cms_detail["Baseline Cost €"].sum() - _cms_applied_rows["Incremental Cost €"].sum()),
            }
            _cms_reconciliation_ok = _cms_untouched_ok and all(
                abs(v) <= _cms_tolerance for v in _cms_reconciliation.values()
            )

            # V5.9.33: Independent Excel-style SKU reconciliation against the
            # same row-level sales and effective GP values used by Category Summary.
            _cms_sku_audit = (_cms_detail.groupby(["Category", "SKU"], as_index=False)
                .agg(**{
                    "Baseline Units": ("Baseline Units", "sum"),
                    "Baseline Sales €": ("Baseline Sales €", "sum"),
                    "Baseline GP €": ("Baseline Gross Margin €", "sum"),
                    "Baseline Purchase Cost €": ("Baseline Cost €", "sum"),
                    "Expected Purchase Cost €": ("Scenario Cost €", "sum"),
                    "Expected Units": ("Scenario Units", "sum"),
                    "Expected Net Sales €": ("Scenario Sales €", "sum"),
                    "Expected Effective GP €": ("Scenario Gross Margin €", "sum"),
                    "Supplier Funding €": ("Supplier Funding €", "sum"),
                    "Cost Saving at Scenario Units €": ("Cost Saving at Scenario Units €", "sum"),
                }))
            _cms_sku_audit["Expected Effective Margin %"] = np.where(
                _cms_sku_audit["Expected Net Sales €"] > 0,
                _cms_sku_audit["Expected Effective GP €"] /
                _cms_sku_audit["Expected Net Sales €"] * 100.0,
                np.nan,
            )
            _cms_sku_audit["Expected Cost-Based Markup %"] = np.where(
                _cms_sku_audit["Expected Purchase Cost €"] > 0,
                _cms_sku_audit["Expected Effective GP €"] /
                _cms_sku_audit["Expected Purchase Cost €"] * 100.0,
                np.nan,
            )
            _cms_sku_audit["Incremental GP €"] = (
                _cms_sku_audit["Expected Effective GP €"] - _cms_sku_audit["Baseline GP €"]
            )
            _audit_diffs = {
                "Scenario Sales €": float(
                    _cms_sku_audit["Expected Net Sales €"].sum() -
                    _cms_detail["Scenario Sales €"].sum()),
                "Scenario GP €": float(
                    _cms_sku_audit["Expected Effective GP €"].sum() -
                    _cms_detail["Scenario Gross Margin €"].sum()),
                "Scenario Cost €": float(
                    _cms_sku_audit["Expected Purchase Cost €"].sum() -
                    _cms_detail["Scenario Cost €"].sum()),
            }
            _cms_audit_ok = all(abs(v) < 0.01 for v in _audit_diffs.values())
            if not _cms_audit_ok:
                st.error(f"SKU reconciliation failed: {_audit_diffs}")

            _cms_cat_summary = _cms_summary_by(_cms_detail, ["Category"])

            # Check the category aggregation independently against the SKU audit.
            _check_categories = _cms_sku_audit.groupby("Category").agg(
                sales=("Expected Net Sales €", "sum"),
                gp=("Expected Effective GP €", "sum"),
                cost=("Expected Purchase Cost €", "sum"),
            )
            _summary_check = _cms_cat_summary.set_index("Category")
            _max_sales_diff = float((
                _check_categories["sales"] - _summary_check["Category Scenario Sales €"]
            ).abs().max()) if len(_check_categories) else 0.0
            _max_gp_diff = float((
                _check_categories["gp"] - _summary_check["Category Scenario GM €"]
            ).abs().max()) if len(_check_categories) else 0.0
            _max_cost_diff = float((
                _check_categories["cost"] - _summary_check["Category Scenario Cost €"]
            ).abs().max()) if len(_check_categories) else 0.0
            if _max_sales_diff > 0.01 or _max_gp_diff > 0.01 or _max_cost_diff > 0.01:
                st.error("Category Summary reconciliation failed: SKU sum differs from category totals.")

            # Total business row uses exactly the same full-network logic.
            _tot = _cms_summary_by(
                _cms_detail.assign(_TOTAL_BUSINESS="TOTAL BUSINESS"),
                ["_TOTAL_BUSINESS"]
            )
            if not _tot.empty:
                _tot = _tot.rename(columns={"_TOTAL_BUSINESS": "Category"})
                _cms_cat_summary = pd.concat(
                    [_cms_cat_summary, _tot],
                    ignore_index=True,
                    sort=False
                )

            # V5.9.31 - Excel Category Summary: SUM of expected net sales and
            # expected effective gross profit, then the weighted margin rate.
            # User-entered target percentages are not substituted for actual margins.
            st.markdown("##### Target Sales-Based Gross Margin by Category (Excel Category Summary)")
            st.caption(
                "Edit target margin for each category. Scenario Net Sales = sum(Scenario Units × Scenario Price); "
                "Scenario Effective GP = sum(Units × (Price − Scenario Cost) + Supplier Funding). "
                "Sales-based GM % = total GP / total net sales. Separately, Cost-based Markup % = total GP / total purchase cost. "
                "This existing target is SALES-BASED; it is NOT a markup target. Only applied SKUs change. All prices and costs must be EX VAT."
            )
            _cms_target_categories = _cms_cat_summary.loc[
                _cms_cat_summary["Category"].astype(str).ne("TOTAL BUSINESS")
            ].copy()
            _cms_target_input = _cms_target_categories[["Category"]].copy()
            _cms_target_input["Target Margin %"] = 45.0
            _cms_target_edited = st.data_editor(
                _cms_target_input,
                key="cms_v5931_targets",
                hide_index=True,
                width="stretch",
                num_rows="fixed",
                disabled=["Category"],
                column_config={"Target Margin %": st.column_config.NumberColumn(
                    "Target Margin %", min_value=0.0, max_value=100.0,
                    step=0.5, format="%.2f%%",
                    help="Planning goal only; does not change SKU economics or actual margin."
                )},
            )
            _cms_target_map = dict(zip(
                _cms_target_edited["Category"].astype(str),
                pd.to_numeric(_cms_target_edited["Target Margin %"], errors="coerce").fillna(45.0)
            ))
            # Manual Promotion targets remain local to the Manual Promotion view.
            # They do not change independent Smart Margin scenario assumptions.
            st.session_state["cms_v5945_category_targets"] = dict(_cms_target_map)
            _cms_cat_summary["Target Margin %"] = _cms_cat_summary["Category"].map(_cms_target_map)
            _cms_is_total = _cms_cat_summary["Category"].astype(str).eq("TOTAL BUSINESS")
            _cms_target_weights = _cms_target_categories["Category Scenario Sales €"].clip(lower=0)
            _cms_target_vals = _cms_target_categories["Category"].map(_cms_target_map).fillna(45.0)
            _cms_business_target = (
                float((_cms_target_weights * _cms_target_vals).sum() / _cms_target_weights.sum())
                if float(_cms_target_weights.sum()) > 0 else float(_cms_target_vals.mean())
            )
            _cms_cat_summary.loc[_cms_is_total, "Target Margin %"] = _cms_business_target
            _cms_cat_summary["Gap to Target pp"] = (
                _cms_cat_summary["Category Scenario Margin %"] - _cms_cat_summary["Target Margin %"]
            )
            _cms_cat_summary["Additional GP to Target €"] = (
                _cms_cat_summary["Category Scenario Sales €"]
                * _cms_cat_summary["Target Margin %"] / 100
                - _cms_cat_summary["Category Scenario GM €"]
            ).clip(lower=0)
            _cms_cat_summary["Planning Priority"] = np.select(
                [
                    _cms_cat_summary["Gap to Target pp"] <= -3.0,
                    _cms_cat_summary["Gap to Target pp"] < 0,
                ],
                ["High", "Medium"], default="Low"
            )
            if _cms_category_scope != "All Categories":
                _focus = _cms_cat_summary[
                    _cms_cat_summary["Category"].astype(str).eq(str(_cms_category_scope))
                ].copy()
            else:
                _focus = _cms_cat_summary[
                    _cms_cat_summary["Category"].astype(str).eq("TOTAL BUSINESS")
                ].copy()

            with st.expander("Excel-style SKU Calculation Audit (V5.9.37)", expanded=False):
                st.caption(
                    "Every SKU, including unchanged products, is shown. Expected Net Sales and "
                    "Expected Effective GP sum to the Category Summary values. "
                    "Funding is included once in effective GP and may require "
                    "a different treatment for statutory accounting reports."
                )
                st.dataframe(_cms_sku_audit, width="stretch", hide_index=True)
                st.download_button(
                    "⬇ Download SKU Calculation Audit (XLSX)",
                    dataframe_to_xlsx_bytes(_cms_sku_audit, "SKU Audit"),
                    file_name="Category_Scenario_SKU_Audit_V5932.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="cms_v5932_sku_audit_export",
                )
                if _cms_audit_ok and _max_sales_diff <= 0.01 and _max_gp_diff <= 0.01:
                    st.success("SKU totals match Category Summary sales and effective GP (tolerance €0.01).")

            st.markdown("#### 2. Total Category Impact")
            if _cms_reconciliation_ok:
                st.caption(
                    "✓ Reconciliation passed: unchanged SKUs retain baseline values; "
                    "all scenario deltas are explained by applied store/SKU rows."
                )
            else:
                st.error(
                    "Category reconciliation failed. Do not use the scenario result until "
                    "the changed SKU totals and unchanged SKU baseline values agree. "
                    f"Differences: {_cms_reconciliation}"
                )
            st.caption(
                "This is the TOTAL category result. SKUs with no entered changes stay on baseline; "
                "SKUs with entered values are automatically replaced with their scenario economics, "
                "then the whole category is recalculated."
            )

            if not _focus.empty:
                _f = _focus.iloc[0]
                _focus_label = (
                    str(_cms_category_scope)
                    if _cms_category_scope != "All Categories"
                    else "TOTAL BUSINESS"
                )

                st.markdown("##### Excel-style Category Summary — Target vs Scenario")
                _tg1, _tg2, _tg3, _tg4 = st.columns(4)
                _tg1.metric("Target Category GM % · Sales-Based", f"{float(_f['Target Margin %']):.2f}%")
                _tg2.metric("Scenario Gross Margin % · Sales-Based", (
                    "—" if pd.isna(_f["Category Scenario Margin %"])
                    else f"{float(_f['Category Scenario Margin %']):.2f}%"))
                _tg3.metric("Gap to Target", (
                    "—" if pd.isna(_f["Gap to Target pp"])
                    else f"{float(_f['Gap to Target pp']):+.2f} pp"))
                _tg4.metric("Additional GP to Reach Target €", (
                    f"€{float(_f['Additional GP to Target €']):,.0f}"))
                st.caption(
                    "This target is a commercial planning benchmark, not an adjustment to profit. "
                    "The additional GP calculation holds scenario net sales constant. "
                    "When All Categories is selected, the business target is a scenario-sales-weighted average of category targets."
                )

                st.markdown("##### Category Gross Profit Impact")
                _ci1, _ci2, _ci3, _ci4 = st.columns(4)
                _ci1.metric(
                    f"{_focus_label} Baseline GM €",
                    f"€{float(_f['Category Baseline GM €']):,.0f}"
                )
                _ci2.metric(
                    f"{_focus_label} Scenario GM €",
                    f"€{float(_f['Category Scenario GM €']):,.0f}"
                )
                _ci3.metric(
                    "Incremental Category GM €",
                    f"€{float(_f['Incremental Category GM €']):+,.0f}"
                )
                _ci4.metric(
                    "Category GM Growth %",
                    (
                        "—" if pd.isna(_f["Category GM Growth %"])
                        else f"{float(_f['Category GM Growth %']):+.2f}%"
                    ),
                    help="Gross-profit growth: (Scenario Category GM ÷ Baseline Category GM) − 1. This is the profit-growth percentage driven by scenario units, price, cost and funding."
                )

                _ci5, _ci6, _ci7, _ci8 = st.columns(4)
                _ci5.metric(
                    "Category Baseline Sales €",
                    f"€{float(_f['Category Baseline Sales €']):,.0f}"
                )
                _ci6.metric(
                    "Category Scenario Sales €",
                    f"€{float(_f['Category Scenario Sales €']):,.0f}",
                    f"€{float(_f['Category Incremental Sales €']):+,.0f}"
                )
                _ci7.metric(
                    "Category Baseline Units",
                    f"{float(_f['Category Baseline Units']):,.0f}"
                )
                _ci8.metric(
                    "Category Scenario Units",
                    f"{float(_f['Category Scenario Units']):,.0f}",
                    f"{float(_f['Category Incremental Units']):+,.0f}"
                )

                st.markdown("##### Two different profitability ratios (EX VAT)")
                st.caption("Gross Margin % uses **Net Sales €** as denominator; Markup % uses **Purchase Cost €**. Do not compare the percentages as though they were the same metric.")
                _mr1, _mr2, _mr3 = st.columns(3)
                _mr1.metric(
                    "Baseline Gross Margin % · Sales-Based",
                    (
                        "—" if pd.isna(_f["Category Baseline Margin %"])
                        else f"{float(_f['Category Baseline Margin %']):.2f}%"
                    )
                )
                _mr2.metric(
                    "Scenario Gross Margin % · Sales-Based",
                    (
                        "—" if pd.isna(_f["Category Scenario Margin %"])
                        else f"{float(_f['Category Scenario Margin %']):.2f}%"
                    )
                )
                _mr3.metric(
                    "Gross Margin Change",
                    (
                        "—" if pd.isna(_f["Category Margin Change pp"])
                        else f"{float(_f['Category Margin Change pp']):+.2f} pp"
                    ),
                    help="Margin rate can fall even when total Gross Margin € and Category GM Growth % rise."
                )

                _mk1, _mk2, _mk3 = st.columns(3)
                _mk1.metric("Baseline Markup % · Cost-Based",
                    "—" if pd.isna(_f["Category Baseline Markup %"]) else f"{float(_f['Category Baseline Markup %']):.2f}%")
                _mk2.metric("Scenario Markup % · Cost-Based",
                    "—" if pd.isna(_f["Category Scenario Markup %"]) else f"{float(_f['Category Scenario Markup %']):.2f}%")
                _mk3.metric("Markup Change",
                    "—" if pd.isna(_f["Category Markup Change pp"]) else f"{float(_f['Category Markup Change pp']):+.2f} pp")
                st.caption(
                    "Category Gross Margin % = ALL category gross margin € / ALL category sales € × 100. "
                    "It is not an average of SKU margin percentages. "
                    "Cost-Based Markup % = ALL category gross profit € / ALL category purchase cost € × 100. "
                    "Purchase cost includes scenario cost discounts; supplier funding contributes to effective GP but is not subtracted again from purchase cost."
                )

            # V5.9.30: Exact additive category-margin bridge.
            # Each applied store/SKU contributes (delta GM - baseline category margin * delta Sales)
            # / scenario category Sales. The sum of these contributions equals category margin change pp.
            st.markdown("##### Why Did Total Category Margin % Change?")
            if not _focus.empty and float(_f["Category Scenario Sales €"]) > 0 and float(_f["Category Baseline Sales €"]) > 0:
                _bridge_category = str(_cms_category_scope)
                if _bridge_category == "All Categories":
                    _bridge_frame = _cms_detail.copy()
                else:
                    _bridge_frame = _cms_detail.loc[
                        _cms_detail["Category"].astype(str).eq(_bridge_category)
                    ].copy()
                _bridge_rate = float(_f["Category Baseline GM €"]) / float(_f["Category Baseline Sales €"])
                _bridge_denominator = float(_f["Category Scenario Sales €"])
                _bridge_changed = _bridge_frame.loc[_bridge_frame["Scenario Applied"]].copy()
                _bridge_rows = []
                for (_bcat, _bsku), _bg in _bridge_changed.groupby(["Category", "SKU"], sort=True):
                    _d_sales = float(_bg["Incremental Sales €"].sum())
                    _d_gm = float(_bg["Incremental Gross Margin €"].sum())
                    _bridge_pp = (_d_gm - _bridge_rate * _d_sales) / _bridge_denominator * 100.0
                    _bridge_rows.append({
                        "Category": str(_bcat),
                        "SKU": str(_bsku),
                        "Product": str(_bg["Product"].iloc[0]),
                        "Incremental Sales €": _d_sales,
                        "Incremental GM €": _d_gm,
                        "Category Margin Contribution pp": _bridge_pp,
                        "GM vs Baseline Rate €": _d_gm - _bridge_rate * _d_sales,
                    })
                _bridge_df = pd.DataFrame(_bridge_rows)
                _bridge_total_pp = float(_bridge_df["Category Margin Contribution pp"].sum()) if not _bridge_df.empty else 0.0
                _bridge_expected_pp = float(_f["Category Margin Change pp"])
                if abs(_bridge_total_pp - _bridge_expected_pp) > 0.000001:
                    st.error("Margin bridge reconciliation failed: category margin contributions do not add up.")
                _bm1, _bm2, _bm3 = st.columns(3)
                _bm1.metric("Total Category Margin Change", f"{_bridge_expected_pp:+.2f} pp")
                _bm2.metric("Margin Bridge SKU Sum", f"{_bridge_total_pp:+.2f} pp")
                _bm3.metric("Extra GM € to Restore Baseline Margin %", f"€{max(-float(_f['Margin Protection Gap €']), 0):,.0f}")
                st.caption(
                    "This is the impact on the ENTIRE category, not the SKU's own margin %. "
                    "SKU contribution (pp) = [SKU incremental GM € − (baseline category margin × SKU incremental sales €)] "
                    "/ scenario category sales € × 100. Contributions sum exactly to the category margin change. "
                    "Extra GM is a modelled shortfall at current scenario sales, not guaranteed supplier funding."
                )
                if not _bridge_df.empty:
                    st.dataframe(
                        _bridge_df.style.format({
                            "Incremental Sales €": "€{:+,.0f}",
                            "Incremental GM €": "€{:+,.0f}",
                            "Category Margin Contribution pp": "{:+.3f}",
                            "GM vs Baseline Rate €": "€{:+,.0f}",
                        }), width="stretch", hide_index=True,
                    )
                    if _bridge_expected_pp < -0.000001:
                        _gm_delta = float(_f["Incremental Category GM €"])
                        if _gm_delta > 0.005:
                            _gm_status = "Category GP € increased"
                        elif _gm_delta < -0.005:
                            _gm_status = "Category GP € decreased"
                        else:
                            _gm_status = "Category GP € remained approximately unchanged"
                        st.warning(
                            f"{_gm_status}, while the total category margin rate fell. "
                            "This scenario's additional sales and gross profit mix dilutes the baseline "
                            "margin rate. Review promo selling price, cost support, funding and demand assumptions."
                        )
            else:
                st.caption("Margin bridge requires positive baseline and scenario category sales.")

            if not _focus.empty:
                _bridge_row = _focus.iloc[0]
                st.markdown("##### Profit bridge — Price / Units / Cost / Supplier Funding")
                _fund_c1, _fund_c2, _fund_c3, _fund_c4 = st.columns(4)
                _fund_c1.metric("Incremental Net Sales €", f"€{float(_bridge_row['Category Incremental Sales €']):+,.0f}")
                _fund_c2.metric("Incremental Purchase Cost €", f"€{float(_bridge_row['Category Incremental Cost €']):+,.0f}")
                _fund_c3.metric("Funding Included € (scenario)", f"€{float(_bridge_row['Supplier Funding €']):,.0f}")
                _fund_c4.metric("Incremental Effective GP €", f"€{float(_bridge_row['Incremental Category GM €']):+,.0f}")
                st.caption("RECONCILIATION: Incremental Effective GP = Incremental Net Sales "
                           "− Incremental Purchase Cost + Supplier Funding. "
                           "Supplier cost discount reduces purchase cost; funding is a separate contribution. "
                           "Inputs are scenario assumptions until confirmed.")

            _cat_cols = [
                "Category",
                "Category Baseline Units", "Category Scenario Units", "Category Incremental Units",
                "Category Baseline Sales €", "Category Scenario Sales €", "Category Incremental Sales €",
                "Category Baseline GM €", "Category Scenario GM €", "Incremental Category GM €",
                "Category GM Growth %",
                "Category Baseline Cost €", "Category Scenario Cost €", "Category Incremental Cost €",
                "Category Baseline Margin %", "Category Scenario Margin %", "Category Margin Change pp",
                "Category Baseline Markup %", "Category Scenario Markup %", "Category Markup Change pp",
                "Supplier Funding €", "Cost Saving at Scenario Units €", "Target Margin %", "Gap to Target pp",
                "Additional GP to Target €", "Planning Priority",
            ]

            st.dataframe(
                _cms_cat_summary[_cat_cols].style.format({
                    "Category Baseline Units": "{:,.0f}",
                    "Category Scenario Units": "{:,.0f}",
                    "Category Incremental Units": "{:+,.0f}",
                    "Category Baseline Sales €": "€{:,.0f}",
                    "Category Scenario Sales €": "€{:,.0f}",
                    "Category Incremental Sales €": "€{:+,.0f}",
                    "Category Baseline GM €": "€{:,.0f}",
                    "Category Scenario GM €": "€{:,.0f}",
                    "Incremental Category GM €": "€{:+,.0f}",
                    "Category GM Growth %": "{:+.2f}%",
                    "Category Baseline Cost €": "€{:,.0f}",
                    "Category Scenario Cost €": "€{:,.0f}",
                    "Category Incremental Cost €": "€{:+,.0f}",
                    "Category Baseline Markup %": "{:.2f}%",
                    "Category Scenario Markup %": "{:.2f}%",
                    "Category Markup Change pp": "{:+.2f}",
                    "Category Baseline Margin %": "{:.2f}%",
                    "Category Scenario Margin %": "{:.2f}%",
                    "Category Margin Change pp": "{:+.2f}",
                    "Supplier Funding €": "€{:,.0f}",
                    "Cost Saving at Scenario Units €": "€{:,.0f}",
                    "Target Margin %": "{:.2f}%",
                    "Gap to Target pp": "{:+.2f}",
                    "Additional GP to Target €": "€{:,.0f}",
                }),
                width="stretch",
                hide_index=True,
            )

            # Margin protection remains available, but is clearly a CATEGORY control.
            if not _focus.empty:
                _f = _focus.iloc[0]
                with st.expander("Category Margin Protection Detail", expanded=False):
                    _mp1, _mp2, _mp3 = st.columns(3)
                    _mp1.metric(
                        "GM Required to Hold Baseline Margin %",
                        (
                            "—" if pd.isna(_f["Required Incremental GM to Hold Margin €"])
                            else f"€{float(_f['Required Incremental GM to Hold Margin €']):+,.0f}"
                        )
                    )
                    _mp2.metric(
                        "Margin Protection Gap",
                        (
                            "—" if pd.isna(_f["Margin Protection Gap €"])
                            else f"€{float(_f['Margin Protection Gap €']):+,.0f}"
                        )
                    )
                    _mp3.metric(
                        "Funding Needed to Hold Margin %",
                        (
                            "—" if pd.isna(_f["Funding Needed to Hold Margin €"])
                            else f"€{float(_f['Funding Needed to Hold Margin €']):,.0f}"
                        )
                    )

            # =====================================================
            # 6) SECOND RESULT: CHANGED SKU ECONOMICS ONLY
            # =====================================================
            st.markdown("#### 3. SKU Scenario Detail")
            st.caption(
                "This table is ONLY the changed product(s). SKU Margin % here is the product's own margin rate — "
                "it is not the total category margin %."
            )

            if _cms_applied.empty:
                st.info(
                    "No SKU scenario is active yet. Tick **Apply** on one or more products above."
                )
            else:
                _applied_keys = set(
                    zip(
                        _cms_applied["Category"].astype(str),
                        _cms_applied["SKU"].astype(str)
                    )
                )

                _sku_rows = []
                for (_cat, _sku), _g in _cms_detail.groupby(["Category", "SKU"], sort=True):
                    if (str(_cat), str(_sku)) not in _applied_keys:
                        continue

                    if _cms_store_scope != "All Stores":
                        _sg = _g[_g["Store"].astype(str).eq(str(_cms_store_scope))].copy()
                    else:
                        _sg = _g.copy()
                    if _sg.empty:
                        continue

                    _bu = float(_sg["Baseline Units"].sum())
                    _su = float(_sg["Scenario Units"].sum())
                    _bs = float(_sg["Baseline Sales €"].sum())
                    _ss = float(_sg["Scenario Sales €"].sum())
                    _bg = float(_sg["Baseline Gross Margin €"].sum())
                    _sgm = float(_sg["Scenario Gross Margin €"].sum())
                    _bc = float(_sg["Baseline Cost €"].sum())
                    _sc = float(_sg["Scenario Cost €"].sum())

                    _regular_price = (
                        float((_sg["Unit_Price"] * _sg["Baseline Units"]).sum() / _bu)
                        if _bu > 0
                        else float(pd.to_numeric(_sg["Unit_Price"], errors="coerce").fillna(0).mean())
                    )
                    _scenario_price = (
                        float((_sg["Scenario Selling Price €"] * _sg["Scenario Units"]).sum() / _su)
                        if _su > 0
                        else float(pd.to_numeric(_sg["Scenario Selling Price €"], errors="coerce").fillna(0).mean())
                    )
                    _current_cost = (
                        float((_sg["Unit_Cost"] * _sg["Baseline Units"]).sum() / _bu)
                        if _bu > 0
                        else float(pd.to_numeric(_sg["Unit_Cost"], errors="coerce").fillna(0).mean())
                    )
                    _scenario_cost = (
                        float((_sg["Scenario Unit Cost €"] * _sg["Scenario Units"]).sum() / _su)
                        if _su > 0
                        else float(pd.to_numeric(_sg["Scenario Unit Cost €"], errors="coerce").fillna(0).mean())
                    )

                    _base_margin_pct = (_bg / _bs * 100.0) if _bs > 0 else np.nan
                    _scenario_margin_pct = (_sgm / _ss * 100.0) if _ss > 0 else np.nan

                    # Category baseline GM is the full category across the network,
                    # even if only one store is being changed.
                    _cat_base_gm = float(
                        _cms_detail.loc[
                            _cms_detail["Category"].astype(str).eq(str(_cat)),
                            "Baseline Gross Margin €"
                        ].sum()
                    )

                    # Funding mechanics for unit target calculations.
                    _er_match = _cms_applied[
                        (_cms_applied["Category"].astype(str) == str(_cat))
                        & (_cms_applied["SKU"].astype(str) == str(_sku))
                    ]
                    _fund_type_for_target = (
                        str(_er_match.iloc[0].get("Funding Type", "None"))
                        if not _er_match.empty else "None"
                    )
                    _fund_value_for_target = (
                        float(pd.to_numeric(
                            pd.Series([_er_match.iloc[0].get("Funding Value", 0)]),
                            errors="coerce"
                        ).fillna(0).iloc[0])
                        if not _er_match.empty else 0.0
                    )
                    _fixed_funding = (
                        _fund_value_for_target
                        if _fund_type_for_target == "Fixed Campaign Amount"
                        else 0.0
                    )

                    # Effective variable GM per unit after scenario price/cost and
                    # all variable supplier-funding mechanics.
                    _variable_gm_per_unit = (
                        (_sgm - _fixed_funding) / _su
                        if _su > 0 else np.nan
                    )

                    if pd.notna(_variable_gm_per_unit) and _variable_gm_per_unit > 0:
                        _break_even_units = max(
                            (_bg - _fixed_funding) / _variable_gm_per_unit,
                            0.0
                        )
                        _units_for_5pct_cat_gm = max(
                            (_bg + 0.05 * _cat_base_gm - _fixed_funding)
                            / _variable_gm_per_unit,
                            0.0
                        )
                        _units_for_10pct_cat_gm = max(
                            (_bg + 0.10 * _cat_base_gm - _fixed_funding)
                            / _variable_gm_per_unit,
                            0.0
                        )
                    else:
                        _break_even_units = np.nan
                        _units_for_5pct_cat_gm = np.nan
                        _units_for_10pct_cat_gm = np.nan

                    _sku_incremental_gm = _sgm - _bg
                    _sku_category_gm_growth_contribution = (
                        (_sku_incremental_gm / _cat_base_gm) * 100.0
                        if _cat_base_gm > 0 else np.nan
                    )

                    _sku_rows.append({
                        "Category": str(_cat),
                        "SKU": str(_sku),
                        "Product": str(_sg["Product"].iloc[0]),
                        "Scenario Type": str(_sg["Scenario Type"].iloc[0]),
                        "Baseline Units": _bu,
                        "Scenario Units": _su,
                        "Incremental Units": _su - _bu,
                        "Unit Change %": ((_su / _bu - 1.0) * 100.0) if _bu > 0 else np.nan,
                        "Regular Selling Price €": _regular_price,
                        "Scenario Selling Price €": _scenario_price,
                        "Price Change %": (
                            ((_scenario_price / _regular_price) - 1.0) * 100.0
                            if _regular_price > 0 else np.nan
                        ),
                        "Current Unit Cost €": _current_cost,
                        "Scenario Unit Cost €": _scenario_cost,
                        "Baseline Sales €": _bs,
                        "Scenario Sales €": _ss,
                        "Incremental Sales €": _ss - _bs,
                        "Baseline SKU GM €": _bg,
                        "Scenario SKU GM €": _sgm,
                        "Incremental SKU GM €": _sku_incremental_gm,
                        "Scenario GM / Unit €": (
                            _sgm / _su if _su > 0 else np.nan
                        ),
                        "Category GM Growth Contribution %": _sku_category_gm_growth_contribution,
                        "GM Break-even Units": _break_even_units,
                        "Units for +5% Category GM": _units_for_5pct_cat_gm,
                        "Units for +10% Category GM": _units_for_10pct_cat_gm,
                        "SKU Baseline Margin %": _base_margin_pct,
                        "SKU Scenario Margin %": _scenario_margin_pct,
                        "Baseline SKU Cost €": _bc,
                        "Scenario SKU Cost €": _sc,
                        "SKU Baseline Markup %": (100.0*_bg/_bc) if _bc>0 else np.nan,
                        "SKU Scenario Markup %": (100.0*_sgm/_sc) if _sc>0 else np.nan,
                        "SKU Markup Change pp": ((100.0*_sgm/_sc)-(100.0*_bg/_bc)) if _bc>0 and _sc>0 else np.nan,
                        "SKU Margin Change pp": (
                            _scenario_margin_pct - _base_margin_pct
                            if pd.notna(_scenario_margin_pct) and pd.notna(_base_margin_pct)
                            else np.nan
                        ),
                        "Supplier Funding €": float(_sg["Supplier Funding €"].sum()),
                        "Funding Type Applied": str(_sg["Funding Type Applied"].iloc[0]),
                        "Funding Input Value": float(_sg["Funding Input Value"].iloc[0]),
                        "Supplier Cost Discount %": float(_sg["Supplier Cost Discount %"].iloc[0]),
                        "Cost Saving at Scenario Units €": float(_sg["Cost Saving at Scenario Units €"].sum()),
                        "Scenario GP Before Funding €": float(_sg["Scenario Sales €"].sum() - _sg["Scenario Cost €"].sum()),
                    })

                _sku_result = pd.DataFrame(_sku_rows)

                if not _sku_result.empty:
                    _sk1, _sk2, _sk3, _sk4 = st.columns(4)
                    _sk1.metric(
                        "Changed SKU Baseline GM €",
                        f"€{_sku_result['Baseline SKU GM €'].sum():,.0f}"
                    )
                    _sk2.metric(
                        "Changed SKU Scenario GM €",
                        f"€{_sku_result['Scenario SKU GM €'].sum():,.0f}",
                        f"€{_sku_result['Incremental SKU GM €'].sum():+,.0f}"
                    )
                    _sk3.metric(
                        "Changed SKU Baseline Units",
                        f"{_sku_result['Baseline Units'].sum():,.0f}"
                    )
                    _sk4.metric(
                        "Changed SKU Scenario Units",
                        f"{_sku_result['Scenario Units'].sum():,.0f}",
                        f"{_sku_result['Incremental Units'].sum():+,.0f}"
                    )

                    if len(_sku_result) == 1:
                        _one = _sku_result.iloc[0]
                        st.markdown("##### Unit Targets for Category Gross Profit")
                        _ut1, _ut2, _ut3, _ut4 = st.columns(4)
                        _ut1.metric(
                            "Scenario GM / Unit",
                            "—" if pd.isna(_one["Scenario GM / Unit €"])
                            else f"€{float(_one['Scenario GM / Unit €']):,.2f}"
                        )
                        _ut2.metric(
                            "GM Break-even Units",
                            "—" if pd.isna(_one["GM Break-even Units"])
                            else f"{int(np.ceil(float(_one['GM Break-even Units']))):,}"
                        )
                        _ut3.metric(
                            "Units for +5% Category GM",
                            "—" if pd.isna(_one["Units for +5% Category GM"])
                            else f"{int(np.ceil(float(_one['Units for +5% Category GM']))):,}"
                        )
                        _ut4.metric(
                            "Units for +10% Category GM",
                            "—" if pd.isna(_one["Units for +10% Category GM"])
                            else f"{int(np.ceil(float(_one['Units for +10% Category GM']))):,}"
                        )
                        st.caption(
                            "Unit targets are standalone targets for this SKU at the current scenario price/cost/funding. "
                            "Break-even = category Gross Margin € is not reduced. +5% / +10% targets show the units needed "
                            "for this SKU alone to lift total category Gross Margin € by that percentage."
                        )

                    # Make the two SKU-margin percentages visible without horizontal scrolling.
                    _front_sku_cols = [
                        "Category", "SKU", "Product", "Baseline Units", "Scenario Units",
                        "Regular Selling Price €", "Scenario Selling Price €",
                        "SKU Baseline Margin %", "SKU Scenario Margin %", "SKU Margin Change pp",
                        "SKU Baseline Markup %", "SKU Scenario Markup %", "SKU Markup Change pp",
                        "Baseline SKU GM €", "Scenario SKU GM €", "Incremental SKU GM €",
                        "Supplier Cost Discount %", "Cost Saving at Scenario Units €",
                        "Funding Type Applied", "Funding Input Value", "Supplier Funding €",
                    ]
                    _display_sku_cols = _front_sku_cols + [
                        c for c in _sku_result.columns if c not in _front_sku_cols
                    ]
                    st.dataframe(
                        _sku_result[_display_sku_cols].style.format({
                            "Baseline Units": "{:,.0f}",
                            "Scenario Units": "{:,.0f}",
                            "Incremental Units": "{:+,.0f}",
                            "Unit Change %": "{:+.1f}%",
                            "Regular Selling Price €": "€{:,.2f}",
                            "Scenario Selling Price €": "€{:,.2f}",
                            "Price Change %": "{:+.1f}%",
                            "Current Unit Cost €": "€{:,.2f}",
                            "Scenario Unit Cost €": "€{:,.2f}",
                            "Baseline Sales €": "€{:,.0f}",
                            "Scenario Sales €": "€{:,.0f}",
                            "Incremental Sales €": "€{:+,.0f}",
                            "Baseline SKU GM €": "€{:,.0f}",
                            "Scenario SKU GM €": "€{:,.0f}",
                            "Incremental SKU GM €": "€{:+,.0f}",
                            "Scenario GM / Unit €": "€{:,.2f}",
                            "Category GM Growth Contribution %": "{:+.2f}%",
                            "GM Break-even Units": "{:,.0f}",
                            "Units for +5% Category GM": "{:,.0f}",
                            "Units for +10% Category GM": "{:,.0f}",
                            "SKU Baseline Margin %": "{:.2f}%",
                            "SKU Scenario Margin %": "{:.2f}%",
                            "SKU Margin Change pp": "{:+.2f}",
                            "Baseline SKU Cost €": "€{:,.0f}",
                            "Scenario SKU Cost €": "€{:,.0f}",
                            "SKU Baseline Markup %": "{:.2f}%",
                            "SKU Scenario Markup %": "{:.2f}%",
                            "SKU Markup Change pp": "{:+.2f}",
                            "Supplier Funding €": "€{:,.0f}",
                            "Supplier Cost Discount %": "{:.2f}%",
                            "Cost Saving at Scenario Units €": "€{:,.0f}",
                            "Funding Input Value": "{:,.2f}",
                            "Scenario GP Before Funding €": "€{:,.0f}",
                        }),
                        width="stretch",
                        hide_index=True,
                    )

                    st.caption(
                        "SKU formula: Scenario Sales = Scenario Units × Scenario Selling Price. "
                        "Scenario SKU GP = Scenario Units × (EX-VAT Price − EX-VAT Cost) + Funding. "
                        "Gross Margin % = GP / Net Sales; Markup % = GP / Total Purchase Cost."
                    )

            # =====================================================
            # 7) STORE x CATEGORY DETAIL
            # =====================================================
            st.markdown("#### 4. Store × Category Detail")
            st.caption(
                "All branches remain visible. A single-store scenario changes only that branch; All Stores applies the SKU scenario across the network."
            )

            _store_summary = _cms_summary_by(_cms_detail, ["Store", "Category"])

            _store_total_rows = []
            for _st, _g in _cms_detail.groupby("Store", sort=True):
                _tmp = _cms_summary_by(
                    _g.assign(_TOTAL_STORE="TOTAL STORE"),
                    ["_TOTAL_STORE"]
                )
                if not _tmp.empty:
                    _tmp["Store"] = str(_st)
                    _tmp = _tmp.rename(columns={"_TOTAL_STORE": "Category"})
                    _store_total_rows.append(_tmp)

            if _store_total_rows:
                _store_summary = pd.concat(
                    [_store_summary] + _store_total_rows,
                    ignore_index=True,
                    sort=False,
                )

            _store_summary["_TotalOrder"] = (
                _store_summary["Category"].astype(str).eq("TOTAL STORE").astype(int)
            )
            _store_summary = _store_summary.sort_values(
                ["Store", "_TotalOrder", "Category"],
                ascending=[True, True, True]
            ).drop(columns=["_TotalOrder"])

            _store_cols = [
                "Store", "Category",
                "Category Baseline Units", "Category Scenario Units", "Category Incremental Units",
                "Category Baseline Sales €", "Category Scenario Sales €", "Category Incremental Sales €",
                "Category Baseline GM €", "Category Scenario GM €", "Incremental Category GM €",
                "Category GM Growth %",
                "Category Baseline Cost €", "Category Scenario Cost €", "Category Incremental Cost €",
                "Category Baseline Margin %", "Category Scenario Margin %", "Category Margin Change pp",
                "Category Baseline Markup %", "Category Scenario Markup %", "Category Markup Change pp",
                "Supplier Funding €", "Cost Saving at Scenario Units €",
            ]

            st.dataframe(
                _store_summary[_store_cols].style.format({
                    "Category Baseline Units": "{:,.0f}",
                    "Category Scenario Units": "{:,.0f}",
                    "Category Incremental Units": "{:+,.0f}",
                    "Category Baseline Sales €": "€{:,.0f}",
                    "Category Scenario Sales €": "€{:,.0f}",
                    "Category Incremental Sales €": "€{:+,.0f}",
                    "Category Baseline GM €": "€{:,.0f}",
                    "Category Scenario GM €": "€{:,.0f}",
                    "Incremental Category GM €": "€{:+,.0f}",
                    "Category GM Growth %": "{:+.2f}%",
                    "Category Baseline Cost €": "€{:,.0f}",
                    "Category Scenario Cost €": "€{:,.0f}",
                    "Category Incremental Cost €": "€{:+,.0f}",
                    "Category Baseline Markup %": "{:.2f}%",
                    "Category Scenario Markup %": "{:.2f}%",
                    "Category Markup Change pp": "{:+.2f}",
                    "Supplier Funding €": "€{:,.0f}",
                    "Cost Saving at Scenario Units €": "€{:,.0f}",
                    "Category Baseline Margin %": "{:.2f}%",
                    "Category Scenario Margin %": "{:.2f}%",
                    "Category Margin Change pp": "{:+.2f}",
                }),
                width="stretch",
                hide_index=True,
            )

            # V5.9.38 — xlsx buttons belong INSIDE Promo Intelligence, because
            # this workspace ends with st.stop() before the old global exports.
            st.markdown("#### Download Promotion Results (.xlsx)")
            _promo_export_scope = f"{_cms_store_scope}_{_cms_category_scope}_{_cms_horizon}W".replace(" ", "_").replace("/", "_")
            _promo_xls1, _promo_xls2, _promo_xls3 = st.columns(3)
            with _promo_xls1:
                st.download_button(
                    "⬇ Category Summary XLSX",
                    dataframe_to_xlsx_bytes(_cms_cat_summary[_cat_cols], "Category Summary"),
                    file_name=f"Promo_Category_Summary_{_promo_export_scope}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"promo_v5938_category_{_manual_scope_key}", use_container_width=True,
                )
            with _promo_xls2:
                st.download_button(
                    "⬇ SKU Scenario XLSX",
                    dataframe_to_xlsx_bytes(_cms_sku_audit, "SKU Scenario"),
                    file_name=f"Promo_SKU_Scenario_{_promo_export_scope}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"promo_v5938_sku_{_manual_scope_key}", use_container_width=True,
                )
            with _promo_xls3:
                st.download_button(
                    "⬇ Store Detail XLSX",
                    dataframe_to_xlsx_bytes(_store_summary[_store_cols], "Store Detail"),
                    file_name=f"Promo_Store_Detail_{_promo_export_scope}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"promo_v5938_store_{_manual_scope_key}", use_container_width=True,
                )
            # Sidebar buttons are visible at any scroll position in this workspace.
            with st.sidebar:
                st.markdown("---")
                st.markdown("### Promo Excel Downloads")
                st.download_button(
                    "⬇ Category Summary (.xlsx)",
                    dataframe_to_xlsx_bytes(_cms_cat_summary[_cat_cols], "Category Summary"),
                    file_name=f"Promo_Category_Summary_{_promo_export_scope}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"promo_v5938_sidebar_category_{_manual_scope_key}", use_container_width=True,
                )
                st.download_button(
                    "⬇ SKU Scenario (.xlsx)",
                    dataframe_to_xlsx_bytes(_cms_sku_audit, "SKU Scenario"),
                    file_name=f"Promo_SKU_Scenario_{_promo_export_scope}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"promo_v5938_sidebar_sku_{_manual_scope_key}", use_container_width=True,
                )
                st.download_button(
                    "⬇ Store Detail (.xlsx)",
                    dataframe_to_xlsx_bytes(_store_summary[_store_cols], "Store Detail"),
                    file_name=f"Promo_Store_Detail_{_promo_export_scope}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"promo_v5938_sidebar_store_{_manual_scope_key}", use_container_width=True,
                )

            st.info(
                "**Calculation hierarchy:** SKU scenario inputs → SKU economics → replace only applied SKU(s) → "
                "recalculate the TOTAL category → recalculate network / store totals. "
                "Products with no entered changes remain in category baseline totals."
            )

            st.caption(
                "Direct selling price overrides Price Change %. Units are automatically inferred from entered quantity, target sales, unit change or price forecast. "
                "Supplier funding is included in Scenario Gross Margin. Scenario assumptions remain sandboxed and do not write back "
                "to Forecast, Inventory or Planogram."
            )

    with _promo_tab2:
        st.markdown("### Historical Promo Performance")
        st.caption(
            f"{store} · {category} · observed promo vs non-promo sales. "
            "This is descriptive evidence, not a causal elasticity estimate."
        )

        if (
            history_raw is None
            or history_raw.empty
            or not {"Store", "Category", "SKU", "Promo_Flag"}.issubset(history_raw.columns)
        ):
            st.info("No usable promo history is available.")
        else:
            _ph = history_raw.copy()
            _ph["Store"] = _ph["Store"].astype(str)
            _ph["Category"] = _ph["Category"].astype(str)
            _ph["SKU"] = _ph["SKU"].astype(str)
            _ph = _ph[
                _ph["Store"].eq(str(store))
                & _ph["Category"].eq(str(category))
            ].copy()

            _u_col = (
                "Units_Sold" if "Units_Sold" in _ph.columns
                else ("Weekly_Units" if "Weekly_Units" in _ph.columns else None)
            )

            if _u_col is None or _ph.empty:
                st.info("No usable promo history is available for the selected store/category.")
            else:
                _ph["_Units"] = pd.to_numeric(_ph[_u_col], errors="coerce").fillna(0.0)
                _ph["_Promo"] = pd.to_numeric(
                    _ph["Promo_Flag"], errors="coerce"
                ).fillna(0).gt(0)

                _hist_rows = []
                for _sku, _g in _ph.groupby("SKU", sort=True):
                    _pv = _g.loc[_g["_Promo"], "_Units"]
                    _nv = _g.loc[~_g["_Promo"], "_Units"]
                    _uplift = np.nan
                    if len(_pv) >= 2 and len(_nv) >= 4 and float(_nv.mean()) > 0:
                        _uplift = float(_pv.mean() / _nv.mean() - 1.0)
                    _product = ""
                    if "Product" in _g.columns and not _g["Product"].dropna().empty:
                        _product = str(_g["Product"].dropna().iloc[0])
                    _hist_rows.append({
                        "SKU": str(_sku),
                        "Product": _product,
                        "Promo Weeks": int(len(_pv)),
                        "Non-Promo Weeks": int(len(_nv)),
                        "Observed Promo Uplift": _uplift,
                        "History Status": "Usable" if pd.notna(_uplift) else "Insufficient Promo History",
                    })

                _hist_table = pd.DataFrame(_hist_rows)
                st.dataframe(
                    _hist_table.style.format({
                        "Observed Promo Uplift": lambda x: "—" if pd.isna(x) else f"{x:+.1%}"
                    }),
                    width="stretch",
                    hide_index=True,
                )

    # =====================================================
    # V5.9.38 — STORE-AWARE SMART MARGIN OPTIMIZER (PILOT)
    # =====================================================
    with _promo_tab3:
        st.markdown("### Smart Margin Optimizer — Promotion & Supplier Plan")
        st.caption(
            "Set a category margin target. See recommended SKU prices, discounts, 2/4-week demand, "
            "and OPTIONAL supplier funding negotiation asks. Price-only results and conditional "
            "results (if funding is agreed) are always kept separate. Manual Promotion is not overwritten."
        )
        _pilot_source = _cms_all if "_cms_all" in locals() else pd.DataFrame()
        if _pilot_source is None or _pilot_source.empty:
            st.info("Current store-by-SKU baseline is unavailable. Load current data first.")
        else:
            _pilot_scope_categories = sorted(_pilot_source["Category"].astype(str).unique().tolist())
            _pilot_preferred = str(_cms_category_scope)
            _pilot_idx = _pilot_scope_categories.index(_pilot_preferred) if _pilot_preferred in _pilot_scope_categories else 0
            _opt_a, _opt_b, _opt_c = st.columns(3)
            with _opt_a:
                _pilot_cat = st.selectbox("Category to optimize", _pilot_scope_categories, index=_pilot_idx, key="promo_v5938_opt_category")
            # V5.9.69: Smart Margin has its OWN per-category targets. Manual
            # Promotion editing must never silently overwrite this optimizer.
            _smart_targets = st.session_state.setdefault("promo_v5969_independent_targets", {})
            _previous_opt_cat = st.session_state.get("promo_v5969_active_category")
            if _previous_opt_cat != str(_pilot_cat):
                st.session_state["promo_v5938_opt_target"] = float(
                    _smart_targets.get(str(_pilot_cat), 50.0))
                st.session_state["promo_v5969_active_category"] = str(_pilot_cat)
            with _opt_b:
                _pilot_target = st.number_input("Target Gross Margin % · Sales-Based", min_value=0.0, max_value=95.0, value=50.0, step=0.5, key="promo_v5938_opt_target")
                _smart_targets[str(_pilot_cat)] = float(_pilot_target)
                st.caption("Independent Smart Margin target. Manual Promotion targets DO NOT override this plan.")
            with _opt_c:
                st.metric("Scenario Period", f"{_cms_horizon} weeks")
            _pilot_hist = promo_store_first_sales(history_raw)
            _pilot_models = promo_learn_demand_from_history(history_raw, _pilot_cat)
            _active_category_skus = set(_pilot_source.loc[
                _pilot_source["Category"].astype(str).eq(str(_pilot_cat)), "SKU"
            ].astype(str))
            if not _pilot_models.empty:
                _pilot_models = _pilot_models[_pilot_models["SKU"].astype(str).isin(_active_category_skus)].copy()
            _pilot_model_map, _pilot_evidence = promo_build_demand_hierarchy(
                _pilot_models, _active_category_skus, _cms_elasticity
            )
            st.caption(
                f"Demand method: {_pilot_evidence['sku_count']} SKU historical · "
                f"{_pilot_evidence['category_count']} category historical proxy · "
                f"{_pilot_evidence['assumption_count']} assumption fallback."
            )
            if _pilot_evidence["category_elasticity"] is not None:
                st.info(
                    f"Category price-response proxy: {_pilot_evidence['category_elasticity']:.2f}, "
                    f"estimated by pooling {_pilot_evidence['sku_count']} independently fitted SKUs. "
                    "This is an observational category proxy, not a validated SKU-level coefficient."
                )
            elif _pilot_evidence["assumption_count"]:
                st.warning(
                    "Some price responses still use the fallback assumption because neither that SKU "
                    "nor enough independent peer SKUs have reliable price history."
                )
            with st.expander("Demand training diagnostics by SKU", expanded=False):
                _model_diagnostics = pd.DataFrame([dict({"SKU":sku},**info) for sku,info in _pilot_model_map.items()])
                if _model_diagnostics.empty:
                    st.info("Upload Store, Category, SKU, Week_Start, Units_Sold and weekly selling prices (Actual_Unit_Price or Revenue). Promo_Flag / OOS_Days are optional.")
                else:
                    _diag_cols = [c for c in ["SKU", "Demand Tier", "Demand Method", "Elasticity Used",
                        "History Rows", "History Weeks", "History Stores", "Price Levels", "Price Range %",
                        "Promo Rows", "Price Source", "Peer Fitted SKU Count", "Model Note"] if c in _model_diagnostics]
                    st.dataframe(_model_diagnostics[_diag_cols], hide_index=True, width="stretch")
                    st.download_button("⬇ Demand Hierarchy Diagnostics XLSX",
                        dataframe_to_xlsx_bytes(_model_diagnostics, "Demand Evidence"),
                        file_name=f"Demand_Evidence_{_pilot_cat.replace(' ','_')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key=f"promo_v5941_evidence_{_pilot_cat}")
            _pilot_base = _pilot_source[_pilot_source["Category"].astype(str).eq(str(_pilot_cat))].copy()
            if _cms_store_scope != "All Stores":
                _pilot_base = _pilot_base[_pilot_base["Store"].astype(str).eq(str(_cms_store_scope))].copy()
            _pilot_active_stores = int(_pilot_base["Store"].astype(str).nunique())
            _pilot_historical = _pilot_hist[_pilot_hist["Store"].isin(_pilot_base["Store"].astype(str))].copy() if not _pilot_hist.empty else pd.DataFrame()

            with st.expander("Historical selling-store count / store-normalized demand", expanded=False):
                if history_raw is None or history_raw.empty or not {"Store", "Category", "Week_Start"}.issubset(history_raw.columns):
                    st.info("Dated store-level weekly history is required to show changing selling-store coverage.")
                else:
                    _ch = history_raw[history_raw["Category"].astype(str).eq(str(_pilot_cat))].copy()
                    _qu = "Units_Sold" if "Units_Sold" in _ch else ("Weekly_Units" if "Weekly_Units" in _ch else None)
                    if _qu is not None and not _ch.empty:
                        _ch["_D"] = pd.to_datetime(_ch["Week_Start"], errors="coerce")
                        _ch["_U"] = pd.to_numeric(_ch[_qu], errors="coerce").fillna(0).clip(lower=0)
                        _ch = _ch.dropna(subset=["_D"])
                        _ch = _ch[_ch["_U"] > 0]
                        if not _ch.empty:
                            _weeks = _ch.groupby("_D", as_index=False).agg(
                                Selling_Stores=("Store","nunique"), Category_Units=("_U","sum")
                            ).sort_values("_D")
                            _weeks["Units_per_Selling_Store"] = _weeks["Category_Units"] / _weeks["Selling_Stores"].clip(lower=1)
                            _weeks = _weeks.rename(columns={"_D":"Week_Start"}).tail(26)
                            st.dataframe(_weeks, hide_index=True, width="stretch")
                            st.caption("Selling stores = stores with a recorded positive sale that week, NOT necessarily all physically open stores. Store growth alone is not promotion uplift; existing current stores are already in the baseline.")
                        else:
                            st.info("No positive dated sales to count selling stores.")
                    else:
                        st.info("Units data is unavailable for observed store-count trend.")
            with st.expander("Store Growth Adjustment (optional)", expanded=False):
                if history_raw is None or history_raw.empty or _pilot_hist.empty:
                    st.warning("No dated Store-level historical sales found. Store opening estimates are unavailable; current loaded stores are still counted.")
                else:
                    _known = len(_pilot_historical)
                    _newer = int((_pilot_historical["Start Evidence"] == "First recorded sale — estimated").sum())
                    st.caption(
                        f"{_pilot_active_stores} loaded stores in this scenario · {_known} have dated first-sales evidence · "
                        f"{_newer} started appearing after the first history weeks. "
                        "First recorded sales are NOT verified opening dates."
                    )
                    if st.checkbox("Show first recorded sale dates", value=False, key="promo_v5940_store_dates"):
                        st.dataframe(_pilot_historical, hide_index=True, width="stretch")
                        st.download_button(
                            "⬇ Store First-Sales Evidence XLSX",
                            dataframe_to_xlsx_bytes(_pilot_historical, "Store First Sales"),
                            file_name=f"Store_First_Sales_{_pilot_cat.replace(' ','_')}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            key=f"promo_v5938_first_sales_{_pilot_cat}",
                        )
                _shop1, _shop2, _shop3 = st.columns(3)
                _shop1.metric("Stores in current baseline", _pilot_active_stores)
                _planned_new = _shop2.number_input(
                    "Planned additional stores", min_value=0, max_value=1000, value=0, step=1,
                    key="promo_v5938_planned_stores",
                    help="Future openings cannot be inferred from historical dates. Enter confirmed or hypothetical new stores manually.",
                )
                _new_prod = _shop3.slider(
                    "New-store productivity vs existing %", 10, 150, 60, 5,
                    key="promo_v5938_new_store_prod",
                    help="Assumed initial demand per new store compared with current average store. Not a learned forecast.",
                )
                if _cms_store_scope != "All Stores" and _planned_new:
                    st.warning("Planned additional stores require All Stores scope; ignored in the selected-store scenario.")
                _effective_new = int(_planned_new) if _cms_store_scope == "All Stores" else 0
                _store_factor = (1.0 + _effective_new / _pilot_active_stores * (_new_prod / 100.0)) if _pilot_active_stores else 1.0
                st.caption(
                    "Existing stores are ALREADY included in the store-level forecast. Their historic growth is not added again. "
                    "Only manually entered FUTURE stores add expected volume, with the selected productivity assumption. "
                    "New-store SKU mix and margins are assumed equal to the current weighted category mix."
                )
            # Guardrails remain active even while collapsed.
            with st.expander("Advanced Optimization Settings — price, SKU and protection limits", expanded=False):
                _pilot_elas = float(_cms_elasticity)
                st.caption(f"Fallback price elasticity: {_pilot_elas:.2f} (change under Manual Promotion > Advanced demand assumptions).")
                _pc1, _pc2 = st.columns(2)
                _pilot_price_cap = _pc1.slider(
                    "Maximum price movement ±%", 2.5, 20.0, 10.0, 2.5,
                    key="promo_v5940_opt_price",
                )
                _pilot_max_skus = _pc2.slider(
                    "Max SKUs to change / negotiate", 1,
                    min(20, max(1, _pilot_base["SKU"].nunique())),
                    min(5, max(1, _pilot_base["SKU"].nunique())), 1,
                    key="promo_v5940_opt_max_skus",
                )
                _pf1, _pf2 = st.columns(2)
                _pilot_sales_floor = _pf1.slider(
                    "Minimum sales retained (%)", 70, 110, 95, 5,
                    key="promo_v5940_opt_min_sales",
                )
                _pilot_gp_floor = _pf2.slider(
                    "Minimum gross profit retained (%)", 70, 120, 100, 5,
                    key="promo_v5940_opt_min_gp",
                )
                _pilot_funding_cap = st.number_input(
                    "Maximum illustrative supplier funding ask €/unit",
                    min_value=0.0, max_value=50.0, value=0.75, step=0.05,
                    key="promo_v5940_funding_cap",
                    help="Negotiation cap only. No supplier support is booked unless confirmed."
                )
                st.caption("The price-only optimizer protects sales and GP independently; funding asks are a second, conditional planning step. Supplier agreements and promo profitability are not guaranteed.")
            st.caption(
                f"Guardrails: ≥{_pilot_sales_floor:.0f}% category sales · ≥{_pilot_gp_floor:.0f}% gross profit · "
                f"price movement ±{_pilot_price_cap:.1f}% · up to {_pilot_max_skus} SKUs · "
                f"funding ask capped at €{_pilot_funding_cap:.2f}/unit."
            )

            _sku_base = _pilot_base.assign(
                Units=pd.to_numeric(_pilot_base["Baseline Units"], errors="coerce").fillna(0),
                Sales=pd.to_numeric(_pilot_base["Baseline Sales €"], errors="coerce").fillna(0),
                CostTotal=pd.to_numeric(_pilot_base["Baseline Units"], errors="coerce").fillna(0) *
                          pd.to_numeric(_pilot_base["Unit_Cost"], errors="coerce").fillna(0),
            )[["SKU", "Units", "Sales", "CostTotal"]]
            _recommendations, _p_base, _p_after = promo_margin_optimization_pilot(
                _sku_base, _pilot_target, elasticity=_pilot_elas,
                max_change_pct=_pilot_price_cap, max_skus=_pilot_max_skus,
                min_sales_factor=_pilot_sales_floor / 100.0,
                min_gp_factor=_pilot_gp_floor / 100.0,
                future_store_factor=_store_factor,
                demand_params=_pilot_model_map,
                add_promo_event=_cms_promo_event,
            )
            _pilot_out, _action_summary = promo_build_actionable_plan(
                _sku_base, _recommendations, _pilot_target,
                future_store_factor=_store_factor, max_skus=_pilot_max_skus,
                funding_cap_per_unit=_pilot_funding_cap,
            )
            # Funding is NOT counted in the price-only recommendation or actual GP.
            if abs(_action_summary["price_sales"] - _p_after[0]) > 0.02 or abs(_action_summary["price_gp"] - _p_after[1]) > 0.02:
                st.error("Optimizer reconciliation failed: SKU proposals do not sum to category. Do not use these recommendations until resolved.")
            st.markdown("#### Category result — price plan vs. conditional funding")
            st.caption("Optimizer target remains SALES-BASED Gross Margin %. Cost-based Markup % is shown separately; it is NOT a second optimization target. All prices/costs are EX VAT.")
            _p1, _p2, _p3, _p4 = st.columns(4)
            _p1.metric("Current Category Margin", f"{_p_base[2]:.2f}%")
            _p2.metric("Forecast Margin (prices only)", f"{_p_after[2]:.2f}%", f"{_p_after[2]-_p_base[2]:+.2f} pp")
            _p3.metric("Margin IF funding agreed", f"{_action_summary['conditional_margin']:.2f}%")
            _p4.metric("Target Gross Margin · Sales-Based", f"{_pilot_target:.2f}%")
            # No-funding purchase cost is independent of approved supplier income.
            # In this price-only model GP = Sales - Cost, so cost = Sales - GP.
            _pilot_baseline_cost = _p_base[0] - _p_base[1]
            _pilot_price_cost = _p_after[0] - _p_after[1]
            _pilot_mk_base = (100.0 * _p_base[1] / _pilot_baseline_cost) if _pilot_baseline_cost > 0 else np.nan
            _pilot_mk_price = (100.0 * _p_after[1] / _pilot_price_cost) if _pilot_price_cost > 0 else np.nan
            _pilot_mk_conditional = (100.0 * _action_summary['conditional_gp'] / _pilot_price_cost) if _pilot_price_cost > 0 else np.nan
            _pm1, _pm2, _pm3 = st.columns(3)
            _pm1.metric("Baseline Markup % · Cost-Based", f"{_pilot_mk_base:.2f}%" if np.isfinite(_pilot_mk_base) else "—")
            _pm2.metric("Forecast Markup % · Price Only", f"{_pilot_mk_price:.2f}%" if np.isfinite(_pilot_mk_price) else "—")
            _pm3.metric("Markup % IF Funding Agreed", f"{_pilot_mk_conditional:.2f}%" if np.isfinite(_pilot_mk_conditional) else "—")
            _a1, _a2, _a3 = st.columns(3)
            _a1.metric("Forecast Sales € (prices only)", f"€{_p_after[0]:,.0f}", f"€{_p_after[0]-_p_base[0]:+,.0f}")
            _a2.metric("Forecast Gross Profit € (prices only)", f"€{_p_after[1]:,.0f}", f"€{_p_after[1]-_p_base[1]:+,.0f}")
            _a3.metric("Supplier funding TO REQUEST €", f"€{_action_summary['funding_total']:,.0f}", "NOT agreed / NOT in forecast GP", delta_color="off")
            # V5.9.42: target changes always update these mathematical needs,
            # even when capped price and funding RECOMMENDATIONS cannot move.
            st.markdown("##### Why might the suggested prices / funding stay unchanged?")
            _fe1, _fe2, _fe3 = st.columns(3)
            _fe1.metric("Funding NEEDED for target € (theoretical)", f"€{_action_summary['required_funding']:,.0f}")
            _fe2.metric("Funding possible under current CAP €", f"€{_action_summary['funding_cap_total']:,.0f}")
            _fe3.metric("Uncovered target shortfall €", f"€{_action_summary['unfunded_gap']:,.0f}")
            _needed_disc = (100.0 * _action_summary['unfunded_gap'] / _pilot_price_cost) if _pilot_price_cost > 0 else np.nan
            st.caption(
                "ALTERNATIVE COST NEGOTIATION: At unchanged forecast sales and capped funding, "
                + (f"an additional {_needed_disc:.2f}% weighted purchase-cost saving would cover the remaining target gap "
                   if np.isfinite(_needed_disc) and _needed_disc <= 100 else
                   "the remaining target gap cannot be covered by a realistic 0–100% cost reduction alone ")
                + "(illustrative only; not a supplier commitment)."
            )
            _uncapped_rate = _action_summary['uncapped_needed_per_unit']
            _rate_note = (f"€{_uncapped_rate:.3f}/unit" if np.isfinite(_uncapped_rate) else "not available (no eligible units)")
            st.caption(
                f"To reach {_pilot_target:.2f}% at the price-only scenario sales level, "
                f"total ADDITIONAL eligible supplier support would have to be "
                f"€{_action_summary['required_funding']:,.0f}; "
                f"equivalent to {_rate_note} across the selected SKU pool, BEFORE applying "
                f"the current €{_pilot_funding_cap:.2f}/unit negotiation cap. "
                "This is an arithmetic planning requirement, NOT approved supplier support."
            )
            _price_reached = abs(_p_after[2] - _pilot_target) < .005 or _p_after[2] > _pilot_target
            if not _price_reached and _action_summary['funding_cap_binding']:
                _price_bound = bool(_recommendations) and all(
                    abs(float(_r['Price Change %'])) >= _pilot_price_cap - 1e-8
                    for _r in _recommendations
                )
                _sku_bound = len(_recommendations) >= int(_pilot_max_skus)
                _reasons = []
                if _price_bound: _reasons.append("allowed price-movement limit")
                if _sku_bound: _reasons.append("maximum changed-SKU count")
                _reasons.append("supplier funding cap")
                st.warning(
                    "Your target is above the current plan's capped result. "
                    "Raising the target can leave the same prices and funding ask because "
                    + ", ".join(_reasons) + " are binding or constrain the search. "
                    "The shortfall and theoretical funding needed above DO change. "
                    "This is a greedy planning heuristic, not proof of the global optimum."
                )
            if _action_summary["unfunded_gap"] <= 0.01:
                st.success("The target is met in the model (with supplier funding ONLY if the requested support is agreed and eligible as GP).")
            else:
                st.warning(
                    f"Under these constraints, the target remains {max(0., _pilot_target-_action_summary['conditional_margin']):.2f} pp away "
                    f"even if all requested funding is agreed. Further GP needed: €{_action_summary['unfunded_gap']:,.0f}. "
                    "This pilot cannot establish that the target is impossible."
                )
            st.caption(
                f"Category Sales €{_p_base[0]:,.0f} → €{_p_after[0]:,.0f}; "
                f"required additional GP at proposed sales €{_action_summary['required_funding']:,.0f}; "
                f"planned future-store volume multiplier {_store_factor:.3f}×. "
                "Supplier funding is a NEGOTIATION REQUEST, not earned income."
            )
            st.markdown("#### Recommended SKU actions")
            if not _pilot_out.empty:
                _pilot_out = _pilot_out.copy()
                # Net sales - PRICE-ONLY GP is gross purchase cost for each SKU;
                # unapproved funding NEVER reduces this denominator.
                _pilot_costs = _pilot_out["Forecast Sales €"] - _pilot_out["Forecast GP € (Price Only)"]
                _pilot_out["SKU Markup % (Price Only)"] = np.where(
                    _pilot_costs > 0, _pilot_out["Forecast GP € (Price Only)"] / _pilot_costs * 100.0, np.nan)
                _pilot_out["SKU Markup % (If Funded)"] = np.where(
                    _pilot_costs > 0, _pilot_out["Forecast GP € (If Funded)"] / _pilot_costs * 100.0, np.nan)
                _display = _pilot_out[[
                    "SKU", "Action", "Current Price €", "Recommended Price €",
                    "Discount %", "Forecast Units", "Funding Ask €/Unit",
                    "Total Funding Ask €", "SKU Margin % (If Funded)", "SKU Markup % (If Funded)", "Demand Method",
                ]].copy()
                _display = _display.rename(columns={
                    "Funding Ask €/Unit":"Funding REQUEST €/Unit",
                    "Total Funding Ask €":"Total funding REQUEST €",
                    "SKU Margin % (If Funded)":"SKU Gross Margin % IF funded",
                    "SKU Markup % (If Funded)":"SKU Markup % IF funded",
                })
                st.dataframe(_display.style.format({
                    "Current Price €":"€{:.2f}", "Recommended Price €":"€{:.2f}",
                    "Discount %":"{:.1f}%", "Forecast Units":"{:,.0f}",
                    "Funding REQUEST €/Unit":"€{:.3f}",
                    "Total funding REQUEST €":"€{:,.0f}",
                    "SKU Gross Margin % IF funded":"{:.2f}%",
                    "SKU Markup % IF funded":"{:.2f}%",
                }), width="stretch", hide_index=True)
                with st.expander("Detailed SKU profitability and demand calculations", expanded=False):
                    st.dataframe(_pilot_out.style.format({
                        "Current Price €":"€{:.2f}","Recommended Price €":"€{:.2f}",
                        "Price Change %":"{:+.1f}%","Discount %":"{:.1f}%",
                        "Baseline Units":"{:,.0f}","Forecast Units":"{:,.0f}",
                        "Forecast Sales €":"€{:,.0f}","Forecast GP € (Price Only)":"€{:,.0f}",
                        "Forecast GP € (If Funded)":"€{:,.0f}",
                        "Funding Ask €/Unit":"€{:.3f}","Total Funding Ask €":"€{:,.0f}",
                        "Uncapped Funding Needed €/Unit (illustrative)":"€{:.3f}",
                        "SKU Margin % (Price Only)":"{:.2f}%", "SKU Margin % (If Funded)":"{:.2f}%",
                        "SKU Markup % (Price Only)":"{:.2f}%", "SKU Markup % (If Funded)":"{:.2f}%",
                    }), width="stretch", hide_index=True)
                st.download_button(
                    "⬇ Download Promo & Supplier Negotiation Plan (XLSX)",
                    dataframe_to_xlsx_bytes(_pilot_out, "Promo Plan"),
                    file_name=f"Smart_Promotion_Plan_{_pilot_cat.replace(' ', '_')}_{_cms_horizon}W.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"promo_v5940_opt_download_{_pilot_cat}_{_cms_horizon}",
                )
                st.caption("Price increases show 0% Discount. Funding requests are illustrative, capped per unit and spread over recommended / highest-volume SKUs; they are not supplier commitments.")
                _can_transfer = (
                    bool(_recommendations)
                    and _effective_new == 0
                    and (_cms_category_scope == "All Categories" or str(_cms_category_scope) == str(_pilot_cat))
                )
                if not _can_transfer and bool(_recommendations):
                    st.caption("To transfer this price plan, select the same category in Manual Promotion and set planned additional stores to 0. Future-store assumptions cannot be applied to its current-store baseline.")
                if st.button(
                    "→ Send PRICE-ONLY plan to Manual Promotion (funding excluded)",
                    key="promo_v5940_send_prices_to_manual", disabled=not _can_transfer,
                    help="Transfers proposed prices and exact forecast units for repriced SKUs only. Unapproved supplier funding is NEVER transferred.",
                ):
                    _manual_key_prefix = f"{_cms_store_scope}|{_cms_category_scope}|{_cms_horizon}"
                    _saved_plan = st.session_state.setdefault("cms_v5936_manual_scenarios", {})
                    _added, _skipped = 0, []
                    for _item in _recommendations:
                        _sku = str(_item["SKU"])
                        _row_key = f"{_manual_key_prefix}|{_pilot_cat}|{_sku}"
                        if _row_key in _saved_plan:
                            _skipped.append(_sku)
                            continue  # Protect existing manually entered decisions.
                        _row = _pilot_out[_pilot_out["SKU"].astype(str).eq(_sku)]
                        if _row.empty:
                            continue
                        _saved_plan[_row_key] = {
                            "Apply": True, "Scenario Type": "Promotion" if float(_item["Price Change %"]) < 0 else "Price Increase",
                            "Scenario Selling Price €": float(_row.iloc[0]["Recommended Price €"]),
                            "Price Change %": 0.0,
                            "Units Input Mode": "Manual Units",
                            "Scenario Units": float(_item["Forecast Units"]),
                            "Target Net Sales €": 0.0, "Unit Change %": 0.0,
                            "Supplier Cost Discount %": 0.0,
                            "Funding Type": "None", "Funding Value": 0.0,
                        }
                        _added += 1
                    st.session_state["promo_v5940_transfer_feedback"] = (
                        f"Transferred {_added} repriced SKU(s) to Manual Promotion without supplier funding. "
                        + (f"Kept existing manual values for: {', '.join(_skipped)}." if _skipped else "")
                    )
                    st.session_state["cms_v5936_manual_editor_revision"] = (
                        st.session_state.get("cms_v5936_manual_editor_revision", 0) + 1
                    )
                    st.rerun()
                _transfer_feedback = st.session_state.pop("promo_v5940_transfer_feedback", "")
                if _transfer_feedback:
                    st.success(_transfer_feedback)
                    st.caption("Switch to Manual Promotion to review or change the transferred plan. No supplier funding has been booked.")
            else:
                st.info("No price or funding candidates are needed, or the current planning inputs are insufficient.")
            st.info(
                "Demand priority: historical SKU fit → quality-gated category peer estimate → labelled -1.50 assumption (or your chosen fallback). "
                "Category peer estimates borrow only from reliably fitted SKU models; they are NOT SKU-specific proof or guaranteed promo uplift. "
                "Future new stores use a manually entered count and productivity. "
                "The proposed plan is independent from active Manual Promotion scenarios; it does not automatically replace them."
            )

    st.markdown("---")
    st.caption(
        "V5.9.42 Promo: transparent target constraints and margin diagnosis; proposed prices and conditional supplier funding stay separate "
        "from price-only forecast margin. Existing modules and manual promotions are preserved."
    )
    st.stop()



# V5.9.48 — Commercial Intelligence shared scope with independent section overrides.
def ci_scope_label(scope):
    return (f"{scope['store']} · {scope['category']} · "
            f"{', '.join(scope['brands']) if scope['brands'] else 'All Brands'} · "
            f"{', '.join(scope['skus']) if scope['skus'] else 'All SKUs'}")


def ci_forecast_source_health(history, current_raw, scope):
    """Non-invasive audit of uploaded weekly history for a selected forecast scope.

    Does not substitute, impute or silently deduplicate user inputs.  Duplicate
    Store/Category/SKU/Week records are counted so users can investigate
    double-uploaded weekly files before trusting backtest accuracy.
    """
    result={"rows":0,"weeks":0,"skus":0,"duplicates":0,"files":0,"latest":None,
            "source_files":[],"invalid_dates":0}
    if history is None or history.empty or current_raw is None or current_raw.empty:
        return result
    keys=["Store","Category","SKU"]
    if not all(c in history.columns and c in current_raw.columns for c in keys):
        return result
    current=ci_scope_filter(current_raw,scope)
    if current is None or current.empty:
        return result
    allowed=current[keys].drop_duplicates().copy()
    h=history.copy()
    for c in keys:
        allowed[c]=allowed[c].astype(str)
        h[c]=h[c].astype(str)
    h=h.merge(allowed,on=keys,how="inner")
    result["rows"]=len(h)
    result["skus"]=len(h[keys].drop_duplicates())
    if h.empty:
        return result
    if "Source_File" in h.columns:
        result["source_files"]=sorted(h["Source_File"].dropna().astype(str).unique().tolist())
        result["files"]=len(result["source_files"])
    if "Week_Start" in h.columns:
        dates=pd.to_datetime(h["Week_Start"],errors="coerce")
    elif "Year" in h.columns and "Week" in h.columns:
        # Historical Year+Week source formats may be parsed downstream.
        dates=pd.to_datetime(h["Year"].astype(str)+"-W"+h["Week"].astype(str).str.zfill(2)+"-1",
                             format="%G-W%V-%u",errors="coerce")
    else:
        return result
    result["invalid_dates"]=int(dates.isna().sum())
    valid=h.loc[dates.notna()].copy()
    valid["_scope_week"]=dates[dates.notna()].dt.normalize().to_numpy()
    result["weeks"]=int(valid["_scope_week"].nunique())
    result["duplicates"]=int(valid.duplicated(keys+["_scope_week"],keep="first").sum())
    result["latest"]=pd.Timestamp(valid["_scope_week"].max()) if not valid.empty else None
    return result


def ci_scope_controls(source, key, preferred_store="All Stores", preferred_category="All Categories"):
    """Draw scope controls; brand/SKU options follow the selected Store/Category."""
    stores=["All Stores"]+sorted(source["Store"].dropna().astype(str).unique().tolist())
    cats=["All Categories"]+sorted(source["Category"].dropna().astype(str).unique().tolist())
    _a,_b=st.columns(2)
    with _a:
        _store=st.selectbox("Store Scope",stores,
            index=stores.index(preferred_store) if preferred_store in stores else 0,
            key=f"ci_v5948_{key}_store")
    with _b:
        _cat=st.selectbox("Category Scope",cats,
            index=cats.index(preferred_category) if preferred_category in cats else 0,
            key=f"ci_v5948_{key}_category")
    _allowed=ci_scope_filter(source,{"store":_store,"category":_cat,"brands":(),"skus":()})
    _c,_d=st.columns(2)
    with _c:
        _brands=st.multiselect("Brand filter (empty = all)",
            sorted(_allowed["Brand"].fillna("").astype(str).unique().tolist()),
            key=f"ci_v5948_{key}_brands_{_store}_{_cat}")
    _brand_allowed=_allowed[_allowed["Brand"].astype(str).isin(_brands)] if _brands else _allowed
    with _d:
        _skus=st.multiselect("SKU filter (empty = all)",
            sorted(_brand_allowed["SKU"].fillna("").astype(str).unique().tolist()),
            key=f"ci_v5948_{key}_skus_{_store}_{_cat}_{'_'.join(_brands)}")
    return {"store":_store,"category":_cat,"brands":tuple(_brands),"skus":tuple(_skus)}


def ci_section_scope(source, section_key, global_scope):
    """The main scope is default. Independent selections affect this section alone."""
    with st.expander("Scope · use Global Scope or customize this section", expanded=False):
        independent=st.checkbox("Independent Scope",value=False,key=f"ci_v5948_{section_key}_independent")
        if independent:
            local=ci_scope_controls(source,section_key,global_scope["store"],global_scope["category"])
        else:
            local=global_scope
            st.caption("Following Global Scope. Enable Independent Scope to compare a different selection.")
    st.caption(("Independent" if independent else "Global")+" scope → "+ci_scope_label(local))
    return local


def ci_scoped_forecast(history, raw_data, scope):
    sm, models, future, hist = _build_scope_forecast(
        history, raw_data, scope["store"], scope["category"],
        horizon_weeks=13, backtest_weeks=8)
    if sm is None or sm.empty:
        return (pd.DataFrame(),)*4
    active=ci_scope_filter(sm,scope)[["Store","Category","SKU"]].drop_duplicates()
    def restrict(frame):
        if frame is None or frame.empty: return pd.DataFrame()
        return frame.merge(active, on=["Store","Category","SKU"],how="inner")
    return restrict(sm),restrict(models),restrict(future),restrict(hist)


def ci_aggregate_forward_scope(summary, future, hist):
    """Build a Category-SKU multi-store outlook without mixing categories.

    Compute the comparable windows per Store-SKU FIRST, then aggregate valid
    comparisons. No partial/missing store windows may become invented growth.
    """
    if any(x is None or x.empty for x in (summary,future,hist)):
        return pd.DataFrame(),pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    return summary,future,hist,summary.drop_duplicates(["Category","SKU"])[["Category","SKU","Product","Brand"]]


def ci_scoped_forward_outlook(summary, future, hist, horizons=(2,4,6,8,13)):
    """Compare each store first; roll up counts and movements by Category+SKU."""
    if any(x is None or x.empty for x in (summary,future,hist)):
        return pd.DataFrame()
    parts=[]
    for (store, cat), ss in summary.groupby(["Store","Category"],sort=True):
        ff=future[future["Store"].astype(str).eq(str(store)) &
                  future["Category"].astype(str).eq(str(cat))]
        hh=hist[hist["Store"].astype(str).eq(str(store)) &
                hist["Category"].astype(str).eq(str(cat))]
        part=ci_build_forward_growth_outlook(ss,ff,hh,horizons=horizons)
        if part.empty:continue
        part["Store"]=store;part["Category"]=cat
        parts.append(part)
    if not parts:return pd.DataFrame()
    data=pd.concat(parts,ignore_index=True)
    res=[]
    for (cat,sku), group in data.groupby(["Category","SKU"],sort=True):
        models=group["Forecast_Method"].dropna().astype(str).unique()
        row={"Category":cat,"SKU":sku,
             "Forecast_Method":models[0] if len(models)==1 else "Mixed store models",
             "Forecast_Accuracy":pd.to_numeric(group["Forecast_Accuracy"],errors="coerce").mean(),
             "History_Weeks":pd.to_numeric(group["History_Weeks"],errors="coerce").min()}
        for n in horizons:
            tag=f"{int(n)}W"
            inputs=[f"Past_{tag}_Actual_Units",f"Past_{tag}_Corrected_Demand",
                    f"Next_{tag}_Forecast_Units"]
            for c in inputs:
                values=pd.to_numeric(group[c],errors="coerce")
                row[c]=float(values.sum()) if values.notna().all() else np.nan
            base=row[inputs[1]];nxt=row[inputs[2]]
            if pd.notna(base) and pd.notna(nxt):
                delta=nxt-base
                pct=delta/base if base>0 else np.nan
                direction=("New demand (no base)" if base<=0 and nxt>0 else
                           "No comparable base" if not np.isfinite(pct) else
                           "Growing" if pct>=.02 else "Declining" if pct<=-.02 else "Stable")
            else:
                delta=np.nan;pct=np.nan;direction="Insufficient history"
            row[f"Change_{tag}_Units"]=delta
            row[f"Change_{tag}_Pct"]=pct
            row[f"Direction_{tag}"]=direction
        res.append(row)
    return pd.DataFrame(res)


# =========================================================
# EXECUTIVE KPI DASHBOARD — V5.9.49
# Pure transformations; uses the same SKU × Store forecast and forecast-
# inventory bridge functions as Commercial Intelligence. All ratios are
# recomputed from summed EX-VAT sales and gross-profit euros.
# =========================================================
def kpi_forecast_financials(summary, future, current_scope):
    """One row per store/category/SKU for the NEXT forecast week.

    Forecast units come from Forecast Foundation P50/P80/P95; prices and costs
    from the current EX-VAT snapshot. No speculative supplier funding assumed.
    """
    keys=["Store","Category","SKU"]
    required=["Forecast_P50","Forecast_P80","Forecast_P95"]
    if summary is None or summary.empty or future is None or future.empty or current_scope is None or current_scope.empty:
        return pd.DataFrame()
    f=future.copy()
    if not all(c in f.columns for c in keys+["Week_Start"]+required):
        return pd.DataFrame()
    f["Week_Start"]=pd.to_datetime(f["Week_Start"],errors="coerce")
    f=f.dropna(subset=["Week_Start"]).sort_values("Week_Start")
    f=f.drop_duplicates(keys,keep="first")[keys+required].copy()
    master=current_scope.copy().drop_duplicates(keys,keep="last")
    for c in ("Unit_Price","Unit_Cost","Weekly_Units"):
        fallback=(0.0 if c=="Weekly_Units" else np.nan)
        master[c]=pd.to_numeric(master.get(c,pd.Series(fallback,index=master.index)),errors="coerce")
    # Reuse source names; merge from the current snapshot only.
    for c in keys: f[c]=f[c].astype(str);master[c]=master[c].astype(str)
    meta=master[[c for c in keys+["Product","Brand","Unit_Price","Unit_Cost","Weekly_Units"] if c in master]].copy()
    out=f.merge(meta,on=keys,how="inner",validate="one_to_one")
    for c in required: out[c]=pd.to_numeric(out[c],errors="coerce")
    # If financial inputs are absent, keep NA rather than inventing € values.
    out["Expected_Net_Sales_P50_EUR"]=out["Forecast_P50"]*out["Unit_Price"]
    out["Expected_Gross_Profit_P50_EUR"]=out["Forecast_P50"]*(out["Unit_Price"]-out["Unit_Cost"])
    out["Expected_Gross_Profit_P80_EUR"]=out["Forecast_P80"]*(out["Unit_Price"]-out["Unit_Cost"])
    out["Gross_Margin_P50_Pct"]=np.where(out["Expected_Net_Sales_P50_EUR"]>0,
        out["Expected_Gross_Profit_P50_EUR"]/out["Expected_Net_Sales_P50_EUR"],np.nan)
    out["Current_Weekly_Sales_EUR"]=out["Weekly_Units"]*out["Unit_Price"]
    out["Current_Weekly_GP_EUR"]=out["Weekly_Units"]*(out["Unit_Price"]-out["Unit_Cost"])
    return out


def kpi_inventory_scope(current_scope, history, inventory_level, service_pct, safety_method,
                         min_weeks, target_weeks, max_weeks, use_inbound, protect_oos):
    """Roll up the existing Forecast -> Inventory Bridge without using legacy order logic."""
    if current_scope is None or current_scope.empty:return pd.DataFrame()
    parts=[]
    for (store,cat), group in current_scope.groupby(["Store","Category"],sort=True):
        result=_build_forecast_inventory_bridge(group,history,str(store),str(cat),inventory_level,
             service_pct,safety_method,min_weeks,target_weeks,max_weeks,
             use_inbound=use_inbound,protect_oos_flag=protect_oos)
        if result is not None and not result.empty:
            z=result.copy();z.insert(0,"Store",str(store));z.insert(1,"Category",str(cat));parts.append(z)
    return pd.concat(parts,ignore_index=True,sort=False) if parts else pd.DataFrame()


def kpi_stock_by_store(bridge):
    if bridge is None or bridge.empty:return pd.DataFrame()
    f=bridge.copy()
    f["Needs_Order"]=f["Forecast_Recommended_Order_Qty"].fillna(0).gt(0)
    f["OOS_Risk"]=f["Forecast_Supply_Action"].astype(str).eq("Urgent — OOS Before ETA")
    f["Stock_Gap"]=pd.to_numeric(f["Forecast_Stock_Gap_to_Target"],errors="coerce").fillna(0)
    return f.groupby("Store",as_index=False).agg(
        Store_SKUs=("SKU","size"), Forecast_Ready=("Forecast_Available","sum"),
        Stores_Needing_Order_SKUs=("Needs_Order","sum"), OOS_Risk_Store_SKUs=("OOS_Risk","sum"),
        Stock_Gap_Units=("Stock_Gap","sum"),
        Recommended_Order_Units=("Forecast_Recommended_Order_Qty","sum"),
    )


def kpi_excel_workbook(sheets):
    """Download one multi-sheet .xlsx, with real numeric Excel columns."""
    output=BytesIO()
    with pd.ExcelWriter(output,engine="xlsxwriter",
                        engine_kwargs={"options":{"strings_to_formulas":False}}) as writer:
        workbook=writer.book
        header=workbook.add_format({"bold":True,"font_color":"#FFFFFF","bg_color":"#1F4E78"})
        used=set()
        for name,frame in sheets.items():
            if frame is None or frame.empty: continue
            sheet=str(name)[:31]
            if sheet in used:raise ValueError("Duplicate Excel sheet name: "+sheet)
            used.add(sheet)
            data=frame.copy()
            # Excel doesn't support tz-aware timestamps.
            for c in data.select_dtypes(include=["datetimetz"]).columns:
                data[c]=data[c].dt.tz_localize(None)
            data.to_excel(writer,sheet_name=sheet,index=False)
            ws=writer.sheets[sheet]
            ws.set_row(0,None,header)
            ws.freeze_panes(1,0)
            if len(data.columns):
                ws.autofilter(0,0,len(data),len(data.columns)-1)
            for i,c in enumerate(data.columns):
                sample=data[c].dropna().head(70).astype(str)
                maxlen=max([len(str(c))]+[len(x) for x in sample])
                ws.set_column(i,i,min(max(12,maxlen+2),35))
        if not used:
            pd.DataFrame({"Status":["No data for the selected scope"]}).to_excel(writer,sheet_name="Information",index=False)
    return output.getvalue()


def kpi_report_rows(scope_name, snapshot, trends, forecast_fin, forecast_summary, bridge,
                    accuracy_metrics):
    """Workbook KPI rows are sourced from exactly the dashboard values."""
    rows=[]
    def add(group,label,value,unit="",source=""):
        rows.append({"Section":group,"KPI":label,"Value":value,"Unit":unit,
                     "Scope":scope_name,"Basis":source})
    for label,c,unit in (("Actual Sales","Sales","EUR"),("Actual Units","Units","units"),
                         ("Actual Gross Profit","Gross_Margin","EUR"),("Actual Gross Margin","Margin_Pct","ratio")):
        add("Actual",label,snapshot.get(c,np.nan),unit,"Historical weekly sales · EX VAT")
    for prefix in ("WoW","MoM","YoY"):
        for name,col in (("Sales","Sales"),("Units","Units"),("Gross Profit","Gross_Margin")):
            value=snapshot.get(f"YoY_{col}",np.nan) if prefix=="YoY" else trends.get(f"{prefix}_{col}",np.nan)
            add("Growth",f"{prefix} {name} Growth",value,"ratio","Observed comparison")
    if forecast_fin is not None and not forecast_fin.empty:
        fc=forecast_fin
        sales=float(fc["Expected_Net_Sales_P50_EUR"].sum(min_count=1))
        gp=float(fc["Expected_Gross_Profit_P50_EUR"].sum(min_count=1))
        p50=float(fc["Forecast_P50"].sum(min_count=1))
        p80=float(fc["Forecast_P80"].sum(min_count=1))
        add("Forecast","Next Week P50 Units",p50,"units","Forecast Foundation")
        add("Forecast","Next Week P80 Units",p80,"units","Forecast Foundation")
        add("Forecast","Expected Weekly Net Sales",sales,"EUR","P50 × ex-VAT unit selling price")
        add("Forecast","Expected Weekly Gross Profit",gp,"EUR","P50 × (ex-VAT selling price - cost)")
        add("Forecast","Expected Gross Margin %",gp/sales if sales>0 else np.nan,"ratio","GP / net sales; no assumed funding")
        add("Forecast","Forecast Store-SKUs",len(fc),"store-SKUs","Forecast Foundation coverage")
    if forecast_summary is not None and not forecast_summary.empty:
        add("Forecast","Forecast Ready Store-SKUs",len(forecast_summary),"store-SKUs","SKU/store foundation")
    for name,key in (("WAPE","WAPE"),("Forecast Accuracy","Accuracy"),("Forecast Bias","Bias")):
        add("Forecast",name,accuracy_metrics.get(key,np.nan),"ratio","Aggregate one-step backtest")
    if bridge is not None and not bridge.empty:
        needs=bridge["Forecast_Recommended_Order_Qty"].fillna(0).gt(0)
        oos=bridge["Forecast_Supply_Action"].eq("Urgent — OOS Before ETA")
        add("Inventory","Forecast Ready Store-SKUs",int(bridge["Forecast_Available"].sum()),"store-SKUs","Forecast Inventory Bridge")
        add("Inventory","Forecast Stock Gap",float(bridge["Forecast_Stock_Gap_to_Target"].sum()),"units","Sum of store-SKU gaps")
        add("Inventory","Forecast Recommended Order",float(bridge["Forecast_Recommended_Order_Qty"].sum()),"units","Sum of store-SKU recommendations")
        add("Inventory","Stores Needing Order",int(bridge.loc[needs,"Store"].nunique()),"stores","Distinct stores, not SKU count")
        add("Inventory","Store-SKUs Needing Order",int(needs.sum()),"store-SKUs","Forecast Inventory Bridge")
        add("Inventory","Stores with OOS Risk",int(bridge.loc[oos,"Store"].nunique()),"stores","Distinct stores before ETA")
        add("Inventory","OOS Risk Store-SKUs",int(oos.sum()),"store-SKUs","Forecast Inventory Bridge")
    return pd.DataFrame(rows)


# =========================================================
# KPI FORECAST VISUALS — V5.9.50
# Show observed weekly demand BEFORE the forecast, and a genuinely comparable
# past-vs-next horizon. Do not fabricate a trend when base models are flat.
# =========================================================
def kpi_forecast_trend_frames(history_frame, future_frame, history_weeks=26, forecast_weeks=13):
    """Return scoped weekly past and future series, without a new forecast model.

    Group by *weekly dates* over the already store/category/SKU-scoped
    Forecast Foundation records.  No 0-filled missing weeks or fake slopes.
    Return a coverage warning if the underlying models have different dates.
    """
    need_hist={"Week_Start","Actual_Units","Corrected_Demand"}
    need_future={"Week_Start","Forecast_P50","Forecast_P80","Forecast_P95"}
    if (history_frame is None or future_frame is None or history_frame.empty or future_frame.empty
        or not need_hist.issubset(history_frame.columns) or not need_future.issubset(future_frame.columns)):
        return pd.DataFrame(),pd.DataFrame(),{"issue":"Historical/forecast weekly series missing"}
    h=history_frame.copy()
    f=future_frame.copy()
    h["Week_Start"]=pd.to_datetime(h["Week_Start"],errors="coerce")
    f["Week_Start"]=pd.to_datetime(f["Week_Start"],errors="coerce")
    for col in ["Actual_Units","Corrected_Demand"]:
        h[col]=pd.to_numeric(h[col],errors="coerce")
    for col in ["Forecast_P50","Forecast_P80","Forecast_P95"]:
        f[col]=pd.to_numeric(f[col],errors="coerce")
    h=h.dropna(subset=["Week_Start","Actual_Units","Corrected_Demand"])
    f=f.dropna(subset=["Week_Start","Forecast_P50","Forecast_P80","Forecast_P95"])
    if h.empty or f.empty:
        return pd.DataFrame(),pd.DataFrame(),{"issue":"No valid dated actual/forecast records"}
    historic=(h.groupby("Week_Start",as_index=False)
              .agg(Actual_Units=("Actual_Units","sum"),
                   Corrected_Demand=("Corrected_Demand","sum"),
                   History_Rows=("Actual_Units","size"))
              .sort_values("Week_Start"))
    projected=(f.groupby("Week_Start",as_index=False)
               .agg(Forecast_P50=("Forecast_P50","sum"),
                    Forecast_P80=("Forecast_P80","sum"),
                    Forecast_P95=("Forecast_P95","sum"),
                    Forecast_Rows=("Forecast_P50","size"))
               .sort_values("Week_Start"))
    cutoff=historic["Week_Start"].max()
    projected=projected[projected["Week_Start"]>cutoff].head(int(forecast_weeks)).copy()
    historic=historic.tail(int(history_weeks)).copy()
    if projected.empty:
        return historic,projected,{"issue":"No forecast dates after the last actual week"}
    # Do not silently imply full-network weekly coverage when data is missing.
    last_hist_rows=int(historic["History_Rows"].iloc[-1]);future_rows=int(projected["Forecast_Rows"].max())
    return historic,projected,{
        "issue":"",
        "last_actual_date":cutoff,
        "historic_complete":bool((historic["History_Rows"]==last_hist_rows).all()),
        "future_complete":bool((projected["Forecast_Rows"]==future_rows).all()),
        "historical_rows_last_week":last_hist_rows,
        "forecast_rows":future_rows,
        "weeks_past":len(historic),
        "weeks_future":len(projected),
        "flat_p50":bool(len(projected)>1 and projected["Forecast_P50"].max()-projected["Forecast_P50"].min()<1e-8),
    }


def kpi_forecast_horizon_comparison(summary, future, history, horizons=(2,4,6,8,13)):
    """Past N-week OOS-corrected demand vs next N-week P50 (same store-SKUs).

    Reuse the validated Commercial Intelligence forward outlook.  Missing
    complete windows never turn into 0 demand, and aggregates are computed
    from units, not an average of per-SKU percentage changes.
    """
    cols=["Weeks","Past_Demand_Units","Next_P50_Units","Change_Units",
          "Change_Pct","Comparable_Category_SKUs","Total_Category_SKUs"]
    if any(x is None or x.empty for x in (summary,future,history)):
        return pd.DataFrame(columns=cols)
    outlook=ci_scoped_forward_outlook(summary,future,history,horizons=horizons)
    if outlook.empty:
        return pd.DataFrame(columns=cols)
    rows=[]
    for n in horizons:
        t=f"{int(n)}W"
        p=pd.to_numeric(outlook[f"Past_{t}_Corrected_Demand"],errors="coerce")
        nxt=pd.to_numeric(outlook[f"Next_{t}_Forecast_Units"],errors="coerce")
        valid=p.notna() & nxt.notna()
        past=float(p.loc[valid].sum()) if valid.any() else np.nan
        future_units=float(nxt.loc[valid].sum()) if valid.any() else np.nan
        diff=future_units-past if valid.any() else np.nan
        growth=diff/past if valid.any() and past>0 else np.nan
        rows.append({"Weeks":int(n),"Past_Demand_Units":past,"Next_P50_Units":future_units,
                     "Change_Units":diff,"Change_Pct":growth,
                     "Comparable_Category_SKUs":int(valid.sum()),
                     "Total_Category_SKUs":len(outlook)})
    return pd.DataFrame(rows,columns=cols)


def kpi_plot_past_and_forecast(history, future, info):
    """Clean, interactive forecast chart backed by the ORIGINAL forecast values.

    Returns a Plotly figure when Plotly is available; otherwise an improved
    Matplotlib figure so the application still starts on minimal installations.
    Never smooth or synthesize an uptrend to improve the appearance.
    """
    import matplotlib.dates as mdates
    import matplotlib.ticker as mticker
    h = history.sort_values("Week_Start")
    f = future.sort_values("Week_Start")
    has_oos = bool((h["Corrected_Demand"] - h["Actual_Units"]).abs().max() > 1e-8)
    try:
        import plotly.graph_objects as go
    except ImportError:
        go = None

    if go is not None:
        fig = go.Figure()
        first_f = pd.Timestamp(f["Week_Start"].iloc[0])
        last_f = pd.Timestamp(f["Week_Start"].iloc[-1])
        last_h = pd.Timestamp(h["Week_Start"].iloc[-1])
        # Very light forecast-region tint: backgrounds and bands do not pretend
        # that P80/P95 are statistically calibrated confidence intervals.
        fig.add_shape(type="rect", xref="x", yref="paper",
                      x0=first_f - pd.Timedelta(days=3.5),
                      x1=last_f + pd.Timedelta(days=3.5), y0=0, y1=1,
                      line_width=0, layer="below", fillcolor="rgba(13,148,136,0.035)")
        fig.add_shape(type="line", xref="x", yref="paper",
                      x0=last_h + pd.Timedelta(days=3.5),
                      x1=last_h + pd.Timedelta(days=3.5),y0=0,y1=1,
                      line=dict(color="rgba(100,116,139,0.58)",width=1.5,dash="dot"))

        actual_color="#2563EB"
        demand_color="#D97706"
        fc_color="#0F766E"
        fig.add_trace(go.Scatter(
            x=h["Week_Start"],y=h["Actual_Units"], mode="lines",
            name="Actual sales",legendgroup="actual",
            line=dict(color=actual_color,width=3),
            hovertemplate="Actual sales: <b>%{y:,.0f} units</b><extra></extra>"))
        if has_oos:
            fig.add_trace(go.Scatter(
                x=h["Week_Start"],y=h["Corrected_Demand"],mode="lines",
                name="OOS-adjusted demand",legendgroup="adjusted",
                line=dict(color=demand_color,width=2,dash="dot"),opacity=.78,
                hovertemplate="Adjusted demand: <b>%{y:,.0f} units</b><extra></extra>"))

        # Plotly tonexty fills only between the adjacent two numerical series.
        # Both bounds are true forecast values; lower-bound lines are hidden.
        fig.add_trace(go.Scatter(x=f["Week_Start"],y=f["Forecast_P50"],
                        mode="lines",line=dict(width=0),
                        showlegend=False,hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f["Week_Start"],y=f["Forecast_P95"],
                        mode="lines",line=dict(width=0),
                        fill="tonexty",fillcolor="rgba(15,118,110,0.10)",
                        name="P50–P95 risk range",
                        hovertemplate="P95 risk level: <b>%{y:,.0f} units</b><extra></extra>"))
        fig.add_trace(go.Scatter(x=f["Week_Start"],y=f["Forecast_P50"],
                        mode="lines",line=dict(width=0),
                        showlegend=False,hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f["Week_Start"],y=f["Forecast_P80"],
                        mode="lines",line=dict(width=0),
                        fill="tonexty",fillcolor="rgba(15,118,110,0.17)",
                        name="P50–P80 risk range",
                        hovertemplate="P80 risk level: <b>%{y:,.0f} units</b><extra></extra>"))
        fig.add_trace(go.Scatter(x=f["Week_Start"],y=f["Forecast_P50"],
                        mode="lines+markers",name="Forecast P50",
                        line=dict(color=fc_color,width=3),
                        marker=dict(color="#FFFFFF",line=dict(color=fc_color,width=2),size=7),
                        hovertemplate="Forecast P50: <b>%{y:,.0f} units</b><extra></extra>"))
        fig.add_annotation(x=first_f, y=1.035,xref="x",yref="paper",
                           text="FORECAST →",showarrow=False, xanchor="left",
                           font=dict(size=10,color=fc_color))
        fig.update_layout(
            template="plotly_white",height=395,
            margin=dict(l=8,r=22,t=68,b=22),
            paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, Segoe UI, Arial, sans-serif",size=12,color="#334155"),
            legend=dict(orientation="h",yanchor="bottom",y=1.13,
                        xanchor="left",x=0,font=dict(size=11),
                        bgcolor="rgba(255,255,255,0)"),
            hovermode="x unified",hoverlabel=dict(bgcolor="#ffffff",font_size=12),
            showlegend=True)
        fig.update_xaxes(showgrid=False,showline=False,zeroline=False,
                         ticks="",tickformat="%b %d",nticks=9,
                         tickfont=dict(color="#64748B",size=11),
                         hoverformat="%d %b %Y")
        fig.update_yaxes(title_text="Units / week",title_font=dict(size=11,color="#64748B"),
                         tickfont=dict(color="#64748B",size=11),
                         tickformat=",",gridcolor="rgba(148,163,184,0.16)",
                         showline=False,zeroline=False,ticks="")
        return fig

    # Offline fallback for an environment without Plotly.
    fig, ax = plt.subplots(figsize=(12, 3.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.plot(h["Week_Start"],h["Actual_Units"],label="Actual sales",color="#2563EB",lw=2.5)
    if has_oos:
        ax.plot(h["Week_Start"],h["Corrected_Demand"],label="OOS-adjusted demand",
                color="#D97706",lw=1.8,ls=":",alpha=.9)
    ax.axvspan(f["Week_Start"].iloc[0]-pd.Timedelta(days=3.5),
               f["Week_Start"].iloc[-1]+pd.Timedelta(days=3.5),
               facecolor="#F0FDFA",alpha=.65,zorder=0)
    ax.fill_between(f["Week_Start"],f["Forecast_P50"],f["Forecast_P95"],
                    color="#0F766E",alpha=.10,label="P50–P95 risk range")
    ax.fill_between(f["Week_Start"],f["Forecast_P50"],f["Forecast_P80"],
                    color="#0F766E",alpha=.17,label="P50–P80 risk range")
    ax.plot(f["Week_Start"],f["Forecast_P50"],color="#0F766E",lw=2.5,
            marker="o",markersize=4,label="Forecast P50",zorder=5)
    ax.axvline(pd.Timestamp(info["last_actual_date"])+pd.Timedelta(days=3.5),
               color="#94A3B8",lw=1,ls="--")
    ax.set_ylabel("Units / week",color="#64748B",fontsize=10)
    ax.tick_params(axis="both",colors="#64748B",labelsize=9,length=0,pad=8)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y",alpha=.16)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5,maxticks=9))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=3,fontsize=8,frameon=False)
    fig.tight_layout()
    return fig


# =========================================================
# COMMERCIAL INTELLIGENCE WORKSPACE — V5.8.1.1
# Planogram remains the default workspace. Commercial calculations live on a separate page.
# =========================================================
if workspace == "Commercial Intelligence":
    st.markdown("# Commercial Intelligence")
    if commercial_scope == "All Stores / Network":
        # V5.9.49: Executive Dashboard; Commercial Intelligence below is the
        # drill-down. This overview shares its price/cost, demand and order
        # calculation engines with those drill-down sections.
        st.markdown("## Executive KPI Dashboard")
        st.caption("Actual Performance (observed) + Forward KPIs (forecast). "
                   "Detailed SKU-level model, availability and action diagnostics remain in "
                   "Commercial Intelligence → Selected Store / Global Scope.")
        _kpi_stores=["All Stores"]+sorted(raw["Store"].dropna().astype(str).unique().tolist())
        _kpi_cats=["All Categories"]+sorted(raw["Category"].dropna().astype(str).unique().tolist())
        _ks1,_ks2=st.columns(2)
        with _ks1:
            _kpi_store=st.selectbox("Dashboard Store Scope",_kpi_stores,index=0,key="kpi_v5949_store")
        with _ks2:
            _kpi_cat=st.selectbox("Dashboard Category",_kpi_cats,
                index=_kpi_cats.index(str(category)) if str(category) in _kpi_cats else 0,
                key="kpi_v5949_category")
        _kpi_sku_basis=raw.copy()
        if _kpi_store!="All Stores":
            _kpi_sku_basis=_kpi_sku_basis[_kpi_sku_basis["Store"].astype(str).eq(str(_kpi_store))]
        if _kpi_cat!="All Categories":
            _kpi_sku_basis=_kpi_sku_basis[_kpi_sku_basis["Category"].astype(str).eq(str(_kpi_cat))]
        _kpi_sku_choices=sorted(_kpi_sku_basis["SKU"].dropna().astype(str).unique().tolist())
        _kpi_skus=st.multiselect(
            "Dashboard SKUs (empty = all in selected Store / Category)",
            _kpi_sku_choices, key=f"kpi_v5969_skus_{_kpi_store}_{_kpi_cat}")
        _kpi_scope={"store":_kpi_store,"category":_kpi_cat,"brands":(),"skus":tuple(_kpi_skus)}
        _kpi_label=ci_scope_label(_kpi_scope)
        _kpi_current=ci_scope_filter(raw,_kpi_scope).copy()
        if _kpi_current.empty:
            st.warning("No Store × Category SKU data for this dashboard selection.")
            st.stop()
        _kpi_weekly=_prepare_category_weekly_history(history_raw,_kpi_cat,_kpi_store,_kpi_skus)
        _kpi_source_health=ci_forecast_source_health(history_raw,raw,_kpi_scope)
        with st.expander("Historical Data QA — duplicate weeks and coverage (read-only)",expanded=False):
            _hist1,_hist2,_hist3,_hist4=st.columns(4)
            _hist1.metric("Distinct Weeks",_kpi_source_health["weeks"])
            _hist2.metric("Store-SKU duplicate weeks",_kpi_source_health["duplicates"])
            _hist3.metric("Invalid Dates",_kpi_source_health["invalid_dates"])
            _hist4.metric("Files with evidence",_kpi_source_health["files"])
            st.caption("104 / 156 weeks are checked against uploaded data; a fixed week count is never assumed. "
                       "This read-only audit does not silently overwrite transactions.")
            if _kpi_source_health["duplicates"]:
                st.error("Overlapping weekly Store × Category × SKU records detected. "
                         "Resolve duplicate uploads before treating growth and forecast accuracy as reliable.")
            elif _kpi_source_health["weeks"] < 52:
                st.warning("Fewer than 52 distinct weeks in this scope; YoY signals may be unavailable.")
            else:
                st.success("No duplicated Store × Category × SKU weeks detected in this scope.")
            if _kpi_source_health["source_files"]:
                st.caption("History sources: "+", ".join(_kpi_source_health["source_files"][:12]))
        _kpi_growth=_category_growth_metrics(_kpi_weekly)
        _kpi_year=_category_year_table(_kpi_weekly)
        _kpi_period=st.radio("Actual performance period",["1W","4W","13W","26W","52W","YTD"],
            index=1,horizontal=True,key="kpi_v5949_actual_period")
        _kpi_actual=_category_period_snapshot(_kpi_weekly,_kpi_period)

        _kpi_fc,_kpi_models,_kpi_future,_kpi_history=ci_scoped_forecast(history_raw,raw,_kpi_scope)
        _kpi_fin=kpi_forecast_financials(_kpi_fc,_kpi_future,_kpi_current)
        _kpi_backtest,_kpi_acc=_scope_forecast_backtest_series(_kpi_fc,_kpi_history)
        # Match the exact legacy-fallback input used by the Selected Store
        # Forecast Inventory Bridge, even when the dashboard scope is network-wide.
        _kpi_inv_base=ci_scoped_commercial_base(
            raw,df,store,category,history_raw,_kpi_scope,
            forecast_method,max(float(growth_cap_pct)/100.0,.01),
            float(trend_influence_pct)/100.0,
            use_wow_growth,use_multiweek_trend,use_yoy_growth)
        _kpi_bridge=kpi_inventory_scope(_kpi_inv_base,history_raw,inventory_forecast_level,
            service_level_target,safety_stock_method,
            planning_min_stock_weeks,planning_target_stock_weeks,planning_max_stock_weeks,
            use_inbound_planning,protect_from_oos)
        _kpi_stock_store=kpi_stock_by_store(_kpi_bridge)
        _kpi_scope_note=f"{_kpi_store} · {_kpi_cat}"
        _kpi_kpis=kpi_report_rows(_kpi_scope_note,_kpi_actual,_kpi_growth,
                                 _kpi_fin,_kpi_fc,_kpi_bridge,_kpi_acc)
        _kpi_signals=pd.DataFrame([{
            "Comparison":_period,
            "Sales_Growth":_kpi_actual.get("YoY_Sales",np.nan) if _period=="YoY" else _kpi_growth.get(f"{_period}_Sales",np.nan),
            "Units_Growth":_kpi_actual.get("YoY_Units",np.nan) if _period=="YoY" else _kpi_growth.get(f"{_period}_Units",np.nan),
            "Gross_Profit_Growth":_kpi_actual.get("YoY_Gross_Margin",np.nan) if _period=="YoY" else _kpi_growth.get(f"{_period}_Gross_Margin",np.nan),
        } for _period in ("WoW","MoM","YoY")])
        _kpi_meta=pd.DataFrame([{
            "Scope Store":_kpi_store,"Scope Category":_kpi_cat,
            "Scope SKUs":", ".join(_kpi_skus) if _kpi_skus else "All SKUs",
            "History Duplicate Keys":_kpi_source_health["duplicates"],
            "History Distinct Weeks":_kpi_source_health["weeks"],
            "Actual Window":_kpi_period,"Forecast Source":"Forecast Foundation / SKU × Store",
            "Inventory Source":"Forecast → Inventory Bridge",
            "Financial Basis":"EX VAT. GP = forecast units × (selling price - unit cost); no unconfirmed supplier funding",
            "Forecast Risk":"Backtest accuracy is not guaranteed future accuracy",
            "Available Store-SKUs":len(_kpi_current),
            "Forecast Ready Store-SKUs":len(_kpi_fin),
        }])
        _kpi_export={
            "KPI Summary":_kpi_kpis,
            "KPI Basis":_kpi_meta,
            "Actual Weekly History":_kpi_weekly,
            "Growth Signals":_kpi_signals,
            "Actual by Year":_kpi_year,
            "Forecast Financials":_kpi_fin,
            "Forward Weekly Forecast":_kpi_future,
            "Forecast Backtest":_kpi_backtest,
            "Inventory Store SKU":_kpi_bridge,
            "Stock by Store":_kpi_stock_store,
        }
        st.caption("Active dashboard scope → "+_kpi_label)
        st.download_button(
            "⬇ DOWNLOAD COMPLETE KPI DASHBOARD (.xlsx)",
            data=kpi_excel_workbook(_kpi_export),
            file_name=f"Planogram_KPI_{_kpi_store.replace(' ','_')}_{_kpi_cat.replace(' ','_')}_{_kpi_period}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="kpi_v5949_download_all",use_container_width=True)

        st.markdown("### Actual Performance — Sales / Units / Gross Profit / Margin")
        if _kpi_weekly.empty:
            st.warning("Upload weekly sales history to calculate observed WoW / MoM / YoY and actual performance.")
        else:
            _ac1,_ac2,_ac3,_ac4=st.columns(4)
            _ac1.metric(f"{_kpi_period} Net Sales €",f"€{_kpi_actual.get('Sales',0):,.0f}")
            _ac2.metric(f"{_kpi_period} Units",f"{_kpi_actual.get('Units',0):,.0f}")
            _ac3.metric(f"{_kpi_period} Gross Profit €",f"€{_kpi_actual.get('Gross_Margin',0):,.0f}")
            _am=_kpi_actual.get("Margin_Pct",np.nan)
            _ac4.metric("Gross Margin %",f"{_am:.2%}" if pd.notna(_am) else "—")
            st.markdown("#### Historical Growth — WoW / MoM / YoY")
            _gg1,_gg2,_gg3=st.columns(3)
            for _col,_row in zip((_gg1,_gg2,_gg3),_kpi_signals.itertuples(index=False)):
                with _col:
                    st.markdown("**"+_row.Comparison+"**")
                    for _label,_rate in (("Sales",_row.Sales_Growth),("Units",_row.Units_Growth),
                                          ("Gross Profit",_row.Gross_Profit_Growth)):
                        st.metric(_label,f"{_rate:+.1%}" if pd.notna(_rate) else "—")
            _act_dl=st.columns([1,1,2])
            with _act_dl[0]:
                st.download_button("⬇ Actual Performance (.xlsx)",
                   data=kpi_excel_workbook({"Actual Weekly History":_kpi_weekly,"Growth Signals":_kpi_signals,
                                             "Year Performance":_kpi_year}),
                   file_name=f"KPI_Actual_{_kpi_store}_{_kpi_cat}.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                   key="kpi_v5949_actual_export",use_container_width=True)
            if not _kpi_year.empty:
                with st.expander("Annual Actual Performance — historical comparison",expanded=False):
                    st.dataframe(_kpi_year,width="stretch",hide_index=True)
            _kpi_trend=st.radio("Historical trend metric",["Net Sales €","Units","Gross Profit €","Gross Margin %"],
                   horizontal=True,key="kpi_v5949_trend")
            _tm={"Net Sales €":"Sales","Units":"Units","Gross Profit €":"Gross_Margin","Gross Margin %":"Margin_Pct"}
            st.line_chart(_kpi_weekly.set_index("Week_Start")[[ _tm[_kpi_trend] ]],height=245)

        st.markdown("### Forward-Looking KPIs — Forecast Foundation")
        if _kpi_fin.empty:
            st.warning("There is no model-ready forecast for the chosen scope. Forward financial KPIs are not shown as actuals.")
        else:
            _exp_sales=float(_kpi_fin["Expected_Net_Sales_P50_EUR"].sum())
            _exp_gp=float(_kpi_fin["Expected_Gross_Profit_P50_EUR"].sum())
            _exp_rate=(_exp_gp/_exp_sales) if _exp_sales>0 else np.nan
            _unitp50=float(_kpi_fin["Forecast_P50"].sum())
            _unitp80=float(_kpi_fin["Forecast_P80"].sum())
            _f1,_f2,_f3,_f4=st.columns(4)
            _f1.metric("Expected Weekly Net Sales € · P50",f"€{_exp_sales:,.0f}")
            _f2.metric("Expected Weekly GP € · P50",f"€{_exp_gp:,.0f}")
            _f3.metric("Expected Gross Margin %",f"{_exp_rate:.2%}" if pd.notna(_exp_rate) else "—")
            _f4.metric("Next Week P50 Units",f"{_unitp50:,.0f}")
            _f5,_f6,_f7,_f8=st.columns(4)
            _f5.metric("Next Week P80 Units",f"{_unitp80:,.0f}")
            _f6.metric("Forecast-Ready Store-SKUs",f"{len(_kpi_fin):,}/{len(_kpi_current):,}")
            _fac=_kpi_acc.get("Accuracy",np.nan);_fbias=_kpi_acc.get("Bias",np.nan)
            _f7.metric("Backtest Forecast Accuracy",f"{_fac:.1%}" if pd.notna(_fac) else "—")
            _f8.metric("Backtest Direction / Bias",f"{_fbias:+.1%}" if pd.notna(_fbias) else "—")
            st.caption("P50 financial forecast uses EX-VAT SKU selling price and purchase cost. "
                       "Unconfirmed supplier funding is NOT counted. Forecast accuracy is historical one-step accuracy, "
                       "not a guarantee of 4/8/13-week accuracy.")
            st.download_button("⬇ Forward Forecast & Financials (.xlsx)",
                data=kpi_excel_workbook({"Forecast Financials":_kpi_fin,
                                          "Forward Weekly Forecast":_kpi_future,
                                          "Forecast Backtest":_kpi_backtest}),
                file_name=f"KPI_Forecast_{_kpi_store}_{_kpi_cat}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="kpi_v5949_forecast_export")
            if _kpi_future is not None and not _kpi_future.empty:
                st.markdown("#### What does the forecast mean? — Historical vs Future")
                _cv1,_cv2=st.columns(2)
                with _cv1:
                    _history_w=st.selectbox("Historical weeks on chart",[13,26,52],index=1,
                        key="kpi_v5950_history_window")
                with _cv2:
                    _forecast_w=st.selectbox("Future weeks on chart",[2,4,6,8,13],index=4,
                        key="kpi_v5950_forecast_window",
                        format_func=lambda n: "3 months (13 weeks)" if n==13 else f"Next {n} weeks")
                _past_chart,_future_chart,_chart_info=kpi_forecast_trend_frames(
                    _kpi_history,_kpi_future,history_weeks=_history_w,forecast_weeks=_forecast_w)
                if _chart_info.get("issue"):
                    st.warning("Unable to draw a comparable actual-to-forecast timeline: "+_chart_info["issue"])
                else:
                    _fig=kpi_plot_past_and_forecast(_past_chart,_future_chart,_chart_info)
                    if hasattr(_fig,"to_plotly_json"):
                        st.plotly_chart(_fig,use_container_width=True,
                            config={"displayModeBar":False,"responsive":True},
                            key="kpi_v5951_advanced_forecast_chart")
                    else:
                        st.pyplot(_fig,use_container_width=True)
                        plt.close(_fig)
                        st.caption("Interactive view requires Plotly: python -m pip install plotly")
                    if _chart_info.get("flat_p50"):
                        st.info("P50 is level across the selected future weeks. This is the REAL model output "
                                "(often Last Value / Moving Average), not a prediction that sales will grow every week. "
                                "The historical line and period comparison below show whether demand is above or below the preceding period.")
                    if not (_chart_info.get("historic_complete") and _chart_info.get("future_complete")):
                        st.warning("Some weekly dates contain fewer store-SKUs than others. "
                                   "Interpret network-level line changes cautiously; the growth table below requires comparable windows.")
                _horizon_tbl=kpi_forecast_horizon_comparison(_kpi_fc,_kpi_future,_kpi_history)
                if not _horizon_tbl.empty:
                    _match=_horizon_tbl[_horizon_tbl["Weeks"].eq(_forecast_w)]
                    if not _match.empty:
                        _r=_match.iloc[0]
                        _bc1,_bc2,_bc3=st.columns(3)
                        _bc1.metric(f"Past {_forecast_w}W · corrected demand",
                                    f"{_r['Past_Demand_Units']:,.0f}" if pd.notna(_r['Past_Demand_Units']) else "—")
                        _bc2.metric(f"Next {_forecast_w}W · forecast P50",
                                    f"{_r['Next_P50_Units']:,.0f}" if pd.notna(_r['Next_P50_Units']) else "—")
                        _bc3.metric("Expected demand change",
                                    f"{_r['Change_Pct']:+.1%}" if pd.notna(_r['Change_Pct']) else "—",
                                    delta=f"{_r['Change_Units']:+,.0f} units" if pd.notna(_r['Change_Units']) else None)
                        if int(_r["Comparable_Category_SKUs"])!=int(_r["Total_Category_SKUs"]):
                            st.warning(f"Only {int(_r['Comparable_Category_SKUs'])}/{int(_r['Total_Category_SKUs'])} "
                                       "category-SKUs have complete comparable past and future weeks for this horizon.")
                    st.caption("Comparable growth = (next N-week P50 units ÷ prior N-week OOS-corrected demand) − 1. "
                               "It is a comparison of two periods, not proof that the forecast itself slopes upward or downward.")
                    with st.expander("Compare all future horizons (2/4/6/8/13 weeks)",expanded=False):
                        _view=_horizon_tbl.copy()
                        _view["Change_Pct"]=_view["Change_Pct"]*100.0
                        st.dataframe(_view,hide_index=True,width="stretch",
                            column_config={"Change_Pct":st.column_config.NumberColumn("Change %",format="%.1f%%")})
                    st.download_button("⬇ Forecast Growth Outlook (.xlsx)",
                        data=kpi_excel_workbook({"Horizon Comparisons":_horizon_tbl,
                                                 "Past Weekly Units":_past_chart,
                                                 "Future Weekly Forecast":_future_chart}),
                        file_name=f"KPI_Growth_Outlook_{_kpi_store}_{_kpi_cat}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="kpi_v5950_growth_export")

        st.markdown("### Network Stock & Availability — Forecast Inventory Bridge")
        if _kpi_bridge.empty:
            st.warning("No inventory rows for the selected scope.")
        else:
            _needing=_kpi_bridge["Forecast_Recommended_Order_Qty"].fillna(0).gt(0)
            _risk=_kpi_bridge["Forecast_Supply_Action"].eq("Urgent — OOS Before ETA")
            _s1,_s2,_s3,_s4=st.columns(4)
            _s1.metric("Forecast Stock Gap",f"{_kpi_bridge['Forecast_Stock_Gap_to_Target'].sum():,.0f} units")
            _s2.metric("Recommended Order",f"{_kpi_bridge['Forecast_Recommended_Order_Qty'].sum():,.0f} units")
            _s3.metric("Stores Needing Order",f"{_kpi_bridge.loc[_needing,'Store'].nunique():,}")
            _s4.metric("Stores with OOS Risk",f"{_kpi_bridge.loc[_risk,'Store'].nunique():,}")
            st.caption(f"{int(_needing.sum())} store-SKUs need an order; {int(_risk.sum())} store-SKUs have OOS-before-ETA risk. "
                       "Store counts are DISTINCT stores. Target-stock gap alone does not automatically trigger an order.")
            if not bool(_needing.any()) and not bool(_risk.any()):
                st.info("No store-SKU requires an order or has OOS-before-ETA risk under the current "
                        "lead time, inbound and stock guardrails. A target-stock gap alone does not trigger an order. "
                        "Review the SKU-level evidence below before changing planning rules.")
            with st.expander("Store-SKU order & OOS evidence",expanded=bool(_needing.any() or _risk.any())):
                _order_cols=[c for c in ("Store","Category","SKU","Product","Forecast_Weekly_Demand",
                    "Forecast_Reorder_Point","Forecast_Target_Stock","Forecast_Stock_Gap_to_Target",
                    "Forecast_Recommended_Order_Qty","Forecast_Supply_Action") if c in _kpi_bridge.columns]
                st.dataframe(_kpi_bridge[_order_cols],hide_index=True,width="stretch")
            st.dataframe(_kpi_stock_store,width="stretch",hide_index=True)
            st.download_button("⬇ Inventory & Stock by Store (.xlsx)",
               data=kpi_excel_workbook({"Inventory Store SKU":_kpi_bridge,"Stock by Store":_kpi_stock_store}),
               file_name=f"KPI_Inventory_{_kpi_store}_{_kpi_cat}.xlsx",
               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
               key="kpi_v5949_inventory_export")
            # Separate transparent reconciliation: store rollup vs store-SKU rows.
            _order_reconcile=abs(float(_kpi_stock_store["Recommended_Order_Units"].sum())-
                                  float(_kpi_bridge["Forecast_Recommended_Order_Qty"].sum()))
            _stock_reconcile=abs(float(_kpi_stock_store["Stock_Gap_Units"].sum())-
                                  float(_kpi_bridge["Forecast_Stock_Gap_to_Target"].sum()))
            if max(_order_reconcile,_stock_reconcile)<=.02:
                st.success(f"Inventory aggregation PASS · Order and gap reconcile (max Δ {max(_order_reconcile,_stock_reconcile):.2f} units).")
            else:
                st.error("Inventory aggregation FAIL · The store and store-SKU totals do not reconcile.")
            if not bool(_kpi_bridge["Forecast_Available"].all()):
                st.warning("Some store-SKUs have no reliable forecast; Inventory Bridge used its labeled legacy weekly-demand fallback for them.")

        st.info("Dashboard = category/network KPIs and actual growth. For SKU-level forecast methods, commercial actions, "
                "inventory decisions and 2/4/6/8/13-week growth, switch Commercial Scope to Selected Store "
                "and use Commercial Intelligence's Global / Independent Scope controls.")
        st.stop()

    st.markdown("## Commercial Intelligence — Analysis Scope")
    st.caption("By default Commercial Intelligence follows the Store and Category selected in the sidebar. "
               "Forecast, Actions, Inventory and Growth all use that scope unless you explicitly override it. "
               "The Planogram and Promo workspaces are unaffected.")
    _ci_follow_sidebar=st.checkbox(
        "Follow sidebar Store and Category (recommended)", value=True,
        key="ci_v5966_follow_sidebar",
        help="On: changing Store/Category in the sidebar immediately refreshes Forecast Foundation and other Commercial Intelligence sections. Off: use your own Global Scope selections below.",
    )
    if _ci_follow_sidebar:
        _ci_global_scope={"store":str(store),"category":str(category),"brands":(),"skus":()}
    else:
        _ci_global_scope=ci_scope_controls(raw,"global",str(store),str(category))
        st.caption("Manual scope is independent of the sidebar. Turn on Follow sidebar to synchronize them again.")
    st.caption("Active Analysis Scope → "+ci_scope_label(_ci_global_scope))
    st.divider()
    st.caption(f"Legacy baseline / working-capital cards above the Forecast Foundation are from the sidebar selection ({store} · {category}); detailed sections below follow Global Scope.")
    st.markdown("### Data Readiness")
    _r1, _r2, _r3, _r4, _r5, _r6 = st.columns(6)
    _commercial_ready = all(c in df.columns for c in ["Weekly_Units", "Unit_Price", "Gross_Margin_Pct", "Unit_Cost"])
    _history_ready = bool((df["History_Coverage"] != "Missing").any())
    _inventory_ready = all(c in df.columns for c in ["Current_Stock_Units", "Safety_Stock_Units", "Lead_Time_Days"])
    _inbound_ready = bool(((df["On_Order_Qty"] > 0) & df["ETA_Date"].notna()).any())

    def _readiness_box(col, title, ready, detail_ok, detail_missing="Missing"):
        with col:
            if ready:
                st.success(f"**{title}**  \nReady  \n{detail_ok}")
            else:
                st.warning(f"**{title}**  \n{detail_missing}")

    _readiness_box(_r1, "Commercial Analysis", _commercial_ready, "Sales, price, margin data found")
    _readiness_box(_r2, "Historical Trend", _history_ready, "WoW / 4W / 8W / 13W / YoY available", "Not enough weekly history")
    _readiness_box(_r3, "Inventory Planning", _inventory_ready, "Stock, safety stock, lead time found")
    _readiness_box(_r4, "Inbound Planning", _inbound_ready, "On-order + ETA found", "No confirmed inbound")
    _readiness_box(_r5, "Physical Optimization", physical_data_available, "Width / depth / height found", "Missing physical dimensions")
    _readiness_box(_r6, "Strategic Score", strategic_data_available, "Strategic priority found", "Not available · neutral default")

    st.markdown("### Working Capital Snapshot")
    _wc1,_wc2,_wc3,_wc4 = st.columns(4)
    _wc1.metric("Inventory Value", f"€{inventory_value:,.0f}")
    _wc2.metric("Weighted Payment Term", f"{weighted_payment_term:.0f} days")
    _wc3.metric("Weighted Cash Gap", f"{weighted_cash_gap:+.0f} days")
    _wc4.metric("Cash-Pressure SKUs", f"{working_capital_pressure_skus} SKU")
    st.caption("Supplier-level working-capital detail is kept in the Supplier / JBP workspace; it is not repeated in Planogram.")

    # V5.8.6 Calculation Validation — independent reconciliation checks.
    st.markdown("### Calculation Validation")
    _tol = 0.02
    _rev_expected = pd.to_numeric(df["Weekly_Units"], errors="coerce").fillna(0) * pd.to_numeric(df["Unit_Price"], errors="coerce").fillna(0)
    _rev_diff = float((pd.to_numeric(df["Weekly_Revenue"], errors="coerce").fillna(0) - _rev_expected).abs().max())
    _margin_expected = pd.to_numeric(df["Weekly_Revenue"], errors="coerce").fillna(0) * pd.to_numeric(df["Gross_Margin_Pct"], errors="coerce").fillna(0)
    _margin_diff = float((pd.to_numeric(df["Weekly_Margin"], errors="coerce").fillna(0) - _margin_expected).abs().max())
    _rop_expected = pd.to_numeric(df["Lead_Time_Demand"], errors="coerce").fillna(0) + pd.to_numeric(df["Dynamic_Safety_Stock"], errors="coerce").fillna(0)
    _rop_diff = float((pd.to_numeric(df["Dynamic_Reorder_Point"], errors="coerce").fillna(0) - _rop_expected).abs().max())
    _proj_expected = np.where(
        (pd.to_numeric(df["On_Order_Qty"], errors="coerce").fillna(0) > 0) & df["ETA_Date"].notna() & bool(use_inbound_planning),
        pd.to_numeric(df["Current_Stock_Units"], errors="coerce").fillna(0) - pd.to_numeric(df["CI_Expected_Units_Until_ETA"], errors="coerce").fillna(0) + pd.to_numeric(df["On_Order_Qty"], errors="coerce").fillna(0),
        pd.to_numeric(df["Current_Stock_Units"], errors="coerce").fillna(0),
    )
    _proj_diff = float(np.nanmax(np.abs(pd.to_numeric(df["CI_Projected_Stock_After_ETA"], errors="coerce").fillna(0).to_numpy() - np.asarray(_proj_expected, dtype=float)))) if len(df) else 0.0
    _order_expected = np.where(
        pd.to_numeric(df["CI_Projected_Stock_After_ETA"], errors="coerce").fillna(0) <= pd.to_numeric(df["Dynamic_Reorder_Point"], errors="coerce").fillna(0),
        np.ceil(pd.to_numeric(df["Stock_Gap_to_Target"], errors="coerce").fillna(0)),
        0.0,
    )
    _order_diff = float(np.nanmax(np.abs(pd.to_numeric(df["Recommended_Order_Qty"], errors="coerce").fillna(0).to_numpy() - np.asarray(_order_expected, dtype=float)))) if len(df) else 0.0

    def _validation_card(col, title, passed, detail):
        with col:
            if passed:
                st.success(f"**{title}**  \nPASS  \n{detail}")
            else:
                st.error(f"**{title}**  \nFAIL  \n{detail}")

    _v1,_v2,_v3,_v4,_v5 = st.columns(5)
    _validation_card(_v1, "Revenue Formula", _rev_diff <= _tol, f"Max diff €{_rev_diff:.2f}")
    _validation_card(_v2, "Margin Formula", _margin_diff <= _tol, f"Max diff €{_margin_diff:.2f}")
    _validation_card(_v3, "Reorder Point", _rop_diff <= _tol, f"Max diff {_rop_diff:.2f} units")
    _validation_card(_v4, "Inbound / ETA", _proj_diff <= _tol, f"Max diff {_proj_diff:.2f} units")
    _validation_card(_v5, "Order Logic", _order_diff <= _tol, f"Max diff {_order_diff:.2f} units")

    # V5.9.48 — Forecast follows global selection unless explicitly overridden.
    st.markdown("## Forecast Foundation")
    st.caption("SKU × Store forecast; store, category and brand are aggregations of the same forecasts.")
    _fc_scope=ci_section_scope(raw,"forecast",_ci_global_scope)
    _fc_store_scope=_fc_scope["store"]
    _fc_category_scope=_fc_scope["category"]
    st.info("Forecast scope: " + ci_scope_label(_fc_scope) +
            " | Sidebar: " + str(store) + " · " + str(category) +
            (" | Following sidebar" if _ci_follow_sidebar and not st.session_state.get("ci_v5948_forecast_independent",False)
             else " | Custom analysis scope"))
    _forecast_source_qa=ci_forecast_source_health(history_raw,raw,_fc_scope)
    if _forecast_source_qa["rows"]:
        _qa_last=(_forecast_source_qa["latest"].strftime("%Y-%m-%d")
                  if _forecast_source_qa["latest"] is not None else "Unknown")
        st.caption(f"Uploaded weekly history for this scope: {_forecast_source_qa['rows']:,} rows · "
                   f"{_forecast_source_qa['skus']:,} Store-SKUs · {_forecast_source_qa['weeks']:,} distinct weeks · "
                   f"latest week {_qa_last} · {_forecast_source_qa['files']} named input file(s).")
        if _forecast_source_qa["duplicates"]:
            st.warning(f"History quality warning: {_forecast_source_qa['duplicates']:,} duplicate Store / Category / SKU / Week row(s) "
                       "in the selected scope. Forecast now removes identical repeated observations and "
                       "excludes any Store-SKU with conflicting weekly observations. "
                       "Review uploaded weekly files; other historical analysis sections may still use raw inputs.")
        if _forecast_source_qa["invalid_dates"]:
            st.warning(f"History quality warning: {_forecast_source_qa['invalid_dates']:,} invalid week date(s) in the selected scope.")
        with st.expander("Forecast evidence — active uploaded history",expanded=False):
            if _forecast_source_qa["source_files"]:
                st.write("Input files:", ", ".join(_forecast_source_qa["source_files"]))
            st.caption("Forecast Accuracy = 1 − aggregate WAPE from one-step historical backtests; "
                       "it is not an 8-week or 13-week forecast accuracy guarantee. The best model is selected "
                       "on historical backtests, so its reported score can be optimistic.")
    else:
        st.warning("No matching weekly historical sales for the selected Store / Category / SKU scope. "
                   "Upload dated historical sales; current product snapshots alone are not forecast evidence.")
    with st.spinner("Running SKU × Store forecast backtests for the active scope..."):
        _scope_fc,_scope_models,_scope_future,_scope_history=ci_scoped_forecast(history_raw,raw,_fc_scope)
    if _scope_fc.empty:
        st.warning("No forecast output in this scope. At least ~10 usable weekly observations per Store-SKU are needed.")
    else:
        _brand_filter=list(_fc_scope["brands"])
        _sku_filter=list(_fc_scope["skus"])
        _filtered_fc=_scope_fc.copy()
        # Filter all supporting forecast frames to the same active Store/Category/SKU set.
        _active_keys=_filtered_fc[["Store","Category","SKU"]].drop_duplicates() if not _filtered_fc.empty else pd.DataFrame()
        def _limit_fc_frame(_frame):
            if _frame is None or _frame.empty or _active_keys.empty:
                return pd.DataFrame()
            _x=_frame.copy()
            for _c in ["Store","Category","SKU"]:
                _x[_c]=_x[_c].astype(str)
            return _x.merge(_active_keys,on=["Store","Category","SKU"],how="inner")

        _filtered_models=_limit_fc_frame(_scope_models)
        _filtered_future=_limit_fc_frame(_scope_future)
        _filtered_history=_limit_fc_frame(_scope_history)

        _scope_bt,_scope_bt_metrics=_scope_forecast_backtest_series(_filtered_fc,_filtered_history)

        _f1,_f2,_f3,_f4,_f5=st.columns(5)
        if _filtered_fc.empty:
            _f1.metric("Forecast-ready Store-SKUs","0")
            _f2.metric("Forecast Error","—")
            _f3.metric("Forecast Accuracy","—")
            _f4.metric("Forecast Direction","—")
            _f5.metric("Scope Coverage","—")
        else:
            _f1.metric("Forecast-ready Store-SKUs",f"{len(_filtered_fc):,}")
            _f2.metric(
                "Forecast Error",
                "—" if pd.isna(_scope_bt_metrics["WAPE"]) else f"{_scope_bt_metrics['WAPE']:.1%}",
                help="Aggregate WAPE from the active Store / Category / Brand / SKU scope."
            )
            _f3.metric(
                "Forecast Accuracy",
                "—" if pd.isna(_scope_bt_metrics["Accuracy"]) else f"{_scope_bt_metrics['Accuracy']:.1%}"
            )
            _weighted_bias=_scope_bt_metrics["Bias"]
            _bias_label=(
                "—" if pd.isna(_weighted_bias)
                else ("Under Forecast" if _weighted_bias < -0.005 else ("Over Forecast" if _weighted_bias > 0.005 else "Balanced"))
            )
            _f4.metric(
                "Forecast Direction",
                _bias_label,
                None if pd.isna(_weighted_bias) else f"{_weighted_bias:+.1%}",
                help="Aggregate bias. Near 0% is best."
            )
            _f5.metric(
                "Scope Coverage",
                f"{_filtered_fc['Store'].nunique()} stores · {_filtered_fc['Category'].nunique()} cat."
            )

        _model_name_map={
            "Naive":"Last Value Forecast",
            "MA4":"4-Week Average",
            "MA8":"8-Week Average",
            "Seasonal Naive":"Same Period Last Year",
            "Holt-Winters":"Trend / Seasonal Forecast",
        }
        def _forecast_quality_label(err):
            if pd.isna(err): return "—"
            err=float(err)
            if err <= 0.10: return "Excellent"
            if err <= 0.15: return "Good"
            if err <= 0.25: return "Review"
            return "Poor"

        st.markdown("### Forecast Model Results")
        _fc_cols=[
            "Store","Category","SKU","Product","Brand","Store_Status","History_Weeks",
            "Actual_Recent_4W","Corrected_Demand_Recent_4W","Lost_Demand_Est_Total",
            "OOS_Weeks","Promo_Weeks","Best_Model","Forecast_P50","Forecast_P80","Forecast_P95",
            "Forecast_4W_Avg","Forecast_13W_Avg","WAPE","MAE","Bias","Forecast_Accuracy","Backtest_Weeks"
        ]
        _fc_table=_filtered_fc[[c for c in _fc_cols if c in _filtered_fc.columns]].copy()
        if "Best_Model" in _fc_table.columns:
            _fc_table["Best_Model"]=_fc_table["Best_Model"].map(lambda x:_model_name_map.get(str(x),str(x)))
        if "WAPE" in _fc_table.columns:
            _fc_table["Forecast_Quality"]=_fc_table["WAPE"].map(_forecast_quality_label)
        _fc_table=_fc_table.rename(columns={
            "Store_Status":"Store Status","History_Weeks":"History Weeks","Actual_Recent_4W":"Actual Recent 4W",
            "Corrected_Demand_Recent_4W":"Corrected Demand Recent 4W","Lost_Demand_Est_Total":"Estimated Lost Demand",
            "OOS_Weeks":"OOS Weeks","Promo_Weeks":"Promo Weeks","Best_Model":"Selected Forecast Method",
            "Forecast_P50":"Base Forecast (P50)","Forecast_P80":"Safer Forecast (P80)","Forecast_P95":"High-Coverage Forecast (P95)",
            "Forecast_4W_Avg":"Next 4W Avg","Forecast_13W_Avg":"Next 13W Avg",
            "WAPE":"Forecast Error %","MAE":"Average Unit Error","Bias":"Over / Under Forecast",
            "Forecast_Accuracy":"Forecast Accuracy","Backtest_Weeks":"Test Period (Weeks)"
        })
        st.dataframe(
            _fc_table.style.format({
                "Actual Recent 4W":"{:,.1f}","Corrected Demand Recent 4W":"{:,.1f}","Estimated Lost Demand":"{:,.1f}",
                "Base Forecast (P50)":"{:,.1f}","Safer Forecast (P80)":"{:,.1f}","High-Coverage Forecast (P95)":"{:,.1f}",
                "Next 4W Avg":"{:,.1f}","Next 13W Avg":"{:,.1f}",
                "Forecast Error %":"{:.1%}","Average Unit Error":"{:,.1f}",
                "Over / Under Forecast":"{:+.1%}","Forecast Accuracy":"{:.1%}"
            }),
            width="stretch",hide_index=True
        )

        st.download_button(
            "⬇ Download Forecast Results (.xlsx)",
            data=dataframe_to_xlsx_bytes(_fc_table,"Forecast Results"),
            file_name=f"{_fc_scope['store']}_{_fc_scope['category']}_forecast.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="ci_v5948_forecast_download")

        # ---------------------------------------------------------
        # Actual vs Forecast can now be viewed at Category, Brand or SKU.
        # ---------------------------------------------------------
        st.markdown("### Actual vs Forecast")
        _av1,_av2=st.columns([1,2])
        with _av1:
            _view_level=st.radio(
                "View Level",
                ["Category","Brand","SKU"],
                horizontal=True,
                key=f"fc_view_level_v5926_{_fc_store_scope}_{_fc_category_scope}",
            )

        if _view_level=="Category":
            _entity_col="Category"
            _entities=sorted(_filtered_fc["Category"].dropna().astype(str).unique().tolist())
            _all_label="All Selected Categories"
        elif _view_level=="Brand":
            _entity_col="Brand"
            _entities=sorted([x for x in _filtered_fc["Brand"].dropna().astype(str).unique().tolist() if x])
            _all_label="All Selected Brands"
        else:
            _entity_col="SKU"
            _entities=sorted(_filtered_fc["SKU"].dropna().astype(str).unique().tolist())
            _all_label="All Selected SKUs"

        with _av2:
            _entity_choice=st.selectbox(
                "Chart Detail",
                [_all_label]+_entities,
                index=0 if len(_entities)>1 else min(1,len(_entities)),
                key=f"fc_entity_v5926_{_fc_store_scope}_{_fc_category_scope}_{_view_level}",
            )

        _detail_summary=_filtered_fc.copy()
        _detail_history=_filtered_history.copy()
        _detail_future=_filtered_future.copy()
        _detail_models=_filtered_models.copy()

        if _entity_choice!=_all_label:
            _detail_summary=_detail_summary[_detail_summary[_entity_col].astype(str).eq(str(_entity_choice))].copy()
            _detail_history=_detail_history[_detail_history[_entity_col].astype(str).eq(str(_entity_choice))].copy()
            _detail_future=_detail_future[_detail_future[_entity_col].astype(str).eq(str(_entity_choice))].copy()
            _detail_models=_detail_models[_detail_models[_entity_col].astype(str).eq(str(_entity_choice))].copy()

        _detail_bt,_detail_metrics=_scope_forecast_backtest_series(_detail_summary,_detail_history)
        _detail_fu=(
            _detail_future.groupby("Week_Start",as_index=False).agg(
                Forecast_P50=("Forecast_P50","sum"),
                Forecast_P80=("Forecast_P80","sum"),
                Forecast_P95=("Forecast_P95","sum"),
            ).sort_values("Week_Start")
            if not _detail_future.empty else pd.DataFrame()
        )

        _ak1,_ak2,_ak3,_ak4,_ak5=st.columns(5)
        if _detail_bt.empty:
            _ak1.metric("Backtest Actual","—")
            _ak2.metric("Backtest Forecast","—")
            _ak3.metric("Variance","—")
            _ak4.metric("Forecast Error","—")
            _ak5.metric("Forecast Accuracy","—")
        else:
            _actual_bt=float(_detail_bt["Corrected_Demand"].sum())
            _forecast_bt=float(_detail_bt["Backtest_Forecast"].sum())
            _ak1.metric("Backtest Actual Demand",f"{_actual_bt:,.0f} units")
            _ak2.metric("Backtest Forecast",f"{_forecast_bt:,.0f} units")
            _ak3.metric("Variance",f"{_forecast_bt-_actual_bt:+,.0f} units")
            _ak4.metric("Forecast Error","—" if pd.isna(_detail_metrics["WAPE"]) else f"{_detail_metrics['WAPE']:.1%}")
            _ak5.metric("Forecast Accuracy","—" if pd.isna(_detail_metrics["Accuracy"]) else f"{_detail_metrics['Accuracy']:.1%}")

        _history_options=["4 Weeks","13 Weeks","26 Weeks","52 Weeks","104 Weeks","Full History"]
        _history_window=st.radio(
            "Chart History Window",
            _history_options,
            index=_history_options.index("52 Weeks"),
            horizontal=True,
            key=f"fc_history_window_v5926_{_fc_store_scope}_{_fc_category_scope}_{_view_level}_{_entity_choice}",
            help="This changes only the chart view. Forecast training/backtesting logic is unchanged."
        )
        _history_weeks_map={"4 Weeks":4,"13 Weeks":13,"26 Weeks":26,"52 Weeks":52,"104 Weeks":104}

        if not _detail_history.empty:
            _hist_weekly=_detail_history.groupby("Week_Start",as_index=False).agg(
                Actual_Units=("Actual_Units","sum"),
                Corrected_Demand=("Corrected_Demand","sum"),
            ).sort_values("Week_Start")
            _hist_view=(
                _hist_weekly.copy()
                if _history_window=="Full History"
                else _hist_weekly.tail(_history_weeks_map[_history_window]).copy()
            )
        else:
            _hist_view=pd.DataFrame()

        _chart_parts=[]
        if not _hist_view.empty:
            _chart_parts.append(_hist_view.set_index("Week_Start")[["Actual_Units","Corrected_Demand"]])
        if not _detail_bt.empty:
            _bt_chart=_detail_bt.set_index("Week_Start")[["Backtest_Forecast"]]
            _chart_parts.append(_bt_chart)
        if not _detail_fu.empty:
            _chart_parts.append(_detail_fu.set_index("Week_Start")[["Forecast_P50","Forecast_P80","Forecast_P95"]])

        if _chart_parts:
            _chart=pd.concat(_chart_parts,axis=1)
            st.line_chart(_chart,height=340)
            st.caption(
                "Actual Units = observed sales. Corrected Demand = OOS-adjusted demand used by the forecast engine. "
                "Backtest Forecast is the historical one-step test; P50/P80/P95 are future forecast ranges."
            )
        else:
            st.info("No chart data is available for the current forecast scope.")

        if _view_level=="SKU" and _entity_choice!=_all_label and not _detail_models.empty:
            st.markdown("#### Forecast Method Comparison")
            _m_show=_detail_models[[
                c for c in ["Store","Category","SKU","Model","WAPE","MAE","Bias","Forecast_Accuracy","Backtest_Weeks"]
                if c in _detail_models.columns
            ]].copy()
            _m_show["Model"]=_m_show["Model"].map(lambda x:_model_name_map.get(str(x),str(x)))
            _m_show["Forecast Quality"]=_m_show["WAPE"].map(_forecast_quality_label)
            _m_show=_m_show.rename(columns={
                "Model":"Forecast Method","WAPE":"Forecast Error %","MAE":"Average Unit Error",
                "Bias":"Over / Under Forecast","Forecast_Accuracy":"Forecast Accuracy",
                "Backtest_Weeks":"Test Period (Weeks)"
            })
            st.dataframe(
                _m_show.style.format({
                    "Forecast Error %":"{:.1%}","Average Unit Error":"{:,.1f}",
                    "Over / Under Forecast":"{:+.1%}","Forecast Accuracy":"{:.1%}"
                }),
                width="stretch",hide_index=True
            )

        st.info(
            "Demand correction estimates lost demand from OOS days. Promo/price causal effects are not yet modeled. "
            "P80/P95 are residual-risk ranges from backtest error, not guaranteed service levels."
        )

    # =========================================================
    # V5.9.26 COMMERCIAL OPPORTUNITIES / RECOMMENDED ACTIONS
    # Internal signals only. Competitor pricing is deliberately held until
    # product matches are manually verified in Pricing Intelligence.
    # =========================================================
    st.markdown("## Commercial Opportunities / Recommended Actions")
    _action_scope=ci_section_scope(raw,"actions",_ci_global_scope)
    st.caption("Internal signals only; unverified competitor prices always keep automatic price changes on HOLD.")
    _action_fc,_,_action_future,_action_hist=ci_scoped_forecast(history_raw,raw,_action_scope)
    _action_base=ci_scoped_commercial_base(raw,df,store,category,history_raw,_action_scope,
        forecast_method,max(float(growth_cap_pct)/100.0,.01),float(trend_influence_pct)/100.0,
        use_wow_growth,use_multiweek_trend,use_yoy_growth)
    if "Promo_Opportunity" in _action_base and _action_base["Promo_Opportunity"].eq("Not Scored").any():
        st.caption("Promo Opportunity scores outside the sidebar-selected Store/Category have not been verified; "
                   "those rows are marked Not Scored rather than assigned invented promo opportunities.")
    for _col in ["Store","Category","SKU"]:
        if _col in _action_base: _action_base[_col]=_action_base[_col].astype(str)
    # Use Forecast Inventory's stock risk as the one action signal for EVERY scope.
    # This avoids Selected Store (legacy) and All Stores (proxy) issuing different
    # decisions for identical input rows.
    _a_supply=[]
    for (_ast,_acat),_a_group in _action_base.groupby(["Store","Category"],sort=True):
        _a_bridge=_build_forecast_inventory_bridge(
            _a_group,history_raw,_ast,_acat,inventory_forecast_level,
            service_level_target,safety_stock_method,
            planning_min_stock_weeks,planning_target_stock_weeks,planning_max_stock_weeks,
            use_inbound=use_inbound_planning,protect_oos_flag=protect_from_oos)
        if not _a_bridge.empty:
            _ab=_a_bridge[["SKU","Forecast_Supply_Action"]].copy()
            _ab["Store"]=str(_ast);_ab["Category"]=str(_acat)
            _a_supply.append(_ab)
    if _a_supply:
        _a_supply=pd.concat(_a_supply,ignore_index=True)
        _action_base=_action_base.merge(_a_supply,on=["Store","Category","SKU"],how="left",validate="one_to_one")
        _action_base["Supply_Action"]=_action_base["Forecast_Supply_Action"].fillna("Monitor")
    if _action_fc is not None and not _action_fc.empty:
        _action_fc2=_action_fc[[c for c in ["Store","Category","SKU","Forecast_P50","Forecast_4W_Avg",
            "Forecast_13W_Avg","Forecast_Accuracy","History_Weeks","Promo_Weeks"] if c in _action_fc]].copy()
        for col in ["Store","Category","SKU"]:_action_fc2[col]=_action_fc2[col].astype(str)
        _action_base=_action_base.merge(_action_fc2,on=["Store","Category","SKU"],how="left",validate="one_to_one")
    else:
        for _c in ["Forecast_P50","Forecast_4W_Avg","Forecast_13W_Avg","Forecast_Accuracy","History_Weeks","Promo_Weeks"]:
            _action_base[_c]=np.nan

    _cat_weekly_rev=float(pd.to_numeric(_action_base.get("Weekly_Revenue",0),errors="coerce").fillna(0).sum())
    _cat_weekly_gm=float(pd.to_numeric(_action_base.get("Weekly_Margin",0),errors="coerce").fillna(0).sum())
    _cat_margin_rate=(_cat_weekly_gm/_cat_weekly_rev) if _cat_weekly_rev>0 else np.nan
    _sales_median=float(pd.to_numeric(_action_base.get("Expected_Revenue",0),errors="coerce").fillna(0).median()) if len(_action_base) else 0.0
    _gm_median=float(pd.to_numeric(_action_base.get("Expected_Gross_Margin",0),errors="coerce").fillna(0).median()) if len(_action_base) else 0.0

    _action_rows=[]
    for _,_r in _action_base.iterrows():
        _growth=float(pd.to_numeric(pd.Series([_r.get("Composite_Sales_Growth",0)]),errors="coerce").fillna(0).iloc[0])
        _baseline=float(pd.to_numeric(pd.Series([_r.get("Baseline_Weekly_Demand",_r.get("Weekly_Units",0))]),errors="coerce").fillna(0).iloc[0])
        _p50=float(pd.to_numeric(pd.Series([_r.get("Forecast_P50",np.nan)]),errors="coerce").iloc[0]) if pd.notna(_r.get("Forecast_P50",np.nan)) else np.nan
        _fc_delta=(_p50/_baseline-1.0) if pd.notna(_p50) and _baseline>0 else np.nan
        _margin=float(pd.to_numeric(pd.Series([_r.get("Gross_Margin_Pct",np.nan)]),errors="coerce").iloc[0]) if pd.notna(_r.get("Gross_Margin_Pct",np.nan)) else np.nan
        _act_cat=_action_base[_action_base["Category"].astype(str).eq(str(_r.get("Category","")))]
        _cat_sales=float(pd.to_numeric(_act_cat["Weekly_Revenue"],errors="coerce").fillna(0).sum())
        _cat_gp=float(pd.to_numeric(_act_cat["Weekly_Margin"],errors="coerce").fillna(0).sum())
        _local_cat_margin=_cat_gp/_cat_sales if _cat_sales>0 else np.nan
        _margin_gap_pp=((_margin-_local_cat_margin)*100.0) if pd.notna(_margin) and pd.notna(_local_cat_margin) else np.nan
        _supply=str(_r.get("Supply_Action","Monitor"))
        _promo=str(_r.get("Promo_Opportunity","—"))
        _exp_sales=float(pd.to_numeric(pd.Series([_r.get("Expected_Revenue",0)]),errors="coerce").fillna(0).iloc[0])
        _exp_gm=float(pd.to_numeric(pd.Series([_r.get("Expected_Gross_Margin",0)]),errors="coerce").fillna(0).iloc[0])
        _acc=float(pd.to_numeric(pd.Series([_r.get("Forecast_Accuracy",np.nan)]),errors="coerce").iloc[0]) if pd.notna(_r.get("Forecast_Accuracy",np.nan)) else np.nan
        _hist_weeks=int(pd.to_numeric(pd.Series([_r.get("History_Weeks",0)]),errors="coerce").fillna(0).iloc[0])
        _promo_weeks=int(pd.to_numeric(pd.Series([_r.get("Promo_Weeks",0)]),errors="coerce").fillna(0).iloc[0])

        _sales_trend=("Strong +" if _growth>=0.08 else ("Positive" if _growth>=0.02 else ("Declining" if _growth<=-0.08 else ("Soft" if _growth<=-0.02 else "Stable"))))
        _forecast_label=("—" if pd.isna(_fc_delta) else ("Strong +" if _fc_delta>=0.08 else ("Positive" if _fc_delta>=0.02 else ("Declining" if _fc_delta<=-0.08 else ("Soft" if _fc_delta<=-0.02 else "Stable")))))
        _margin_position=("—" if pd.isna(_margin_gap_pp) else ("Above Category" if _margin_gap_pp>=2 else ("Below Category" if _margin_gap_pp<=-2 else "In Line")))
        _stock_risk=_supply in ["Urgent — OOS Before ETA","Order Now / Expedite"]
        _weak_contribution=(_exp_sales<_sales_median and _exp_gm<_gm_median)
        _severe_decline=(_growth<=-0.08 and (pd.isna(_fc_delta) or _fc_delta<=-0.05))
        _strong_demand=(_growth>=0.05 and (pd.isna(_fc_delta) or _fc_delta>=0.02))
        _margin_below=(pd.notna(_margin_gap_pp) and _margin_gap_pp<=-2.0)
        _margin_above=(pd.notna(_margin_gap_pp) and _margin_gap_pp>=3.0)

        _price_signal="No Internal Price Signal"
        _price_status="HOLD — Competitor Not Verified"
        _action="HOLD PRICE"
        _priority="Low"

        if _stock_risk:
            _action="Fix Availability"
            _priority="High"
        elif _severe_decline and _weak_contribution:
            _action="Range Review"
            _priority="High"
        elif _promo=="High" and not _stock_risk:
            _action="Promo Opportunity — Test"
            _priority="Medium"
        elif _strong_demand and _margin_below:
            _price_signal="Potential Increase Review"
            _action="HOLD PRICE — Manual Pricing Review"
            _priority="Medium"
        elif (_growth<=-0.04 or (pd.notna(_fc_delta) and _fc_delta<=-0.04)) and _margin_above:
            _price_signal="Potential Investment Review"
            _action="HOLD PRICE — Manual Pricing Review"
            _priority="Medium"
        elif _severe_decline:
            _action="Commercial Review"
            _priority="Medium"

        if _action=="Fix Availability":
            _confidence="High"
        elif _action=="Promo Opportunity — Test":
            _confidence="Medium"  # Promo history is descriptive, not causal.
        else:
            if pd.notna(_acc) and _acc>=0.90 and _hist_weeks>=52:
                _confidence="High"
            elif pd.notna(_acc) and _acc>=0.80 and _hist_weeks>=26:
                _confidence="Medium"
            else:
                _confidence="Low"
            # Pricing cannot exceed Medium confidence until competitor matching is verified.
            if "PRICE" in _action and _confidence=="High":
                _confidence="Medium"

        _why=[]
        if _growth>=0.02: _why.append(f"sales {_growth:+.1%}")
        elif _growth<=-0.02: _why.append(f"sales {_growth:+.1%}")
        if pd.notna(_fc_delta):
            _why.append(f"forecast {_fc_delta:+.1%}")
        if pd.notna(_margin_gap_pp):
            _why.append(f"margin vs category {_margin_gap_pp:+.1f}pp")
        if _stock_risk:
            _why.append(_supply)
        elif _promo=="High":
            _why.append(f"promo signal High · {_promo_weeks} promo weeks")
        if not _why:
            _why.append("internal signals broadly stable")

        _action_rows.append({
            "Store":str(_r.get("Store","")),"Category":str(_r.get("Category","")),
            "SKU":str(_r.get("SKU","")),
            "Product":str(_r.get("Product","")),
            "Brand":str(_r.get("Brand","")),
            "Sales Trend":_sales_trend,
            "Sales Growth":_growth,
            "Forecast Direction":_forecast_label,
            "Forecast vs Baseline":_fc_delta,
            "Margin Position":_margin_position,
            "Margin vs Category pp":_margin_gap_pp,
            "Stock / Supply":_supply,
            "Promo Evidence":f"{_promo} · {_promo_weeks} promo weeks",
            "Internal Price Signal":_price_signal,
            "Price Status":_price_status,
            "Recommended Action":_action,
            "Priority":_priority,
            "Confidence":_confidence,
            "Why":" · ".join(_why),
        })

    _actions=pd.DataFrame(_action_rows)
    if _actions.empty:
        st.info("No commercial opportunities are available for this active scope.")
    else:
        _co1,_co2,_co3,_co4,_co5=st.columns(5)
        _co1.metric("Availability Actions",int((_actions["Recommended Action"]=="Fix Availability").sum()))
        _co2.metric("Promo Opportunities",int((_actions["Recommended Action"]=="Promo Opportunity — Test").sum()))
        _co3.metric("Manual Price Reviews",int((_actions["Recommended Action"]=="HOLD PRICE — Manual Pricing Review").sum()))
        _co4.metric("Range Reviews",int((_actions["Recommended Action"]=="Range Review").sum()))
        _co5.metric("Price Hold",int(_actions["Recommended Action"].str.startswith("HOLD PRICE").sum()))

        st.info(
            "**Pricing guardrail active:** no verified competitor match = HOLD PRICE. "
            "Internal signals can flag a manual pricing review, but the system will not recommend an automatic price increase or decrease."
        )

        _af1,_af2=st.columns(2)
        with _af1:
            _action_filter=st.multiselect(
                "Action filter",
                sorted(_actions["Recommended Action"].unique().tolist()),
                default=[],
                key="commercial_action_filter_v5948",
            )
        with _af2:
            _priority_filter=st.multiselect(
                "Priority filter",
                ["High","Medium","Low"],
                default=[],
                key="commercial_priority_filter_v5948",
            )
        _actions_show=_actions.copy()
        if _action_filter:
            _actions_show=_actions_show[_actions_show["Recommended Action"].isin(_action_filter)]
        if _priority_filter:
            _actions_show=_actions_show[_actions_show["Priority"].isin(_priority_filter)]

        _action_cols=[
            "Store","Category","SKU","Product","Brand","Sales Trend","Sales Growth","Forecast Direction","Forecast vs Baseline",
            "Margin Position","Margin vs Category pp","Stock / Supply","Promo Evidence",
            "Internal Price Signal","Price Status","Recommended Action","Priority","Confidence","Why"
        ]
        st.dataframe(
            _actions_show[_action_cols].style.format({
                "Sales Growth":"{:+.1%}",
                "Forecast vs Baseline":lambda x:"—" if pd.isna(x) else f"{x:+.1%}",
                "Margin vs Category pp":lambda x:"—" if pd.isna(x) else f"{x:+.1f}",
            }),
            width="stretch",hide_index=True
        )
        st.download_button(
            "⬇ Download Recommended Actions (.xlsx)",
            data=dataframe_to_xlsx_bytes(_actions_show[_action_cols],"Recommended Actions"),
            file_name=f"{_action_scope['store']}_{_action_scope['category']}_recommended_actions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="ci_v5948_actions_download")
        st.caption(
            "This is decision support, not automatic execution. Promo signals are diagnostic; competitor price and elasticity "
            "are excluded from automated pricing decisions until manually verified."
        )

    # =========================================================
    # V5.9.22 FORECAST -> INVENTORY BRIDGE (parallel validation layer)
    # =========================================================
    st.markdown("## Forecast → Inventory Bridge")
    _inventory_scope=ci_section_scope(raw,"inventory",_ci_global_scope)
    _inventory_base=ci_scoped_commercial_base(raw,df,store,category,history_raw,_inventory_scope,
        forecast_method,max(float(growth_cap_pct)/100.0,.01),float(trend_influence_pct)/100.0,
        use_wow_growth,use_multiweek_trend,use_yoy_growth)
    _bridge_parts=[];_inv_validations=[];_legacy_order=0.0
    _legacy_comparable=not _inventory_base.empty and "Recommended_Order_Qty" in _inventory_base.columns and _inventory_base["Recommended_Order_Qty"].notna().all()
    for (_bst,_bcat),_base_pair in _inventory_base.groupby(["Store","Category"],sort=True):
        _one_bridge=_build_forecast_inventory_bridge(
            _base_pair, history_raw,_bst,_bcat,inventory_forecast_level,
            service_level_target,safety_stock_method,
            planning_min_stock_weeks,planning_target_stock_weeks,planning_max_stock_weeks,
            use_inbound=use_inbound_planning,protect_oos_flag=protect_from_oos)
        if not _one_bridge.empty:
            _one_bridge.insert(0,"Store",str(_bst))
            _one_bridge.insert(1,"Category",str(_bcat))
            _bridge_parts.append(_one_bridge)
            _inv_validations.append(_validate_forecast_inventory_bridge(
                _one_bridge,_base_pair,history_raw,_bst,_bcat,inventory_forecast_level,
                planning_min_stock_weeks,planning_target_stock_weeks))
        _legacy_order+=float(pd.to_numeric(_base_pair.get("Recommended_Order_Qty",pd.Series(0,index=_base_pair.index)),
                                         errors="coerce").fillna(0).sum())
    _fi_bridge=pd.concat(_bridge_parts,ignore_index=True) if _bridge_parts else pd.DataFrame()

    st.caption(
        "Validation preview: the selected P50/P80/P95 forecast is converted into lead-time demand, safety stock, "
        "reorder point, target stock and recommended order. The validated Forecast → Inventory baseline is now reused by Planogram Stock Impact; legacy Commercial Intelligence remains available for comparison."
    )
    if _fi_bridge.empty:
        st.warning("Forecast-driven inventory preview is unavailable because there is not enough usable weekly history.")
    else:
        _ready=int(_fi_bridge["Forecast_Available"].sum())
        _forecast_order=float(_fi_bridge["Forecast_Recommended_Order_Qty"].sum())
        _fb1,_fb2,_fb3,_fb4,_fb5=st.columns(5)
        _fb1.metric("Inventory Forecast Level",str(inventory_forecast_level).split(" - ")[0])
        _fb2.metric("Forecast-ready SKUs",f"{_ready}/{len(_fi_bridge)}")
        _fb3.metric("Lead-Time Forecast Demand",f"{_fi_bridge['Lead_Time_Forecast_Demand'].sum():,.0f} units")
        _fb4.metric("Forecast Recommended Order",f"{_forecast_order:,.0f} units",
                    f"{_forecast_order-_legacy_order:+,.0f} vs legacy" if _legacy_comparable else None)
        _fb5.metric("Forecast Stock Gap",f"{_fi_bridge['Forecast_Stock_Gap_to_Target'].sum():,.0f} units")

        # V5.9.72: explain zero orders without overriding the approved reorder policy.
        _replenish_explain=explain_forecast_replenishment(_fi_bridge)
        with st.expander("Why is Recommended Order zero? — policy and SKU evidence", expanded=False):
            st.caption("The existing policy orders when projected supply falls to or below Reorder Point. "
                       "Target Stock is a planning destination, not an automatic order trigger. "
                       "The alternative target top-up column is a WHAT-IF only; never a purchase order.")
            _e1,_e2,_e3=st.columns(3)
            _e1.metric("Below target SKUs",int((_replenish_explain["Gap to Target"]>0).sum()))
            _e2.metric("Reorder-triggered SKUs",int((_replenish_explain["Recommended Order (CURRENT policy)"]>0).sum()))
            _e3.metric("Hypothetical all-target top-up",f"{_replenish_explain['Hypothetical Target Top-up (NOT an order)'].sum():,.0f} units")
            st.dataframe(_replenish_explain, width="stretch", hide_index=True)
            st.download_button("Download inventory order explanation (.xlsx)",
                data=dataframe_to_xlsx_bytes(_replenish_explain,"Order Explanation"),
                file_name="forecast_inventory_order_explanation.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="v5972_inventory_reasons_xlsx")
            st.caption("Insufficient historical data triggers a clearly labeled legacy demand fallback. "
                       "On-order quantities are counted only when the ETA is valid under the current settings.")

        # V5.9.22 — independent forecast-inventory validation.
        def _combine_validation(field):
            return "FAIL" if any(x[field]=="FAIL" for x in _inv_validations) else (
                "WARNING" if any(x[field]=="WARNING" for x in _inv_validations) else "PASS")
        _fi_validation={
            "reorder_status":_combine_validation("reorder_status"),
            "target_status":_combine_validation("target_status"),
            "order_status":_combine_validation("order_status"),
            "reorder_diff":max((x["reorder_diff"] for x in _inv_validations),default=0.),
            "target_diff":max((x["target_diff"] for x in _inv_validations),default=0.),
            "order_diff":max((x["order_diff"] for x in _inv_validations),default=0.),
            "legacy_delta":sum(x["legacy_delta"] for x in _inv_validations),
            "changed_skus":sum(x["changed_skus"] for x in _inv_validations),
        }

        st.markdown("### Forecast Inventory Validation")
        st.caption(
            "Independent recalculation of the new forecast-driven inventory formulas. "
            "PASS means the displayed bridge result reconciles with a separately rebuilt calculation."
        )
        _vv1,_vv2,_vv3,_vv4 = st.columns(4)

        _reorder_status = _fi_validation["reorder_status"]
        _target_status = _fi_validation["target_status"]
        _order_status = _fi_validation["order_status"]

        if _reorder_status == "PASS":
            _vv1.success(f"**Forecast Reorder Point**\n\nPASS\n\nMax diff {_fi_validation['reorder_diff']:.2f} units")
        elif _reorder_status == "WARNING":
            _vv1.warning(f"**Forecast Reorder Point**\n\nWARNING\n\nMax diff {_fi_validation['reorder_diff']:.2f} units")
        else:
            _vv1.error(f"**Forecast Reorder Point**\n\nFAIL\n\nMax diff {_fi_validation['reorder_diff']:.2f} units")

        if _target_status == "PASS":
            _vv2.success(f"**Forecast Target Stock**\n\nPASS\n\nMax diff {_fi_validation['target_diff']:.2f} units")
        elif _target_status == "WARNING":
            _vv2.warning(f"**Forecast Target Stock**\n\nWARNING\n\nMax diff {_fi_validation['target_diff']:.2f} units")
        else:
            _vv2.error(f"**Forecast Target Stock**\n\nFAIL\n\nMax diff {_fi_validation['target_diff']:.2f} units")

        if _order_status == "PASS":
            _vv3.success(f"**Forecast Order Logic**\n\nPASS\n\nMax diff {_fi_validation['order_diff']:.2f} units")
        elif _order_status == "WARNING":
            _vv3.warning(f"**Forecast Order Logic**\n\nWARNING\n\nMax diff {_fi_validation['order_diff']:.2f} units")
        else:
            _vv3.error(f"**Forecast Order Logic**\n\nFAIL\n\nMax diff {_fi_validation['order_diff']:.2f} units")

        _delta = float(_fi_validation["legacy_delta"])
        _changed = int(_fi_validation["changed_skus"])
        if _legacy_comparable:
            _vv4.info(f"**Legacy vs Forecast**\n\n{_delta:+,.0f} units order difference\n\n"
                      f"{_changed} SKU decision changes")
        else:
            _vv4.info("**Legacy comparison not available**\n\n"
                      "The global/independent scope has no verified legacy order calculation. "
                      "Forecast inventory and its validation remain available.")

        _fi_cols=[
            "Store","Category","SKU","Product","Forecast_Level","Forecast_Available","Forecast_Method","Forecast_Accuracy",
            "Legacy_Expected_Weekly_Demand","Forecast_Weekly_Demand","Forecast_Demand_Change_vs_Legacy",
            "Planning_Lead_Time_Weeks","Lead_Time_Forecast_Demand","Forecast_Safety_Stock","Forecast_Reorder_Point",
            "Forecast_Target_Stock","Current_Stock_Units","On_Order_Qty","Forecast_Days_To_ETA",
            "Forecast_Projected_Stock_After_ETA","Forecast_Stock_Cover_Weeks","Forecast_Stock_Gap_to_Target",
            "Forecast_Recommended_Order_Qty","Forecast_Excess_Above_Max","Forecast_Supply_Action"
        ]
        _fi_show=_fi_bridge[_fi_cols].copy()
        st.dataframe(
            _fi_show.style.format({
                "Forecast_Accuracy":lambda x:"—" if pd.isna(x) else f"{x:.1%}",
                "Legacy_Expected_Weekly_Demand":"{:,.1f}","Forecast_Weekly_Demand":"{:,.1f}",
                "Forecast_Demand_Change_vs_Legacy":lambda x:"—" if pd.isna(x) else f"{x:+.1%}",
                "Planning_Lead_Time_Weeks":"{:.2f}","Lead_Time_Forecast_Demand":"{:,.1f}",
                "Forecast_Safety_Stock":"{:,.1f}","Forecast_Reorder_Point":"{:,.1f}",
                "Forecast_Target_Stock":"{:,.1f}","Current_Stock_Units":"{:,.0f}","On_Order_Qty":"{:,.0f}",
                "Forecast_Days_To_ETA":lambda x:"—" if pd.isna(x) else f"{x:.0f}",
                "Forecast_Projected_Stock_After_ETA":"{:,.1f}",
                "Forecast_Stock_Cover_Weeks":lambda x:"—" if pd.isna(x) else f"{x:.2f}",
                "Forecast_Stock_Gap_to_Target":"{:,.1f}","Forecast_Recommended_Order_Qty":"{:,.0f}",
                "Forecast_Excess_Above_Max":"{:,.1f}",
            }),
            width="stretch",hide_index=True,
        )
        st.download_button(
            "⬇ Download Forecast Inventory (.xlsx)",
            data=dataframe_to_xlsx_bytes(_fi_show,"Forecast Inventory"),
            file_name=f"{_inventory_scope['store']}_{_inventory_scope['category']}_inventory.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="ci_v5948_inventory_download")
        st.caption(
            "Lead-Time Forecast Demand sums the selected forecast over the planning lead time (minimum 1 week). "
            "Target Stock sums forecast demand over lead time + Target Stock Weeks, then adds dynamic safety stock. "
            "If a SKU has insufficient forecast history, the bridge clearly falls back to the legacy expected weekly demand."
        )

    # V5.9.48 — ONE selectable-horizon SKU growth / decline table.
    st.markdown("## Commercial Intelligence / Forward Growth & Decline")
    _growth_scope=ci_section_scope(raw,"growth",_ci_global_scope)
    _growth_fc,_growth_models,_growth_future,_growth_hist=ci_scoped_forecast(history_raw,raw,_growth_scope)
    _growth_summary,_growth_future_sum,_growth_hist_sum,_growth_meta=ci_aggregate_forward_scope(
        _growth_fc,_growth_future,_growth_hist)
    st.caption(
        "Select the next 2, 4, 6, 8 weeks or next 3 months (13 weeks). The single SKU table "
        "compares the selected period's P50 demand with the preceding equal-length period "
        "of OOS-corrected demand. It uses the SAME Forecast Foundation predictions, "
        "not a separate forecasting model."
    )
    _ci_horizon_options = {
        "Next 2 Weeks": 2,
        "Next 4 Weeks": 4,
        "Next 6 Weeks": 6,
        "Next 8 Weeks": 8,
        "Next 3 Months (~13 Weeks)": 13,
    }
    _ci_period = st.radio(
        "Forecast period", list(_ci_horizon_options.keys()),
        index=1, horizontal=True,
        key="ci_future_period_v5948",
    )
    _ci_horizon = _ci_horizon_options[_ci_period]
    _ci_future_outlook = ci_scoped_forward_outlook(
        _growth_summary, _growth_future_sum, _growth_hist_sum,
        horizons=tuple(_ci_horizon_options.values()),
    )
    if _ci_future_outlook.empty:
        st.warning("A forward growth outlook is unavailable. Load sufficient weekly history for these SKUs.")
    else:
        _ci_future_outlook = _ci_future_outlook.merge(
            _growth_meta[["Category","SKU","Product","Brand"]],
            on=["Category","SKU"], how="left", validate="one_to_one")
        _model_friendly={
            "Naive":"Last Value", "MA4":"4-Week Average", "MA8":"8-Week Average",
            "Seasonal Naive":"Same Period LY", "Holt-Winters":"Trend / Seasonal",
            "Mixed store models":"Mixed store models"
        }
        _ci_future_outlook["Model"]=_ci_future_outlook["Forecast_Method"].map(
            lambda x: _model_friendly.get(str(x),str(x))
        )
        _ci_tag=f"{_ci_horizon}W"
        _ci_base=f"Past_{_ci_tag}_Corrected_Demand"
        _ci_actual=f"Past_{_ci_tag}_Actual_Units"
        _ci_fc=f"Next_{_ci_tag}_Forecast_Units"
        _ci_delta=f"Change_{_ci_tag}_Units"
        _ci_pct=f"Change_{_ci_tag}_Pct"
        _ci_dir=f"Direction_{_ci_tag}"
        _ci_compare=_ci_future_outlook[
            _ci_future_outlook[_ci_base].notna() & _ci_future_outlook[_ci_fc].notna()
        ].copy()
        if _ci_compare.empty:
            st.warning(f"Not enough complete historical and forecast weeks to compare {_ci_period.lower()}.")
        else:
            _base_total=float(_ci_compare[_ci_base].sum())
            _future_total=float(_ci_compare[_ci_fc].sum())
            _unit_change=_future_total-_base_total
            _growth_pct=(_unit_change/_base_total) if _base_total>0 else np.nan
            _growing=int((_ci_compare[_ci_dir]=="Growing").sum())
            _declining=int((_ci_compare[_ci_dir]=="Declining").sum())
            _same=int((_ci_compare[_ci_dir]=="Stable").sum())
            _fg1,_fg2,_fg3,_fg4,_fg5=st.columns(5)
            _fg1.metric(f"Past {_ci_horizon}W Corrected Demand",f"{_base_total:,.0f} units")
            _fg2.metric(f"{_ci_period} P50 Forecast",f"{_future_total:,.0f} units")
            _fg3.metric("Expected Unit Change",f"{_unit_change:+,.0f} units",
                        None if not np.isfinite(_growth_pct) else f"{_growth_pct:+.1%} vs prior {_ci_horizon}W")
            _fg4.metric("Growing SKUs",str(_growing))
            _fg5.metric("Declining SKUs",str(_declining))
            st.caption(
                f"Comparable Category-SKUs: {len(_ci_compare)}/{len(_ci_future_outlook)}. {_same} broadly stable (within ±2%). "
                "Past demand is OOS-corrected, with actual observed sales shown separately. "
                "Each period starts from the same next forecast week: longer periods INCLUDE shorter periods."
            )
        _ci_detail_cols=[
            "Category", "SKU", "Product", "Brand", "Model", "Forecast_Accuracy", _ci_actual,
            _ci_base, _ci_fc, _ci_delta, _ci_pct, _ci_dir,
        ]
        _ci_display=_ci_future_outlook[_ci_detail_cols].rename(columns={
            "Forecast_Accuracy":"Backtest Accuracy (1-step)",
            _ci_actual:"Previous Period Actual Units",
            _ci_base:"Previous Period Corrected Demand",
            _ci_fc:f"{_ci_period} Forecast Units",
            _ci_delta:"Expected Unit Change", _ci_pct:"Expected Growth %",
            _ci_dir:"Expected Direction",
        })
        _ci_display=_ci_display.sort_values("Expected Unit Change", ascending=False, na_position="last")
        st.markdown(f"#### SKU Growth / Decline — {_ci_period}")
        st.dataframe(
            _ci_display.style.format({
                "Backtest Accuracy (1-step)":lambda x:"—" if pd.isna(x) else f"{x:.1%}",
                "Previous Period Actual Units":lambda x:"—" if pd.isna(x) else f"{x:,.0f}",
                "Previous Period Corrected Demand":lambda x:"—" if pd.isna(x) else f"{x:,.0f}",
                f"{_ci_period} Forecast Units":lambda x:"—" if pd.isna(x) else f"{x:,.0f}",
                "Expected Unit Change":lambda x:"—" if pd.isna(x) else f"{x:+,.0f}",
                "Expected Growth %":lambda x:"—" if pd.isna(x) else f"{x:+.1%}",
            }),
            width="stretch", hide_index=True
        )
        st.download_button(
            f"⬇ Download {_ci_period} Growth Outlook (.xlsx)",
            data=dataframe_to_xlsx_bytes(_ci_display, sheet_name="Forward Growth"),
            file_name=f"{_growth_scope['store']}_{_growth_scope['category']}_forward_growth_{_ci_tag.lower()}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"download_ci_forward_v5948_{_ci_horizon}",
        )
        st.caption(
            "Expected Growth % = (selected future N-week P50 forecast / previous N-week "
            "OOS-corrected demand) − 1. Forecasts are cumulative from the next week, not "
            "sequential after one another. Next 3 months is represented as 13 weeks. "
            "One-step backtest accuracy is NOT N-week accuracy. "
            "Promotion uplift and causal price response are not modelled here."
        )

    # Preserve the old stock/trend engine only as an optional audit view.
    with st.expander("Legacy Demand & Stock Analysis — comparison / audit", expanded=False):
        st.markdown("#### Legacy Commercial Intelligence / Demand & Stock Analysis")
        st.warning(f"Legacy audit shows sidebar-selected {store} · {category} only, not the global/independent scope. "
                   "Use Forecast, Actions, Inventory and Growth above for scoped decisions.")
        st.caption(
            "Legacy demand & stock analysis retained for side-by-side validation against the new Forecast → Inventory Bridge. "
            "SKUs without enough history fall back to the current snapshot and receive neutral trend treatment rather than a penalty."
        )
        _ci1, _ci2, _ci3, _ci4 = st.columns(4)
        _ci1.metric("Expected Weekly Revenue", f"€{df['Expected_Revenue'].sum():,.0f}", f"{((df['Expected_Revenue'].sum()/df['Weekly_Revenue'].sum()-1)*100 if df['Weekly_Revenue'].sum() else 0):+.1f}% vs current")
        _ci2.metric("Expected Gross Margin", f"€{df['Expected_Gross_Margin'].sum():,.0f}", f"{((df['Expected_Gross_Margin'].sum()/df['Weekly_Margin'].sum()-1)*100 if df['Weekly_Margin'].sum() else 0):+.1f}% vs current")
        _ci3.metric("Order / Supply Actions", f"{int(df['Supply_Action'].isin(['Urgent — OOS Before ETA','Order Now / Expedite','Inbound Covered','Excess — Reduce / Delay Order']).sum())} SKU")
        _ci4.metric("High Promo Opportunities", f"{int((df['Promo_Opportunity'] == 'High').sum())} SKU")

        _sp1, _sp2, _sp3, _sp4 = st.columns(4)
        _sp1.metric("Order Now / Expedite", f"{int(df['Order_Now_Flag'].sum())} SKU")
        _sp2.metric("Stock Gap to Target", f"{df['Stock_Gap_to_Target'].sum():,.0f} units")
        _sp3.metric("Recommended Order", f"{df['Recommended_Order_Qty'].sum():,.0f} units")
        _sp4.metric("Excess Above Max", f"{df['Excess_Above_Max'].sum():,.0f} units")

        commercial_intelligence_table = df[[
            "SKU","Product","Weekly_Units","Expected_Weekly_Demand","Planning_Lead_Time_Weeks","Lead_Time_Demand",
            "Dynamic_Safety_Stock","Dynamic_Reorder_Point","Dynamic_Min_Stock","Dynamic_Target_Stock","Dynamic_Max_Stock",
            "Current_Stock_Units","On_Order_Qty","CI_Days_To_ETA","CI_Projected_Stock_After_ETA","CI_Projected_Stock_Cover_Weeks",
            "Stock_Gap_to_Target","Recommended_Order_Qty","Excess_Above_Max","Supply_Action",
            "WoW_Growth","YoY_Units_Growth","YoY_Revenue_Growth","Growth_4W","Growth_8W","Growth_13W",
            "History_Coverage","Baseline_Weekly_Demand","Composite_Sales_Growth","Expected_Revenue","Expected_Gross_Margin",
            "Inventory_Support_Score","OOS_Pressure_Score","Promo_Opportunity_Score","Promo_Opportunity"
        ]].copy()
        commercial_intelligence_xlsx = dataframe_to_xlsx_bytes(commercial_intelligence_table, sheet_name="Commercial Intelligence")
        _cid1, _cid2 = st.columns([4,1])
        with _cid2:
            st.download_button(
                "⬇ Download Analysis (.xlsx)",
                data=commercial_intelligence_xlsx,
                file_name=f"{store}_{category}_commercial_intelligence.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"download_ci_v581_{store}_{category}",
                use_container_width=True,
            )
        st.dataframe(
            commercial_intelligence_table.style.format({
                "Weekly_Units":"{:,.1f}", "WoW_Growth":lambda x: "—" if pd.isna(x) else f"{x:+.1%}",
                "YoY_Units_Growth":lambda x: "—" if pd.isna(x) else f"{x:+.1%}",
                "YoY_Revenue_Growth":lambda x: "—" if pd.isna(x) else f"{x:+.1%}",
                "Growth_4W":lambda x: "—" if pd.isna(x) else f"{x:+.1%}",
                "Growth_8W":lambda x: "—" if pd.isna(x) else f"{x:+.1%}",
                "Growth_13W":lambda x: "—" if pd.isna(x) else f"{x:+.1%}",
                "Composite_Sales_Growth":"{:+.1%}", "Baseline_Weekly_Demand":"{:,.1f}",
                "Expected_Weekly_Demand":"{:,.1f}", "Expected_Revenue":"€{:,.0f}", "Expected_Gross_Margin":"€{:,.0f}",
                "Current_Stock_Units":"{:,.0f}", "On_Order_Qty":"{:,.0f}", "CI_Days_To_ETA":lambda x: "—" if pd.isna(x) else f"{x:.0f}",
                "CI_Projected_Stock_After_ETA":"{:,.1f}", "CI_Projected_Stock_Cover_Weeks":lambda x: "—" if pd.isna(x) else f"{x:.2f}",
                "Planning_Lead_Time_Weeks":"{:.2f}", "Lead_Time_Demand":"{:,.1f}",
                "Dynamic_Safety_Stock":"{:,.1f}", "Dynamic_Reorder_Point":"{:,.1f}", "Dynamic_Min_Stock":"{:,.1f}",
                "Dynamic_Target_Stock":"{:,.1f}", "Dynamic_Max_Stock":"{:,.1f}",
                "Stock_Gap_to_Target":"{:,.1f}", "Recommended_Order_Qty":"{:,.0f}", "Excess_Above_Max":"{:,.1f}",
                "Inventory_Support_Score":"{:.0f}",
                "OOS_Pressure_Score":"{:.0f}", "Promo_Opportunity_Score":"{:.0f}",
            }),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Dynamic stock levels rise or fall with Expected Weekly Demand and include at least 1 full week of lead-time demand. Stock Gap is a planning signal; Recommended Order is triggered only at/below the Dynamic Reorder Point."
        )


    st.info("V5.9.26 keeps physical Planogram layout logic unchanged. The validated Forecast → Inventory baseline is now reused only for Planogram Stock Impact scenarios; the legacy Commercial Inventory engine is still retained for comparison.")
    st.stop()

# =========================================================
# V5.9.73 — TWO INDEPENDENT PLANOGRAM WORKSPACES
# =========================================================
_shelf_corrections_tab, _assortment_shelf_tab = st.tabs(
    ["Current Shelf Corrections", "Assortment & Shelf Optimization"]
)

with _assortment_shelf_tab:
    st.markdown("## Assortment & Shelf Optimization")
    st.caption(
        "Independent scenario workspace. Existing shelf corrections remain unchanged. "
        "Candidate products come from other stores in the active Planogram snapshot or an explicit candidate file. JBP Master never overrides the current shelf snapshot."
    )
    _as_file = st.file_uploader(
        "Optional candidate SKU file (.xlsx or .csv)", type=["xlsx", "csv"],
        key=f"asst_candidates_5973_{store}_{category}",
        help="Columns: SKU, Category, Product, Width_cm, Depth_cm, Height_cm, "
             "Weekly_Units, Unit_Price, Unit_Cost, Current_Facings, Min_Facings, Max_Facings. "
             "Missing demand/cost/dimensions remain unranked."
    )
    _as_extra = None
    if _as_file is not None:
        try:
            _as_extra = _read_upload_bytes(_as_file.getvalue(), _as_file.name,
                                           preferred_sheets=("Candidates", "Planogram Data"))
        except Exception as exc:
            st.error(f"Candidate file could not be read: {type(exc).__name__}: {exc}")
    _as_candidates = assortment_candidate_pool(raw, store, category, df, additional=_as_extra)
    _as_ready = int(_as_candidates["Ready for Scenario"].sum()) if len(_as_candidates) else 0
    _as_k1, _as_k2, _as_k3 = st.columns(3)
    _as_k1.metric("Current shelf SKU count", len(df))
    _as_k2.metric("Unlisted candidate SKUs", len(_as_candidates))
    _as_k3.metric("Candidates with usable evidence", _as_ready)
    if _as_candidates.empty:
        st.info(
            "No additional category SKUs were found outside this store's current assortment. "
            "This is a data-coverage result, not proof the current assortment is optimal. "
            "Upload an eligible candidate file to evaluate product replacements."
        )
    else:
        with st.expander("Candidate SKU audit and data readiness", expanded=True):
            _as_cols = ["SKU", "Product", "Source", "Evidence Stores", "Width_cm",
                        "Proxy Weekly Revenue €", "Proxy Weekly GP €",
                        "Ready for Scenario", "Data Issue"]
            st.dataframe(_as_candidates[_as_cols], hide_index=True, use_container_width=True)
            st.download_button(
                "Download candidate audit (.xlsx)",
                data=dataframe_to_xlsx_bytes(_as_candidates, "Candidate Audit"),
                file_name=f"{store}_{category}_assortment_candidate_audit.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"asst_audit_5973_{store}_{category}")
    st.markdown("### Generate feasible one-for-one replacement scenarios")
    st.warning(
        "Other-store weekly sales are only a transferable-demand PROXY, not a forecast "
        "for the selected store. Scenario gains omit customer substitution, launch effects "
        "and supplier availability. No replacement is approved or applied automatically."
    )
    _as_c1, _as_c2 = st.columns(2)
    with _as_c1:
        _as_transfer = st.slider(
            "Candidate demand transfer assumption (%)", 0, 100, 60, 5,
            key=f"asst_transfer_5973_{store}_{category}",
            help="Percentage of the candidate's observed proxy sales carried into this hypothetical store scenario."
        )
    with _as_c2:
        _as_protect = st.checkbox(
            "Protect high-strategic-priority SKUs (priority ≥ 4)", value=True,
            key=f"asst_protect_5973_{store}_{category}"
        )
    st.markdown("### Commercial facing reallocation — same SKU set")
    st.caption("Move one facing from a lower-GP product to a higher-GP product on the same shelf. "
               "Every existing SKU stays listed. Potential impact uses the selected scenario elasticity, "
               "not a measured causal uplift.")
    if physical_data_available:
        _as_rebalance = assortment_facing_reallocations(
            df, current_shelves, shelf_specs, elasticity=elasticity,
            protect_strategic=_as_protect, protect_low_stock=protect_low_stock)
    else:
        _as_rebalance = pd.DataFrame()
    if _as_rebalance.empty:
        st.info("No positive, guardrail-compliant one-facing transfer found. This does not prove global optimality.")
    else:
        _as_r1, _as_r2 = st.columns(2)
        _as_r1.metric("Positive facing-transfer scenarios", len(_as_rebalance))
        _as_r2.metric("Best hypothetical weekly GP change", f"€{float(_as_rebalance['Weekly GP Delta €'].max()):+,.2f}")
        st.dataframe(_as_rebalance, hide_index=True, use_container_width=True)
        st.download_button("Download facing reallocation (.xlsx)",
            data=dataframe_to_xlsx_bytes(_as_rebalance, "Facing Reallocation"),
            file_name=f"{store}_{category}_assortment_facing_reallocation.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"asst_rebal_5973_{store}_{category}")
    st.markdown("### Add candidate SKUs into unused shelf space")
    if _as_ready and physical_data_available:
        _as_additions = assortment_addition_scenarios(
            df, _as_candidates, current_shelves, shelf_specs,
            proxy_transfer_pct=_as_transfer)
    else:
        _as_additions = pd.DataFrame()
    if _as_additions.empty:
        st.info("No physically feasible addition from the available candidate evidence / free shelf space.")
    else:
        st.dataframe(_as_additions, hide_index=True, use_container_width=True)
        st.download_button("Download addition scenarios (.xlsx)",
            data=dataframe_to_xlsx_bytes(_as_additions, "Assortment Additions"),
            file_name=f"{store}_{category}_assortment_additions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"asst_add_5973_{store}_{category}")
    st.markdown("### Product replacement — one-for-one candidate swaps")
    if _as_ready and physical_data_available:
        _as_swaps = assortment_swap_scenarios(
            df, _as_candidates, current_shelves, shelf_specs,
            proxy_transfer_pct=_as_transfer,
            protect_strategic=_as_protect,
        )
    else:
        _as_swaps = pd.DataFrame()
        if _as_ready and not physical_data_available:
            st.warning("Physical dimensions are not validated; swap feasibility is disabled until real shelf geometry is supplied.")
    if _as_swaps.empty:
        st.info("No feasible, evidence-backed one-for-one replacement scenario under the current shelf dimensions and guardrails.")
    else:
        _as_positive = _as_swaps[_as_swaps["Scenario GP Delta €"] > 0.01]
        _as_s1, _as_s2, _as_s3 = st.columns(3)
        _as_s1.metric("Feasible swap scenarios", len(_as_swaps))
        _as_s2.metric("Positive proxy-GP scenarios", len(_as_positive))
        _as_s3.metric("Best hypothetical GP change / week",
                      f"€{float(_as_swaps['Scenario GP Delta €'].max()):+,.2f}")
        st.dataframe(_as_swaps, hide_index=True, use_container_width=True)
        st.download_button(
            "Download swap analysis (.xlsx)",
            data=dataframe_to_xlsx_bytes(_as_swaps, "Assortment Swaps"),
            file_name=f"{store}_{category}_assortment_scenario_swaps.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"asst_swaps_5973_{store}_{category}")
        if len(_as_positive):
            _as_best = _as_positive.iloc[0]
            st.markdown("#### Leading positive-GP scenario — NOT an approved change")
            st.write(
                f"Replace **{_as_best['Remove SKU']}** with **{_as_best['Add SKU']}** "
                f"on shelf {_as_best['Placement Shelf']} "
                f"({_as_best['New Facings']} facing(s)). "
                f"Hypothetical weekly GP difference: "
                f"**€{float(_as_best['Scenario GP Delta €']):+,.2f}**."
            )
            st.caption("Requires validation of local forecast, cannibalization, stocking, vendor listing, funding, "
                       "supplier terms, exact fixture fit and buyer approval before any implementation.")
    st.caption(
        "Method: test same-SKU-set facing reallocation, additions into free space and single-SKU swaps; check width/depth/height, "
        "apply only observed candidate proxy margin with an explicit transfer haircut, and report "
        "candidate proxy GP minus the removed SKU's observed GP. This is NOT full-category global "
        "optimization and does not change the active planogram, stock, forecast or JBP."
    )

with _shelf_corrections_tab:
    # =========================================================
    # KPI HEADER PLACEHOLDER
    # The values are rendered later, after Manual Plan calculations,
    # so Manual KPIs can update live from the drag-and-drop layout.
    # =========================================================
    st.subheader(f"{store} · {category}")
    if physical_data_available:
        st.success("**Planogram Mode: Physical + Commercial** · Product dimensions are available. Space, shelf fit, sales, margin and stock impact can be reviewed together.")
    else:
        st.warning(
            "**Planogram Mode: Commercial** · Product physical dimensions are missing or incomplete. "
            "Sales, margin, facings and stock-impact scenarios remain active; cm-based space metrics and physical fit use fallback values and are indicative only."
        )
    st.caption("Current snapshot drives shelf presence. Historical sales feed demand/forecast analysis and do not create duplicate shelf products.")
    shelf_summary = " · ".join(f"S{s}: {shelf_width_for(s):.0f}cm" for s in range(1, int(shelf_count)+1))
    st.caption(("Active shelf widths: " if physical_data_available else "Fallback / indicative shelf widths: ") + shelf_summary)
    st.caption(
        "Dimension validation: "
        + ("STRICT via Shelf Master" if strict_dimension_validation
           else "Width/capacity strict · fallback depth/height advisory")
    )
    st.caption(
        f"Optimizer: {optimization_goal} · Target utilization {target_utilization_pct}% · "
        f"Minimum per-shelf utilization {minimum_shelf_utilization_pct}% · "
        f"Preferred max SKU share {max_sku_shelf_share_pct}% · "
        f"Emergency max share {hard_fill_max_sku_share_pct}% · "
        f"Hard fill +{hard_fill_extra_facings} facings · "
        f"Prefer single shelf {'ON' if prefer_single_shelf_sku else 'OFF'} · "
        f"Max shelves/SKU {max_shelves_per_sku} · "
        f"Min incremental margin/cm €{min_incremental_margin_cm:.2f}"
    )
    view_mode = st.radio(
        "KPI View",
        ["Current", "Optimized", "Manual"],
        horizontal=True,
        index=2,
        key=f"kpi_view_{store}_{category}",
        label_visibility="collapsed",
    )
    kpi_placeholder = st.empty()

    # =========================================================
    # SELECTED PLANOGRAM VISUAL
    # =========================================================
    def render_planogram(shelves, used, title, proposed=False, manual=False):
        fig_height = max(4.5, shelf_count * 1.75)
        fig, ax = plt.subplots(figsize=(15, fig_height))
        colors = sku_color_map
        shelf_gap = 1.35
        product_height = 0.86

        for shelf_num in range(1, shelf_count + 1):
            y = (shelf_count - shelf_num) * shelf_gap
            this_width = shelf_width_for(shelf_num)
            ax.plot([0, this_width], [y, y], linewidth=3)

            if proposed and eye_level_priority and shelf_num == eye_level_shelf:
                ax.text(-2, y + 0.45, "EYE LEVEL", ha="right", va="center", fontsize=8, fontweight="bold")

            x = 0
            for item in shelves[shelf_num]:
                w = float(item["Width_cm"])
                sku = str(item["SKU"])
                product = str(item["Product"])
                brand = str(item["Brand"])
                edge_width = 2.4 if (proposed and item.get("Action") != "Maintain") or manual else 1.1
                ax.add_patch(Rectangle((x, y + 0.04), w, product_height, facecolor=colors[sku], edgecolor="black", linewidth=edge_width, alpha=1.0))
                pshort = product if len(product) <= 16 else product[:14] + "…"
                bshort = brand if len(brand) <= 12 else brand[:10] + "…"
                ax.text(x + w / 2, y + 0.53, f"{sku}\n{pshort}\n{bshort}", ha="center", va="center", fontsize=6.8)
                if proposed and item.get("Action") != "Maintain":
                    symbol = "+" if item.get("Action") == "Increase" else "−"
                    ax.text(x + w - 0.45, y + product_height - 0.01, symbol, ha="right", va="top", fontsize=11, fontweight="bold")
                x += w

            util = used[shelf_num] / this_width * 100 if this_width else 0
            ax.text(this_width + 2, y + 0.43, f"Shelf {shelf_num}\n{used[shelf_num]:.0f}/{this_width:.0f} cm\n{util:.0f}% full", va="center", fontsize=8)

        ax.set_xlim(-15, max(shelf_width_for(s) for s in range(1, int(shelf_count) + 1)) + 38)
        ax.set_ylim(-0.2, shelf_count * shelf_gap + 0.25)
        ax.set_yticks([])
        ax.set_xlabel("Shelf width (cm)")
        ax.set_title(title, fontsize=14, pad=14)
        for side in ["left", "right", "top"]:
            ax.spines[side].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)


    # =========================================================
    # COLORED VISUAL MANUAL PLANOGRAM + WHAT-IF SIMULATION
    # =========================================================
    st.markdown("---")
    if view_mode == "Current":
        st.markdown("## Current Planogram")
        st.caption(
            "Current shelf placement from the uploaded current snapshot."
            if physical_data_available else
            "Current shelf assignment from the uploaded snapshot; block widths are indicative because product dimensions are unavailable."
        )
        render_planogram(current_shelves, current_used, "Current Planogram", proposed=False)
    elif view_mode == "Optimized":
        st.markdown("## Optimized Planogram")
        st.caption(
            "Optimizer recommendation using the active shelf dimensions and planogram rules."
            if physical_data_available else
            "Commercial optimizer scenario using fallback geometry. Use sales/margin/stock effects now; validate physical execution after dimensions are loaded."
        )
        st.caption(
            f"Merchandising: {optimized_single_shelf_skus} SKU(s) on 1 shelf · "
            f"{optimized_two_shelf_skus} SKU(s) on 2 shelves · "
            f"{optimized_three_plus_skus} SKU(s) on 3+ shelves · "
            f"Max observed shelves/SKU: {optimized_max_shelves_used}"
        )
        render_planogram(proposed_shelves, proposed_used, "Optimized Planogram", proposed=True)
    else:
        st.markdown("## Manual Planogram")
        st.caption(
            "Edit the colored planogram itself: drag products between shelves and use − / + "
            "inside each product block to change facings. Commercial impact updates from this layout."
        )
        st.caption("Manual baseline = Current exactly. V5.8.1 supports multiple blocks of the same SKU across shelves; use ↗ to split a block.")

    shelf_signature = "_".join(
        f"{s}-{int(shelf_width_for(s))}-{int(shelf_depth_for(s))}-{int(shelf_height_for(s))}"
        for s in range(1, int(shelf_count)+1)
    )
    manual_key = f"manual_plan_{store}_{category}_{shelf_signature}"
    revision_key = f"manual_revision_{store}_{category}_{shelf_signature}"
    manual_source_key = f"manual_source_signature_{store}_{category}_{shelf_signature}"
    manual_version_key = f"manual_state_version_{store}_{category}_{shelf_signature}"
    MANUAL_STATE_VERSION = "V5.8.0_MULTI_SHELF_BLOCKS"

    # Build Current baseline blocks in the same visual order as Current Planogram.
    _current_ordered = df.sort_values(["Current_Shelf","Brand","SKU"]).copy()
    _current_ordered["Manual_Shelf"] = _current_ordered["Current_Shelf"].astype(int)
    _current_ordered["Manual_Facings"] = _current_ordered["Current_Facings"].astype(int)
    _current_ordered["Manual_Order"] = _current_ordered.groupby("Manual_Shelf").cumcount() + 1
    _current_ordered["Block_ID"] = _current_ordered.apply(
        lambda r: f"CUR|{r['SKU']}|S{int(r['Manual_Shelf'])}", axis=1
    )
    current_blocks = _current_ordered[
        ["Block_ID","SKU","Manual_Shelf","Manual_Facings","Manual_Order"]
    ].copy()

    _signature_frame = current_blocks[
        ["Block_ID","SKU","Manual_Shelf","Manual_Facings","Manual_Order"]
    ].sort_values(["Manual_Shelf","Manual_Order","SKU"]).reset_index(drop=True)
    _current_source_signature = hashlib.sha256(
        (
            str(current_upload_identity)
            + "\n"
            + _signature_frame.to_csv(index=False)
        ).encode("utf-8")
    ).hexdigest()

    _source_changed = (
        manual_source_key not in st.session_state
        or st.session_state[manual_source_key] != _current_source_signature
    )
    _manual_version_changed = (
        manual_version_key not in st.session_state
        or st.session_state[manual_version_key] != MANUAL_STATE_VERSION
    )

    if manual_key not in st.session_state or _source_changed or _manual_version_changed:
        st.session_state[manual_key] = current_blocks.copy()
        st.session_state[manual_source_key] = _current_source_signature
        st.session_state[manual_version_key] = MANUAL_STATE_VERSION
        st.session_state[revision_key] = st.session_state.get(revision_key, 0) + 1

    if revision_key not in st.session_state:
        st.session_state[revision_key] = 0

    # Backward-safe block schema
    _state = st.session_state[manual_key].copy()
    if "Block_ID" not in _state.columns:
        _state["Block_ID"] = [
            f"LEGACY|{sku}|{i}" for i, sku in enumerate(_state["SKU"].astype(str), start=1)
        ]
    st.session_state[manual_key] = _state[
        ["Block_ID","SKU","Manual_Shelf","Manual_Facings","Manual_Order"]
    ].copy()

    if view_mode == "Manual":
        b1, b2, b3 = st.columns([1.2, 1.2, 4])
        with b1:
            if st.button("↺ Reset to Current", key=f"reset_{manual_key}", use_container_width=True):
                st.session_state[manual_key] = current_blocks.copy()
                st.session_state[manual_source_key] = _current_source_signature
                st.session_state[manual_version_key] = MANUAL_STATE_VERSION
                st.session_state[revision_key] += 1
                st.rerun()

        with b2:
            if st.button("Use Optimized Plan", key=f"use_opt_{manual_key}", use_container_width=True):
                st.session_state[manual_key] = optimized_blocks.copy()
                st.session_state[revision_key] += 1
                st.rerun()

        with b3:
            if HAS_VISUAL_COMPONENT:
                st.success("Multi-shelf colored drag-and-drop editor is active.")
            else:
                st.error(
                    "Your Streamlit version is too old for the visual editor. "
                    "Update Streamlit with: `python -m pip install -U streamlit`"
                )

        # Enrich block state with SKU metadata.
        manual_blocks = st.session_state[manual_key].copy()
        manual_blocks["SKU"] = manual_blocks["SKU"].astype(str)
        metadata = df.copy()
        metadata["SKU"] = metadata["SKU"].astype(str)
        manual_blocks = manual_blocks.merge(metadata, on="SKU", how="left", validate="many_to_one")
        manual_blocks["Manual_Shelf"] = pd.to_numeric(
            manual_blocks["Manual_Shelf"], errors="coerce"
        ).fillna(1).astype(int).clip(1, int(shelf_count))
        manual_blocks["Manual_Facings"] = pd.to_numeric(
            manual_blocks["Manual_Facings"], errors="coerce"
        ).fillna(1).astype(int).clip(lower=1)
        manual_blocks["Manual_Order"] = pd.to_numeric(
            manual_blocks["Manual_Order"], errors="coerce"
        ).fillna(9999).astype(int)

        component_items = []
        for _, r in manual_blocks.sort_values(["Manual_Shelf","Manual_Order","SKU","Block_ID"]).iterrows():
            component_items.append({
                "block_id": str(r["Block_ID"]),
                "sku": str(r["SKU"]),
                "product": str(r["Product"]),
                "brand": str(r["Brand"]),
                "shelf": int(r["Manual_Shelf"]),
                "order": int(r["Manual_Order"]),
                "facings": int(r["Manual_Facings"]),
                "min_facings": int(r["Min_Facings"]),
                "max_facings": int(r["Hard_Max_Facings"]),
                "width_cm": float(r["Width_cm"]),
                "color": sku_color_map.get(str(r["SKU"]), "#d9e2ec"),
            })

        initial_layout = [
            {
                "block_id": x["block_id"],
                "sku": x["sku"],
                "shelf": x["shelf"],
                "order": x["order"],
                "facings": x["facings"],
            }
            for x in component_items
        ]

        if HAS_VISUAL_COMPONENT:
            component_key = (
                f"visual_manual_v57_{store}_{category}_{shelf_signature}_"
                f"{st.session_state[revision_key]}"
            )
            visual_result = visual_planogram_component(
                data={
                    "items": component_items,
                    "shelf_count": int(shelf_count),
                    "shelf_width": float(shelf_width),
                    "shelf_widths": {str(s): float(shelf_width_for(s)) for s in range(1, int(shelf_count)+1)},
                },
                default={"layout": initial_layout},
                key=component_key,
                on_layout_change=lambda: None,
                width="stretch",
                height=max(420, int(shelf_count) * 145 + 40),
            )

            returned_layout = getattr(visual_result, "layout", None)
            if isinstance(returned_layout, list) and returned_layout:
                valid_skus = set(df["SKU"].astype(str))
                cleaned = []
                seen_blocks = set()
                for x in returned_layout:
                    sku = str(x.get("sku", ""))
                    block_id = str(x.get("block_id", ""))
                    if sku not in valid_skus or not block_id or block_id in seen_blocks:
                        continue
                    seen_blocks.add(block_id)
                    cleaned.append({
                        "Block_ID": block_id,
                        "SKU": sku,
                        "Manual_Shelf": max(1, min(int(shelf_count), int(x.get("shelf", 1)))),
                        "Manual_Order": max(1, int(x.get("order", 1))),
                        "Manual_Facings": max(1, int(x.get("facings", 1))),
                    })

                if cleaned:
                    new_state = pd.DataFrame(cleaned)
                    cols = ["Block_ID","SKU","Manual_Shelf","Manual_Facings","Manual_Order"]

                    old_norm = st.session_state[manual_key][cols].copy().sort_values("Block_ID").reset_index(drop=True)
                    new_norm = new_state[cols].copy().sort_values("Block_ID").reset_index(drop=True)
                    if not old_norm.equals(new_norm):
                        st.session_state[manual_key] = new_state[cols].copy()
                        st.rerun()

        with st.expander("Advanced Manual Editor — block view"):
            block_editor = st.session_state[manual_key].copy()
            block_editor["SKU"] = block_editor["SKU"].astype(str)
            block_editor = block_editor.merge(
                df[["SKU","Product","Brand","Min_Facings","Max_Facings","Hard_Max_Facings","Inventory_Status"]].assign(
                    SKU=lambda x: x["SKU"].astype(str)
                ),
                on="SKU",
                how="left",
                validate="many_to_one",
            )
            edited_table = st.data_editor(
                block_editor[[
                    "Block_ID","SKU","Product","Brand","Manual_Shelf","Manual_Facings","Manual_Order",
                    "Min_Facings","Max_Facings","Hard_Max_Facings","Inventory_Status"
                ]],
                column_config={
                    "Block_ID": st.column_config.TextColumn("Block", disabled=True),
                    "SKU": st.column_config.TextColumn("SKU", disabled=True),
                    "Product": st.column_config.TextColumn("Product", disabled=True),
                    "Brand": st.column_config.TextColumn("Brand", disabled=True),
                    "Manual_Shelf": st.column_config.NumberColumn(
                        "Shelf", min_value=1, max_value=int(shelf_count), step=1
                    ),
                    "Manual_Facings": st.column_config.NumberColumn("Block Facings", min_value=1, step=1),
                    "Manual_Order": st.column_config.NumberColumn("Order", min_value=1, step=1),
                    "Min_Facings": st.column_config.NumberColumn("SKU Min", disabled=True),
                    "Max_Facings": st.column_config.NumberColumn("Preferred Max", disabled=True),
                    "Hard_Max_Facings": st.column_config.NumberColumn("Hard Max", disabled=True),
                    "Inventory_Status": st.column_config.TextColumn("Inventory Status", disabled=True),
                },
                hide_index=True,
                width="stretch",
                key=f"table_v57_{manual_key}_{st.session_state[revision_key]}"
            )
            if st.button("Apply Block Changes", key=f"apply_table_v57_{manual_key}"):
                edited_table["Manual_Shelf"] = pd.to_numeric(
                    edited_table["Manual_Shelf"], errors="coerce"
                ).fillna(1).astype(int).clip(1, int(shelf_count))
                edited_table["Manual_Facings"] = pd.to_numeric(
                    edited_table["Manual_Facings"], errors="coerce"
                ).fillna(1).astype(int).clip(lower=1)
                edited_table["Manual_Order"] = pd.to_numeric(
                    edited_table["Manual_Order"], errors="coerce"
                ).fillna(9999).astype(int)
                st.session_state[manual_key] = edited_table[
                    ["Block_ID","SKU","Manual_Shelf","Manual_Facings","Manual_Order"]
                ].copy()
                st.session_state[revision_key] += 1
                st.rerun()

            manual_block_xlsx = dataframe_to_xlsx_bytes(
                edited_table[[
                    "Block_ID","SKU","Product","Brand","Manual_Shelf","Manual_Facings","Manual_Order",
                    "Min_Facings","Max_Facings","Hard_Max_Facings","Inventory_Status"
                ]],
                sheet_name="Manual Blocks",
            )
            st.download_button(
                "⬇ Download Manual Block Table (.xlsx)",
                data=manual_block_xlsx,
                file_name=f"{store}_{category}_manual_blocks.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"download_manual_blocks_xlsx_{manual_key}",
                use_container_width=True,
            )
            st.caption(
                "For Excel, use this .xlsx button. The small download icon inside Streamlit tables exports CSV; "
                "depending on Windows/Excel regional settings, CSV can open in one column."
            )

    # Always build block state for calculations, even when another view is selected.
    manual_blocks = st.session_state[manual_key].copy()
    manual_blocks["SKU"] = manual_blocks["SKU"].astype(str)
    metadata = df.copy()
    metadata["SKU"] = metadata["SKU"].astype(str)
    manual_blocks = manual_blocks.merge(metadata, on="SKU", how="left", validate="many_to_one")
    manual_blocks["Manual_Shelf"] = pd.to_numeric(manual_blocks["Manual_Shelf"], errors="coerce").fillna(1).astype(int).clip(1, int(shelf_count))
    manual_blocks["Manual_Facings"] = pd.to_numeric(manual_blocks["Manual_Facings"], errors="coerce").fillna(1).astype(int).clip(lower=1)
    manual_blocks["Manual_Order"] = pd.to_numeric(manual_blocks["Manual_Order"], errors="coerce").fillna(9999).astype(int)

    # SKU-level aggregate is retained for commercial simulation and existing tables.
    manual_agg = manual_blocks.groupby("SKU", as_index=False).agg(
        Manual_Facings=("Manual_Facings","sum"),
        Manual_Block_Count=("Block_ID","count"),
    )
    manual_agg["Manual_Shelves"] = manual_agg["SKU"].map(
        manual_blocks.groupby("SKU")["Manual_Shelf"]
        .apply(lambda s: ", ".join(f"S{x}" for x in sorted(set(int(v) for v in s))))
    )

    def _weighted_manual_shelf_attr(group):
        w = group["Manual_Facings"].astype(float).clip(lower=0)
        attrs = group["Manual_Shelf"].apply(
            lambda s: max(0.70, 1 - shelf_position_penalty * abs(float(s) - float(eye_level_shelf)))
        )
        return float(np.average(attrs, weights=w)) if w.sum() > 0 else 1.0

    weighted_attr = manual_blocks.groupby("SKU").apply(_weighted_manual_shelf_attr)
    manual_agg["Manual_Shelf_Attractiveness"] = manual_agg["SKU"].map(weighted_attr)

    manual_df = df.merge(manual_agg, on="SKU", how="left")
    manual_df["Manual_Facings"] = manual_df["Manual_Facings"].fillna(manual_df["Current_Facings"]).astype(int)
    manual_df["Manual_Block_Count"] = manual_df["Manual_Block_Count"].fillna(1).astype(int)
    manual_df["Manual_Shelves"] = manual_df["Manual_Shelves"].fillna(
        manual_df["Current_Shelf"].apply(lambda s: f"S{int(s)}")
    )
    manual_df["Manual_Shelf_Attractiveness"] = manual_df["Manual_Shelf_Attractiveness"].fillna(
        manual_df["Current_Shelf"].apply(
            lambda s: max(0.70, 1 - shelf_position_penalty * abs(float(s) - float(eye_level_shelf)))
        )
    )
    # Compatibility: first manual shelf for SKU-level tables.
    first_manual_shelf = manual_blocks.sort_values(["SKU","Manual_Order"]).groupby("SKU")["Manual_Shelf"].first()
    manual_df["Manual_Shelf"] = manual_df["SKU"].astype(str).map(first_manual_shelf).fillna(manual_df["Current_Shelf"]).astype(int)

    # Exact Current comparison now includes block count / shelf allocation / total facings.
    manual_signature_by_sku = manual_blocks.groupby("SKU").apply(
        lambda g: (
            int(g["Manual_Facings"].sum()),
            tuple(sorted((int(r["Manual_Shelf"]), int(r["Manual_Facings"])) for _, r in g.iterrows()))
        )
    )
    current_signature_by_sku = {
        str(r["SKU"]): (int(r["Current_Facings"]), ((int(r["Current_Shelf"]), int(r["Current_Facings"])),))
        for _, r in df.iterrows()
    }
    changed_skus = [
        sku for sku, sig in manual_signature_by_sku.items()
        if sig != current_signature_by_sku.get(str(sku))
    ]
    changed_count = len(changed_skus)

    if view_mode == "Manual":
        if changed_count == 0:
            st.success("Manual currently matches Current exactly: 0 SKU changes.")
        else:
            st.caption(f"Manual changes currently applied to {changed_count} SKU(s).")

    # Block-level physical validation.
    manual_blocks["Manual_Physical_Fit"] = manual_blocks.apply(
        lambda r: fits_on_shelf(r, int(r["Manual_Shelf"])), axis=1
    )
    manual_blocks["Manual_Dimension_Advisory"] = manual_blocks.apply(
        lambda r: raw_dimension_fits_on_shelf(r, int(r["Manual_Shelf"])), axis=1
    )
    manual_shelf_used = {
        shelf: float(
            (manual_blocks.loc[manual_blocks["Manual_Shelf"] == shelf, "Width_cm"]
             * manual_blocks.loc[manual_blocks["Manual_Shelf"] == shelf, "Manual_Facings"]).sum()
        )
        for shelf in range(1, int(shelf_count)+1)
    }
    over_capacity_shelves = [
        s for s,u in manual_shelf_used.items()
        if u > shelf_width_for(s) + 1e-9
    ]

    # SKU-level facing validation across all blocks.
    manual_df["Below_Min_Facings"] = manual_df["Manual_Facings"] < manual_df["Min_Facings"]
    manual_df["Above_Max_Facings"] = manual_df["Manual_Facings"] > manual_df["Hard_Max_Facings"]
    rule_violations = int(
        manual_df["Below_Min_Facings"].sum()
        + manual_df["Above_Max_Facings"].sum()
        + (~manual_blocks["Manual_Physical_Fit"]).sum()
    )
    manual_valid = (len(over_capacity_shelves) == 0) and (rule_violations == 0)

    if view_mode == "Manual":
        if over_capacity_shelves:
            st.error("Manual plan exceeds shelf capacity on: " + ", ".join([
                f"Shelf {s} ({manual_shelf_used[s]:.0f}/{shelf_width_for(s):.0f} cm)"
                for s in over_capacity_shelves
            ]))
        if manual_df["Below_Min_Facings"].any():
            st.warning("Some SKU totals are below Min Facings.")
        if manual_df["Above_Max_Facings"].any():
            st.warning("Some SKU totals are above Hard Max Facings.")
        if (~manual_blocks["Manual_Physical_Fit"]).any():
            st.warning("Some product blocks do not physically fit the Shelf Master dimensions.")
        elif (not strict_dimension_validation) and (~manual_blocks["Manual_Dimension_Advisory"]).any():
            st.info(
                "Some products exceed the fallback depth/height values. "
                "Because no Shelf Master is loaded, this is advisory only and does not invalidate the plan."
            )
        if manual_valid:
            if physical_data_available:
                st.success("Manual plan is physically valid and within executable facing rules.")
            else:
                st.success("Manual plan satisfies facing and fallback-capacity rules. Physical fit is not validated until product dimensions are loaded.")

    # Sales simulation assumptions
    manual_df["Manual_Facing_Delta"] = manual_df["Manual_Facings"] - manual_df["Current_Facings"]
    manual_df["Manual_Facing_Factor"] = (1 + elasticity * manual_df["Manual_Facing_Delta"]).clip(lower=0.75)

    def shelf_attractiveness(shelf_no):
        return max(0.70, 1 - shelf_position_penalty * abs(float(shelf_no) - float(eye_level_shelf)))

    manual_df["Current_Shelf_Attractiveness"] = manual_df["Current_Shelf"].apply(shelf_attractiveness)
    # Manual_Shelf_Attractiveness is already a facing-weighted average across all blocks for the SKU.
    manual_df["Manual_Shelf_Factor"] = (
        manual_df["Manual_Shelf_Attractiveness"]
        / manual_df["Current_Shelf_Attractiveness"].replace(0, 1)
    ).clip(lower=0.85, upper=1.15)
    manual_df["Manual_Projected_Units"] = manual_df["Weekly_Units"] * manual_df["Manual_Facing_Factor"] * manual_df["Manual_Shelf_Factor"]
    manual_df["Manual_Projected_Revenue"] = manual_df["Manual_Projected_Units"] * manual_df["Unit_Price"]
    manual_df["Manual_Projected_Margin"] = manual_df["Manual_Projected_Revenue"] * manual_df["Gross_Margin_Pct"]
    manual_df["Manual_Revenue_Contribution"] = manual_df["Manual_Projected_Revenue"] - manual_df["Weekly_Revenue"]
    manual_df["Manual_Margin_Contribution"] = manual_df["Manual_Projected_Margin"] - manual_df["Weekly_Margin"]
    manual_df["Manual_Stock_Cover_Weeks"] = manual_df["Current_Stock_Units"] / manual_df["Manual_Projected_Units"].replace(0, np.nan)
    manual_df["Manual_Stock_Risk"] = np.where(
        (manual_df["Manual_Facing_Delta"] > 0) & manual_df["Below_Reorder_Point"],
        "Increase with reorder risk",
        np.where(
            (manual_df["Manual_Facing_Delta"] > 0)
            & manual_df["Below_Safety_Stock"]
            & (~manual_df["Stock_Growth_Supported"]),
            "Increase with unsupported stock risk",
            np.where(
                (manual_df["Manual_Facing_Delta"] > 0)
                & manual_df["Below_Safety_Stock"]
                & manual_df["Stock_Growth_Supported"],
                "Increase supported by confirmed inbound",
                "Normal"
            )
        )
    )

    manual_units = manual_df["Manual_Projected_Units"].sum()
    manual_revenue = manual_df["Manual_Projected_Revenue"].sum()
    manual_margin = manual_df["Manual_Projected_Margin"].sum()
    manual_space = float((manual_df["Width_cm"] * manual_df["Manual_Facings"]).sum())
    manual_margin_cm = manual_margin / max(manual_space, 1)
    manual_util = manual_space / total_capacity_cm * 100

    manual_added_space_cm = manual_space - current_space
    manual_incremental_margin = manual_margin - current_margin
    manual_incremental_margin_per_added_cm = (
        manual_incremental_margin / manual_added_space_cm
        if manual_added_space_cm > 0 else np.nan
    )

    # V5.9.69: optimization must never appear to generate a benefit when
    # the rule-constrained facings/projected economics are identical to Current.
    _opt_changed_facings=int((pd.to_numeric(df["Suggested_Facings"],errors="coerce").fillna(0) !=
        pd.to_numeric(df["Current_Facings"],errors="coerce").fillna(0)).sum())
    _opt_changed_shelf_attr=int(((pd.to_numeric(df["Optimized_Shelf_Factor"],errors="coerce") - 1.0).abs() > 1e-9).sum())
    with st.expander("Optimization result — current vs optimized validation",expanded=False):
        st.caption(f"{_opt_changed_facings} SKU facing changes; "
            f"{_opt_changed_shelf_attr} SKU relative shelf-position changes. "
            f"Weekly revenue difference €{proposed_revenue-current_revenue:+,.2f}; "
            f"weekly GP difference €{proposed_margin-current_margin:+,.2f}. "
            "Facing elasticity AND shelf-position effects are explicit scenario assumptions, not realized sales growth.")
        if _opt_changed_facings == 0 and _opt_changed_shelf_attr == 0:
            st.warning("Optimizer returned the current facing and relative shelf-position mix under these shelf, stock and "
                       "merchandising constraints. No invented uplift is displayed. "
                       "Review capacity, target utilization and facing guardrails.")
        elif abs(proposed_revenue-current_revenue)<.01 and abs(proposed_margin-current_margin)<.01:
            st.info("The proposed shelf arrangement differs, but the active financial model "
                    "predicts no material revenue/GP change. Review scenario elasticity and input evidence.")

    # V5.9.72: transparent post-solver diagnostics (read-only, no changed optimization math).
    _opt_explain=explain_planogram_constraints(
        df, proposed_shelves, {i: shelf_width_for(i) for i in range(1, shelf_count+1)},
        optimization_goal, target_utilization_pct, min_incremental_margin_cm,
        protect_low_stock, hard_fill_enabled)
    with st.expander("Why did the optimizer keep or change each SKU? — diagnostic", expanded=False):
        st.caption("Read-only post-placement exclusion signals. Multiple guardrails may apply. "
                   "This is NOT a proof that the chosen allocation is the mathematical global optimum, "
                   "and scenario GP changes are not causal sales forecasts.")
        if not _opt_explain.empty:
            d1,d2,d3=st.columns(3)
            d1.metric("Facing changes",int((_opt_explain["Facing Delta"] != 0).sum()))
            d2.metric("Expiry guardrail signals",int(_opt_explain["Potential Constraints"].str.contains("Expiry safeguard",regex=False).sum()))
            d3.metric("Below-safety stock signals",int(_opt_explain["Potential Constraints"].str.contains("below safety",case=False,regex=False).sum()))
            st.dataframe(_opt_explain, width="stretch", hide_index=True)
            st.download_button("Download optimization diagnostics (.xlsx)",
                data=dataframe_to_xlsx_bytes(_opt_explain,"Optimization Diagnostics"),
                file_name="planogram_optimization_diagnostics.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="v5972_opt_diagnostics_xlsx")
            st.caption("To investigate a blocked increase, check dated expiry evidence, confirmed inbound "
                       "quantity and ETA, maximum facings, shelf widths, and the incremental GP/cm floor. "
                       "Changing a guardrail is a what-if decision, not evidence of achieved sales growth.")

    # Render the TOP KPI dashboard now that Current, Optimized and Manual
    # calculations are all available. The placeholder keeps it at the top.
    with kpi_placeholder.container():
        k1, k2, k3, k4, k5 = st.columns(5)

        if view_mode == "Current":
            k1.metric("Current Weekly Revenue", f"€{current_revenue:,.0f}")
            k2.metric("Current Gross Margin", f"€{current_margin:,.0f}")
            k3.metric("Current Margin / cm", f"€{current_margin_cm:,.2f}")
            k4.metric("Current Utilization", f"{current_util:.1f}%")
            k5.metric("Eye-Level Shelf", f"Shelf {eye_level_shelf}")

        elif view_mode == "Optimized":
            k1.metric("Optimized Weekly Revenue", f"€{proposed_revenue:,.0f}", f"{(proposed_revenue/max(abs(current_revenue),1e-9)-1)*100:+.1f}% vs current")
            k2.metric("Optimized Gross Margin", f"€{proposed_margin:,.0f}", f"{(proposed_margin/max(abs(current_margin),1e-9)-1)*100:+.1f}% vs current")
            k3.metric("Optimized Margin / cm", f"€{proposed_margin_cm:,.2f}", f"{(proposed_margin_cm/max(abs(current_margin_cm),1e-9)-1)*100:+.1f}% vs current")
            k4.metric("Optimized Utilization", f"{proposed_util:.1f}%", f"{proposed_util-current_util:+.1f} pp")
            k5.metric("Eye-Level Shelf", f"Shelf {eye_level_shelf}")
            if _opt_changed_facings == 0 and _opt_changed_shelf_attr == 0:
                st.info(
                    "NO OPTIMIZATION CHANGE: The active stock, shelf, facing and merchandising "
                    "rules returned the Current layout. Revenue and GP changes are therefore €0. "
                    "Open 'Optimization result — current vs optimized validation' for details."
                )
            elif abs(proposed_revenue-current_revenue) < .01 and abs(proposed_margin-current_margin) < .01:
                st.info("The Optimized layout differs, but the active scenario assumptions "
                        "produce no material sales or GP change. No uplift is claimed.")

        else:
            k1.metric("Manual Weekly Revenue", f"€{manual_revenue:,.0f}", f"{(manual_revenue/max(abs(current_revenue),1e-9)-1)*100:+.1f}% vs current")
            k2.metric("Manual Gross Margin", f"€{manual_margin:,.0f}", f"{(manual_margin/max(abs(current_margin),1e-9)-1)*100:+.1f}% vs current")
            k3.metric("Manual Margin / cm", f"€{manual_margin_cm:,.2f}", f"{(manual_margin_cm/max(abs(current_margin_cm),1e-9)-1)*100:+.1f}% vs current")
            k4.metric("Manual Utilization", f"{manual_util:.1f}%", f"{manual_util-current_util:+.1f} pp")
            k5.metric("Plan Status", "Valid" if manual_valid else "INVALID")
            if not manual_valid:
                st.error("Manual plan is not physically feasible. Fix shelf-capacity / facing-rule violations before treating the commercial estimate as an executable plan.")

    m1,m2,m3,m4,m5 = st.columns(5)
    m1.metric("Manual Weekly Revenue", f"€{manual_revenue:,.0f}", f"{(manual_revenue/max(abs(current_revenue),1e-9)-1)*100:+.1f}% vs current")
    m2.metric("Manual Gross Margin", f"€{manual_margin:,.0f}", f"{(manual_margin/max(abs(current_margin),1e-9)-1)*100:+.1f}% vs current")
    m3.metric("Manual Margin / cm", f"€{manual_margin_cm:,.2f}", f"{(manual_margin_cm/max(abs(current_margin_cm),1e-9)-1)*100:+.1f}% vs current")
    m4.metric("Manual Utilization", f"{manual_util:.1f}%", f"{manual_util-current_util:+.1f} pp")
    m5.metric("Plan Status", "Valid" if manual_valid else "Check Rules")

    # V5.8.6 Planogram Calculation Validation. These checks do not alter any business formulas.
    st.markdown("### Calculation Validation")
    _pv1,_pv2,_pv3,_pv4 = st.columns(4)
    _manual_matches_layout = (changed_count == 0)
    _manual_metric_diff = max(abs(manual_revenue-current_revenue), abs(manual_margin-current_margin), abs(manual_util-current_util)) if _manual_matches_layout else 0.0
    _manual_sync_ok = (not _manual_matches_layout) or (_manual_metric_diff <= 0.02)
    _opt_rev_expected = float((pd.to_numeric(df["Projected_Units"], errors="coerce").fillna(0) * pd.to_numeric(df["Unit_Price"], errors="coerce").fillna(0)).sum())
    _opt_margin_expected = float((pd.to_numeric(df["Projected_Revenue"], errors="coerce").fillna(0) * pd.to_numeric(df["Gross_Margin_Pct"], errors="coerce").fillna(0)).sum())
    _opt_rev_diff = abs(proposed_revenue - _opt_rev_expected)
    _opt_margin_diff = abs(proposed_margin - _opt_margin_expected)
    _opt_delta_diff = max(float(abs(df["Revenue_Contribution"].sum() - (proposed_revenue-current_revenue))),
                          float(abs(df["Margin_Contribution"].sum() - (proposed_margin-current_margin))))
    _current_space_expected = float((pd.to_numeric(df["Width_cm"], errors="coerce").fillna(0) * pd.to_numeric(df["Current_Facings"], errors="coerce").fillna(0)).sum())
    _current_space_diff = abs(current_space - _current_space_expected)

    def _plan_validation_box(col, title, ok, detail):
        with col:
            if ok:
                st.success(f"**{title}**  \nPASS  \n{detail}")
            else:
                st.error(f"**{title}**  \nFAIL  \n{detail}")

    if _manual_matches_layout:
        _plan_validation_box(
            _pv1,
            "Manual = Current",
            _manual_sync_ok,
            "0 SKU changes · metrics match" if _manual_sync_ok else f"0 SKU changes but metric diff {_manual_metric_diff:.2f}"
        )
    else:
        with _pv1:
            st.info(
                f"**Manual Modified**  \nINFO  \n{changed_count} SKU change(s) vs Current · Current-sync test not applicable"
            )
    _plan_validation_box(_pv2, "Optimized Revenue", _opt_rev_diff <= 0.02, f"Diff €{_opt_rev_diff:.2f}")
    _plan_validation_box(_pv3, "Optimized Margin", _opt_margin_diff <= 0.02, f"Diff €{_opt_margin_diff:.2f}")
    _plan_validation_box(_pv4, "Current Space", _current_space_diff <= 0.02, f"Diff {_current_space_diff:.2f} cm")
    if _opt_delta_diff > 0.02:
        st.error(f"Optimization total vs SKU contribution mismatch €{_opt_delta_diff:,.2f}. "
                 "Do not use estimated optimization uplift until reconciled.")

    manual_contrib_view = manual_df[[
        "SKU","Product","Current_Shelf","Manual_Shelves","Manual_Block_Count",
        "Current_Facings","Manual_Facings","Manual_Projected_Units",
        "Manual_Revenue_Contribution","Manual_Margin_Contribution",
        "Manual_Stock_Cover_Weeks","Manual_Stock_Risk"
    ]].copy().rename(columns={
        "Manual_Revenue_Contribution": "Revenue Δ vs Current",
        "Manual_Margin_Contribution": "Margin Δ vs Current",
    })
    st.dataframe(manual_contrib_view.style.format({
        "Manual_Projected_Units":"{:,.1f}",
        "Revenue Δ vs Current":"€{:+,.0f}",
        "Margin Δ vs Current":"€{:+,.0f}",
        "Manual_Stock_Cover_Weeks":"{:.2f}"
    }), width="stretch")

    manual_summary_xlsx = dataframe_to_xlsx_bytes(
        manual_contrib_view,
        sheet_name="Manual SKU Summary",
    )
    st.download_button(
        "⬇ Download Manual SKU Summary (.xlsx)",
        data=manual_summary_xlsx,
        file_name=f"{store}_{category}_manual_sku_summary.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"download_manual_sku_summary_{store}_{category}",
    )

    st.info(
        "Use the dedicated .xlsx download buttons for Excel exports. "
        "To prevent confusion, the built-in CSV export control in data tables has been hidden since V5.8.0."
    )

    # Build manual planogram placement from edited shelf/facings.
    def place_manual_planogram(block_frame):
        shelves = {s: [] for s in range(1, int(shelf_count) + 1)}
        used = {s: 0.0 for s in range(1, int(shelf_count) + 1)}
        ordered = block_frame.sort_values(["Manual_Shelf","Manual_Order","SKU","Block_ID"])
        for _, row in ordered.iterrows():
            shelf = int(row["Manual_Shelf"])
            for n in range(max(0, int(row["Manual_Facings"]))):
                item = row.to_dict()
                item["Facing_Number"] = n + 1
                item["Action"] = "Manual"
                shelves[shelf].append(item)
                used[shelf] += float(row["Width_cm"])
        return shelves, used

    manual_shelves, manual_used = place_manual_planogram(manual_blocks)

    # =========================================================
    # SHELF KPI TABLES
    # =========================================================
    def shelf_kpis_current(frame):
        rows = []
        for shelf in range(1, shelf_count + 1):
            sub = frame[frame["Current_Shelf"] == shelf]; used = current_used.get(shelf, 0)
            rows.append([shelf, used, used/shelf_width_for(shelf)*100 if shelf_width_for(shelf) else 0, sub["Weekly_Revenue"].sum(), sub["Weekly_Margin"].sum()])
        return pd.DataFrame(rows, columns=["Shelf","Used_cm","Utilization_Pct","Revenue","Margin"])

    def shelf_kpis_proposed(frame):
        rows = []
        for shelf in range(1, shelf_count + 1):
            unique_skus = list(dict.fromkeys([item["SKU"] for item in proposed_shelves[shelf]]))
            sub = frame[frame["SKU"].isin(unique_skus)]; used = proposed_used.get(shelf, 0)
            rows.append([shelf, used, used/shelf_width_for(shelf)*100 if shelf_width_for(shelf) else 0, sub["Projected_Revenue"].sum(), sub["Projected_Margin"].sum()])
        return pd.DataFrame(rows, columns=["Shelf","Used_cm","Utilization_Pct","Revenue","Margin"])

    current_shelf_kpis = shelf_kpis_current(df); proposed_shelf_kpis = shelf_kpis_proposed(df)

    def shelf_kpis_manual(block_frame, sku_frame):
        rows = []
        sku_rev = sku_frame.set_index(sku_frame["SKU"].astype(str))["Manual_Projected_Revenue"].to_dict()
        sku_margin = sku_frame.set_index(sku_frame["SKU"].astype(str))["Manual_Projected_Margin"].to_dict()

        tmp = block_frame.copy()
        tmp["Block_Weight"] = tmp["Manual_Facings"] * tmp["Manual_Shelf"].apply(shelf_attractiveness)
        sku_weight = tmp.groupby("SKU")["Block_Weight"].sum().replace(0, np.nan)
        tmp["Allocation_Share"] = tmp.apply(
            lambda r: float(r["Block_Weight"]) / float(sku_weight.get(r["SKU"], 1))
            if pd.notna(sku_weight.get(r["SKU"], np.nan)) else 0,
            axis=1
        )
        tmp["Allocated_Revenue"] = tmp.apply(
            lambda r: float(sku_rev.get(str(r["SKU"]), 0)) * float(r["Allocation_Share"]), axis=1
        )
        tmp["Allocated_Margin"] = tmp.apply(
            lambda r: float(sku_margin.get(str(r["SKU"]), 0)) * float(r["Allocation_Share"]), axis=1
        )

        for shelf in range(1, int(shelf_count) + 1):
            sub = tmp[tmp["Manual_Shelf"] == shelf]
            used_cm = manual_used.get(shelf, 0)
            rows.append([
                shelf,
                used_cm,
                used_cm/shelf_width_for(shelf)*100 if shelf_width_for(shelf) else 0,
                sub["Allocated_Revenue"].sum(),
                sub["Allocated_Margin"].sum()
            ])
        return pd.DataFrame(rows, columns=["Shelf","Used_cm","Utilization_Pct","Revenue","Margin"])

    manual_shelf_kpis = shelf_kpis_manual(manual_blocks, manual_df)

    # =========================================================
    # MANUAL PLAN STATUS NOTE
    # =========================================================
    if view_mode == "Manual" and not manual_valid:
        st.warning(
            "The current manual layout contains a shelf-capacity or facing-rule violation. "
            "It is still included in what-if simulation, but should not be treated as executable."
        )

    # =========================================================
    # PLANOGRAM COMMERCIAL IMPACT
    # =========================================================
    st.markdown("---")
    st.markdown("## Planogram Commercial Impact")
    st.caption("This is not a duplicate category dashboard. It shows the commercial effect caused specifically by Current vs Optimized vs Manual planogram choices.")

    # V5.8.0 — robust live rendering for both Optimized and Manual economics.
    # Building the visible table as strings avoids mixed float/NaN Styler rendering
    # that could leave the entire Manual column visually blank in some Streamlit builds.
    def _econ_number(value, *, euro=False, per_cm=False):
        try:
            if value is None or pd.isna(value) or not np.isfinite(float(value)):
                return "n/a"
            v = float(value)
        except Exception:
            return "n/a"

        if euro and per_cm:
            return f"€{v:,.2f}/cm"
        if euro:
            return f"€{v:,.2f}"
        return f"{v:,.2f}"

    manual_incremental_revenue = float(manual_revenue - current_revenue)

    space_economics = pd.DataFrame({
        "Metric": [
            "Added Space vs Current (cm)",
            "Incremental Revenue vs Current",
            "Incremental Margin vs Current",
            "Incremental Margin / Added cm",
        ],
        "Optimized": [
            _econ_number(optimized_added_space_cm) if physical_data_available else "n/a",
            _econ_number(optimized_incremental_revenue, euro=True),
            _econ_number(optimized_incremental_margin, euro=True),
            _econ_number(optimized_incremental_margin_per_added_cm, euro=True, per_cm=True) if physical_data_available else "n/a",
        ],
        "Manual": [
            _econ_number(manual_added_space_cm) if physical_data_available else "n/a",
            _econ_number(manual_incremental_revenue, euro=True),
            _econ_number(manual_incremental_margin, euro=True),
            _econ_number(manual_incremental_margin_per_added_cm, euro=True, per_cm=True) if physical_data_available else "n/a",
        ],
    })
    st.dataframe(space_economics, width="stretch", hide_index=True)
    st.caption(
        "Incremental Margin / Added cm measures the extra gross margin generated by each additional cm "
        "of shelf space versus Current. It is shown as n/a when no extra space is used."
    )
    st.caption(
        "Manual economics update from facing changes and moves between shelves. "
        "Reordering products left/right within the same shelf does not currently change the commercial estimate."
    )
    if optimization_goal == "Balanced Full Shelf":
        if economics_guardrail_passed:
            st.caption(
                f"Final economics guardrail: PASS · minimum €{min_incremental_margin_cm:.2f}/cm"
                + (f" · {economics_trimmed_facings} low-value extra facing(s) trimmed" if economics_trimmed_facings else "")
            )
        else:
            st.warning(
                f"Final economics guardrail could not fully reach €{min_incremental_margin_cm:.2f}/cm "
                "without removing protected/current assortment presence."
            )

    manual_changed_from_current = bool(
        (abs(float(manual_space) - float(current_space)) > 1e-9)
        or (abs(float(manual_revenue) - float(current_revenue)) > 1e-9)
        or (abs(float(manual_margin) - float(current_margin)) > 1e-9)
    )
    if view_mode == "Manual":
        st.caption(
            "Manual commercial state: "
            + ("changed vs Current" if manual_changed_from_current else "matches Current commercially")
        )

    _display_current_margin_cm = current_margin_cm if physical_data_available else np.nan
    _display_proposed_margin_cm = proposed_margin_cm if physical_data_available else np.nan
    _display_manual_margin_cm = manual_margin_cm if physical_data_available else np.nan
    _display_current_space = current_space if physical_data_available else np.nan
    _display_proposed_space = proposed_space if physical_data_available else np.nan
    _display_manual_space = manual_space if physical_data_available else np.nan
    _display_current_util = current_util if physical_data_available else np.nan
    _display_proposed_util = proposed_util if physical_data_available else np.nan
    _display_manual_util = manual_util if physical_data_available else np.nan

    comparison = pd.DataFrame({
        "KPI":["Weekly Units","Weekly Revenue","Gross Margin","Margin / cm","Space Used (cm)","Space Utilization"],
        "Current":[current_units,current_revenue,current_margin,_display_current_margin_cm,_display_current_space,_display_current_util],
        "Optimized":[proposed_units,proposed_revenue,proposed_margin,_display_proposed_margin_cm,_display_proposed_space,_display_proposed_util],
        "Manual":[manual_units,manual_revenue,manual_margin,_display_manual_margin_cm,_display_manual_space,_display_manual_util],
    })
    comparison["Optimized Change %"] = [
        (proposed_units/current_units-1)*100 if current_units else 0,
        (proposed_revenue/max(abs(current_revenue),1e-9)-1)*100 if current_revenue else 0,
        (proposed_margin/max(abs(current_margin),1e-9)-1)*100 if current_margin else 0,
        (proposed_margin_cm/max(abs(current_margin_cm),1e-9)-1)*100 if current_margin_cm else 0,
        (proposed_space/current_space-1)*100 if current_space else 0,
        proposed_util-current_util
    ]
    comparison["Manual Change %"] = [
        (manual_units/current_units-1)*100 if current_units else 0,
        (manual_revenue/max(abs(current_revenue),1e-9)-1)*100 if current_revenue else 0,
        (manual_margin/max(abs(current_margin),1e-9)-1)*100 if current_margin else 0,
        (manual_margin_cm/max(abs(current_margin_cm),1e-9)-1)*100 if current_margin_cm else 0,
        (manual_space/current_space-1)*100 if current_space else 0,
        manual_util-current_util
    ]

    # V5.9.1 adds selectable Forecast vs Actual history windows; planogram/inventory formulas remain unchanged.
    # These values are derived from the already-calculated Current / Optimized / Manual KPIs;
    # no commercial formulas or optimizer logic are changed here.
    def _commercial_delta_text(kpi, value):
        v = float(value)
        if kpi == "Weekly Units":
            return f"{v:+,.2f} units"
        if kpi in ("Weekly Revenue", "Gross Margin"):
            return f"{v:+,.2f} €"
        if kpi == "Margin / cm":
            return f"{v:+,.2f} €/cm"
        if kpi == "Space Used (cm)":
            return f"{v:+,.2f} cm"
        if kpi == "Space Utilization":
            return f"{v:+,.2f} pp"
        return f"{v:+,.2f}"

    optimized_delta_values = [
        proposed_units-current_units,
        proposed_revenue-current_revenue,
        proposed_margin-current_margin,
        proposed_margin_cm-current_margin_cm,
        proposed_space-current_space,
        proposed_util-current_util,
    ]
    manual_delta_values = [
        manual_units-current_units,
        manual_revenue-current_revenue,
        manual_margin-current_margin,
        manual_margin_cm-current_margin_cm,
        manual_space-current_space,
        manual_util-current_util,
    ]
    comparison["Optimized Δ"] = [
        _commercial_delta_text(kpi, val) for kpi, val in zip(comparison["KPI"], optimized_delta_values)
    ]
    comparison["Manual Δ"] = [
        _commercial_delta_text(kpi, val) for kpi, val in zip(comparison["KPI"], manual_delta_values)
    ]
    if not physical_data_available:
        _physical_rows = comparison["KPI"].isin(["Margin / cm","Space Used (cm)","Space Utilization"])
        comparison.loc[_physical_rows, ["Optimized Change %","Manual Change %"]] = np.nan
        comparison.loc[_physical_rows, ["Optimized Δ","Manual Δ"]] = "n/a"

    # Keep a clean decision order: values first, then percent and absolute deltas.
    comparison = comparison[[
        "KPI", "Current", "Optimized", "Manual",
        "Optimized Change %", "Optimized Δ",
        "Manual Change %", "Manual Δ"
    ]]

    commercial_analysis_xlsx = dataframe_to_xlsx_bytes(comparison, sheet_name="Commercial Analysis")
    st.download_button(
        "⬇ Download Commercial Analysis (.xlsx)",
        data=commercial_analysis_xlsx,
        file_name=f"{store}_{category}_commercial_analysis.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"download_commercial_analysis_{store}_{category}",
    )

    def _signed_change_style(v):
        """Presentation-only color standard used for Commercial deltas.
        Green = positive, red = negative, grey = neutral.
        Accepts both numeric percentages and formatted absolute-delta strings.
        """
        try:
            if isinstance(v, str):
                text = v.strip().replace(",", "")
                # Delta strings start with an explicit + / - from _commercial_delta_text.
                if text.startswith("+"):
                    x = 1.0
                elif text.startswith("-"):
                    x = -1.0
                else:
                    x = 0.0
            else:
                x = float(v)
        except Exception:
            return ""
        if x > 1e-9:
            return "color: #15803d; font-weight: 700; background-color: #f0fdf4;"
        if x < -1e-9:
            return "color: #b91c1c; font-weight: 700; background-color: #fef2f2;"
        return "color: #64748b; background-color: #f8fafc;"

    comparison_style = comparison.style.format({
        "Current":"{:,.2f}",
        "Optimized":"{:,.2f}",
        "Manual":"{:,.2f}",
        "Optimized Change %":"{:+.2f}%",
        "Manual Change %":"{:+.2f}%",
    }).map(
        _signed_change_style,
        subset=["Optimized Change %", "Optimized Δ", "Manual Change %", "Manual Δ"]
    )
    st.dataframe(comparison_style, width="stretch", hide_index=True)

    # =========================================================
    # SKU SPACE PRODUCTIVITY & IMPACT — V5.9.22
    # SKU-level shelf return. Uses real product width only; never treats fallback
    # dimensions as genuine physical productivity when dimensions are unavailable.
    # =========================================================
    st.markdown("### SKU Space Productivity & Impact")
    st.caption(
        "Shows how much weekly revenue and gross margin each SKU generates per cm of shelf space. "
        "The selected plan is compared directly with Current, so facing changes can be judged SKU by SKU."
    )

    if not physical_data_available:
        st.info(
            "SKU Revenue/cm and Margin/cm require product width data. Commercial, forecast, inventory and facing recommendations "
            "continue to work without dimensions; cm-based productivity will activate when product dimensions are loaded."
        )
    else:
        _sku_space = df[[
            "SKU","Product","Brand","Width_cm","Current_Facings","Weekly_Revenue","Weekly_Margin",
            "Suggested_Facings","Projected_Revenue","Projected_Margin"
        ]].copy()

        _manual_space_cols = manual_df[[
            "SKU","Manual_Facings","Manual_Projected_Revenue","Manual_Projected_Margin"
        ]].copy()
        _sku_space = _sku_space.merge(_manual_space_cols, on="SKU", how="left")

        # Current metrics
        _sku_space["Current_Space_cm"] = _sku_space["Width_cm"] * _sku_space["Current_Facings"]
        _sku_space["Current_Revenue_per_cm"] = np.where(
            _sku_space["Current_Space_cm"] > 0,
            _sku_space["Weekly_Revenue"] / _sku_space["Current_Space_cm"],
            np.nan,
        )
        _sku_space["Current_Margin_per_cm"] = np.where(
            _sku_space["Current_Space_cm"] > 0,
            _sku_space["Weekly_Margin"] / _sku_space["Current_Space_cm"],
            np.nan,
        )

        # Selected-plan metrics reuse the exact commercial scenario already calculated above.
        if view_mode == "Optimized":
            _sku_space["Plan_Facings"] = _sku_space["Suggested_Facings"]
            _sku_space["Plan_Revenue"] = _sku_space["Projected_Revenue"]
            _sku_space["Plan_Margin"] = _sku_space["Projected_Margin"]
        elif view_mode == "Manual":
            _sku_space["Plan_Facings"] = _sku_space["Manual_Facings"].fillna(_sku_space["Current_Facings"])
            _sku_space["Plan_Revenue"] = _sku_space["Manual_Projected_Revenue"].fillna(_sku_space["Weekly_Revenue"])
            _sku_space["Plan_Margin"] = _sku_space["Manual_Projected_Margin"].fillna(_sku_space["Weekly_Margin"])
        else:
            _sku_space["Plan_Facings"] = _sku_space["Current_Facings"]
            _sku_space["Plan_Revenue"] = _sku_space["Weekly_Revenue"]
            _sku_space["Plan_Margin"] = _sku_space["Weekly_Margin"]

        _sku_space["Plan_Space_cm"] = _sku_space["Width_cm"] * _sku_space["Plan_Facings"]
        _sku_space["Plan_Revenue_per_cm"] = np.where(
            _sku_space["Plan_Space_cm"] > 0,
            _sku_space["Plan_Revenue"] / _sku_space["Plan_Space_cm"],
            np.nan,
        )
        _sku_space["Plan_Margin_per_cm"] = np.where(
            _sku_space["Plan_Space_cm"] > 0,
            _sku_space["Plan_Margin"] / _sku_space["Plan_Space_cm"],
            np.nan,
        )
        _sku_space["Margin_per_cm_Delta"] = _sku_space["Plan_Margin_per_cm"] - _sku_space["Current_Margin_per_cm"]
        _sku_space["Revenue_Delta"] = _sku_space["Plan_Revenue"] - _sku_space["Weekly_Revenue"]
        _sku_space["Margin_Delta"] = _sku_space["Plan_Margin"] - _sku_space["Weekly_Margin"]

        _sku_space_show = _sku_space[[
            "SKU","Product","Brand","Width_cm","Current_Facings","Plan_Facings",
            "Current_Space_cm","Plan_Space_cm",
            "Current_Revenue_per_cm","Plan_Revenue_per_cm",
            "Current_Margin_per_cm","Plan_Margin_per_cm","Margin_per_cm_Delta",
            "Revenue_Delta","Margin_Delta"
        ]].copy()
        # Current-vs-Current still shows both baselines for transparency, but labels
        # MUST be unique for Pandas Styler and Excel exports. Optimized/Manual labels
        # remain unchanged from V5.9.70.
        _plan_col_prefix = "Selected Current" if view_mode == "Current" else view_mode
        _plan_facings_lbl = f"{_plan_col_prefix} Facings"
        _plan_space_lbl = f"{_plan_col_prefix} Space cm"
        _plan_revenue_lbl = f"{_plan_col_prefix} Revenue/cm"
        _plan_margin_lbl = f"{_plan_col_prefix} Margin/cm"
        _sku_space_show = _sku_space_show.rename(columns={
            "Width_cm":"Width cm",
            "Current_Facings":"Current Facings",
            "Plan_Facings":_plan_facings_lbl,
            "Current_Space_cm":"Current Space cm",
            "Plan_Space_cm":_plan_space_lbl,
            "Current_Revenue_per_cm":"Current Revenue/cm",
            "Plan_Revenue_per_cm":_plan_revenue_lbl,
            "Current_Margin_per_cm":"Current Margin/cm",
            "Plan_Margin_per_cm":_plan_margin_lbl,
            "Margin_per_cm_Delta":"Margin/cm Δ",
            "Revenue_Delta":"Revenue Δ",
            "Margin_Delta":"Margin Δ",
        })

        # Put the SKUs with the largest absolute space-productivity change first.
        _sku_space_show["_sort"] = pd.to_numeric(_sku_space_show["Margin/cm Δ"], errors="coerce").abs()
        _sku_space_show = _sku_space_show.sort_values("_sort", ascending=False).drop(columns=["_sort"])

        _sku_space_xlsx = dataframe_to_xlsx_bytes(_sku_space_show, sheet_name="SKU Space Productivity")
        st.download_button(
            "⬇ Download SKU Space Productivity (.xlsx)",
            data=_sku_space_xlsx,
            file_name=f"{store}_{category}_{view_mode.lower()}_sku_space_productivity.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"download_sku_space_productivity_{store}_{category}_{view_mode}",
        )

        st.dataframe(
            _sku_space_show.style.format({
                "Width cm":"{:.1f}",
                "Current Facings":"{:.0f}",
                _plan_facings_lbl:"{:.0f}",
                "Current Space cm":"{:.1f}",
                _plan_space_lbl:"{:.1f}",
                "Current Revenue/cm":"€{:,.2f}",
                _plan_revenue_lbl:"€{:,.2f}",
                "Current Margin/cm":"€{:,.2f}",
                _plan_margin_lbl:"€{:,.2f}",
                "Margin/cm Δ":"€{:+,.2f}",
                "Revenue Δ":"€{:+,.2f}",
                "Margin Δ":"€{:+,.2f}",
            }).map(
                _signed_change_style,
                subset=["Margin/cm Δ","Revenue Δ","Margin Δ"]
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Revenue/cm = weekly SKU revenue ÷ SKU shelf cm. Margin/cm = weekly SKU gross margin ÷ SKU shelf cm. "
            "A higher total margin can still come with lower Margin/cm if the SKU receives proportionally more shelf space."
        )

    # Decision summary uses the exact KPI values already shown above.
    plans = {
        "Current": {"margin": float(current_margin), "margin_cm": float(current_margin_cm), "revenue": float(current_revenue)},
        "Optimized": {"margin": float(proposed_margin), "margin_cm": float(proposed_margin_cm), "revenue": float(proposed_revenue)},
        "Manual": {"margin": float(manual_margin), "margin_cm": float(manual_margin_cm), "revenue": float(manual_revenue)},
    }
    best_total_margin_plan = max(plans, key=lambda p: plans[p]["margin"])
    best_space_efficiency_plan = max(plans, key=lambda p: plans[p]["margin_cm"])

    st.markdown("### Commercial Decision Summary")
    _d1, _d2, _d3, _d4 = st.columns(4)
    _d1.metric("Best Total Margin", best_total_margin_plan, f"€{plans[best_total_margin_plan]['margin']:,.2f}/week")
    if physical_data_available:
        _d2.metric("Best Margin / cm", best_space_efficiency_plan, f"€{plans[best_space_efficiency_plan]['margin_cm']:,.2f}/cm")
    else:
        _d2.metric("Best Margin / cm", "n/a", "dimensions required")
    _d3.metric("Optimized Margin Δ", f"€{optimized_incremental_margin:+,.2f}", f"{comparison.loc[comparison['KPI']=='Gross Margin','Optimized Change %'].iloc[0]:+.2f}% vs Current")
    _d4.metric("Manual Margin Δ", f"€{manual_incremental_margin:+,.2f}", f"{comparison.loc[comparison['KPI']=='Gross Margin','Manual Change %'].iloc[0]:+.2f}% vs Current")

    if physical_data_available:
        if optimized_added_space_cm > 1e-9:
            st.caption(
                f"Optimized uses {optimized_added_space_cm:+.2f} cm vs Current and generates "
                f"€{optimized_incremental_margin:+,.2f} weekly gross margin, equivalent to "
                f"{_econ_number(optimized_incremental_margin_per_added_cm, euro=True, per_cm=True)} on added space."
            )
        elif abs(optimized_added_space_cm) <= 1e-9:
            st.caption(
                f"Optimized is space-neutral vs Current and changes weekly gross margin by "
                f"€{optimized_incremental_margin:+,.2f}."
            )
        else:
            st.caption(
                f"Optimized uses {optimized_added_space_cm:.2f} cm less than Current while changing weekly gross margin by "
                f"€{optimized_incremental_margin:+,.2f}."
            )

        if manual_added_space_cm > 1e-9:
            st.caption(
                f"Manual uses {manual_added_space_cm:+.2f} cm vs Current and changes weekly gross margin by "
                f"€{manual_incremental_margin:+,.2f}."
            )
        elif abs(manual_added_space_cm) <= 1e-9:
            st.caption(
                f"Manual is space-neutral vs Current and changes weekly gross margin by "
                f"€{manual_incremental_margin:+,.2f}."
            )
        else:
            st.caption(
                f"Manual uses {abs(manual_added_space_cm):,.2f} cm less than Current and changes weekly gross margin by "
                f"€{manual_incremental_margin:+,.2f}; Margin/cm is €{manual_margin_cm:,.2f}."
            )
    else:
        st.caption(
            "Physical space commentary is suppressed in Commercial Planogram Mode. Revenue, gross margin and stock impact remain active; "
            "load product dimensions before using cm-based conclusions."
        )

    st.caption(f"{scenario} scenario uses an estimated {elasticity:.1%} unit-sales response per facing change. This is a planning estimate, not a guaranteed forecast.")

    # =========================================================
    # PLANOGRAM STOCK IMPACT — V5.9.22
    # Uses the validated Forecast -> Inventory baseline. No duplicate forecast engine.
    # =========================================================
    st.markdown("### Planogram Stock Impact")
    st.caption(
        "The selected inventory forecast level is reused from Forecast → Inventory. "
        "Planogram sales-response factors are applied to that baseline to show how facing changes affect target stock and recommended orders."
    )
    _plan_base_bridge = _build_forecast_inventory_bridge(
        df, history_raw, store, category, inventory_forecast_level,
        service_level_target, safety_stock_method,
        planning_min_stock_weeks, planning_target_stock_weeks, planning_max_stock_weeks,
        use_inbound=use_inbound_planning, protect_oos_flag=protect_from_oos,
    )
    _plan_stock_all = _build_planogram_stock_impact(df, _plan_base_bridge, df, manual_df)

    if _plan_stock_all.empty:
        st.warning("Planogram stock impact is unavailable because no forecast/inventory baseline could be built.")
        planogram_stock_impact_xlsx = b""
    else:
        _selected_plan = view_mode
        _psi = _plan_stock_all[_plan_stock_all["Plan"] == _selected_plan].copy()
        _psi_current = _plan_stock_all[_plan_stock_all["Plan"] == "Current"].copy()
        _base_order_total=float(_psi_current["Recommended_Order"].sum()) if len(_psi_current) else 0.0
        _base_target_total=float(_psi_current["Target_Stock"].sum()) if len(_psi_current) else 0.0
        _order_total=float(_psi["Recommended_Order"].sum())
        _target_total=float(_psi["Target_Stock"].sum())
        _risk_count=int(_psi["Stock_Support"].isin(["Additional Order Required","Stock Risk"]).sum())

        _ps1,_ps2,_ps3,_ps4,_ps5 = st.columns(5)
        _ps1.metric(f"{_selected_plan} Forecast Demand", f"{_psi['Forecast_Weekly_Demand'].sum():,.0f} units/wk")
        _ps2.metric("Target Stock", f"{_target_total:,.0f} units", f"{_target_total-_base_target_total:+,.0f} vs Current")
        _ps3.metric("Recommended Order", f"{_order_total:,.0f} units", f"{_order_total-_base_order_total:+,.0f} vs Current")
        _ps4.metric("Stock-Risk SKUs", f"{_risk_count} SKU")
        _ps5.metric("Forecast Level", str(inventory_forecast_level).split(" - ")[0])

        _psi_show=_psi[[
            "SKU","Product","Current_Facings","Plan_Facings","Forecast_Weekly_Demand","Forecast_Demand_Delta",
            "Target_Stock","Target_Stock_Delta","Projected_Stock_After_ETA","Recommended_Order","Order_Delta_vs_Current","Stock_Support"
        ]].copy()
        st.dataframe(_psi_show.style.format({
            "Current_Facings":"{:.0f}","Plan_Facings":"{:.0f}","Forecast_Weekly_Demand":"{:,.1f}",
            "Forecast_Demand_Delta":"{:+,.1f}","Target_Stock":"{:,.1f}","Target_Stock_Delta":"{:+,.1f}",
            "Projected_Stock_After_ETA":"{:,.1f}","Recommended_Order":"{:,.0f}","Order_Delta_vs_Current":"{:+,.0f}",
        }),width="stretch",hide_index=True)
        planogram_stock_impact_xlsx=dataframe_to_xlsx_bytes(_psi_show,"Planogram Stock Impact")
        st.download_button("⬇ Download Planogram Stock Impact (.xlsx)",data=planogram_stock_impact_xlsx,
                           file_name=f"{store}_{category}_{_selected_plan.lower()}_planogram_stock_impact.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           key=f"download_plan_stock_{store}_{category}_{_selected_plan}")
        st.caption(
            "This is a scenario consequence, not a new forecast model: the planogram unit-response factor scales the validated forecast-inventory baseline. "
            "Changing P50/P80/P95 changes the inventory baseline; changing facings changes the planogram demand factor."
        )

    st.markdown("### Optimized SKU Impact")
    top_contrib = df[[
        "SKU","Product","Brand","Current_Facings","Suggested_Facings","Facing_Delta",
        "Revenue_Contribution","Margin_Contribution","Strategic_Priority","Stock_Growth_Supported","Action","Reason"
    ]].copy()
    if not _plan_stock_all.empty:
        _opt_stock_merge = _plan_stock_all[_plan_stock_all["Plan"]=="Optimized"][[
            "SKU","Forecast_Weekly_Demand","Recommended_Order","Order_Delta_vs_Current","Stock_Support"
        ]].copy()
        top_contrib = top_contrib.merge(_opt_stock_merge,on="SKU",how="left")
    top_contrib = top_contrib.sort_values("Margin_Contribution", ascending=False)

    top_contrib_xlsx = dataframe_to_xlsx_bytes(
        top_contrib,
        sheet_name="Optimized SKU Impact"
    )

    with st.container(border=True):
        dl_left, dl_right = st.columns([4, 1])
        with dl_left:
            st.markdown("**Excel Export — Top SKU Contributors**")
            st.caption("This is a true .xlsx file; it will open in separate Excel columns.")
        with dl_right:
            st.download_button(
                "⬇ DOWNLOAD XLSX",
                data=top_contrib_xlsx,
                file_name=f"{store}_{category}_optimized_sku_impact.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"download_top_contrib_verify_{store}_{category}",
                use_container_width=True,
            )

    st.dataframe(
        top_contrib.style.format({
            "Current_Facings":"{:.0f}","Suggested_Facings":"{:.0f}","Facing_Delta":"{:+.0f}",
            "Revenue_Contribution":"€{:+,.0f}","Margin_Contribution":"€{:+,.0f}",
            "Strategic_Priority":"{:.2f}","Forecast_Weekly_Demand":"{:,.1f}",
            "Recommended_Order":"{:,.0f}","Order_Delta_vs_Current":"{:+,.0f}"
        }),
        width="stretch"
    )


    # =========================================================
    # PLANOGRAM WORKSPACE CLEANUP — V5.9.22
    # Inventory and supplier detail are intentionally NOT rendered here.
    # The dataframes below are retained only for backward-compatible Excel exports.
    # Detailed inventory belongs to Commercial Intelligence; supplier/capital detail
    # belongs to Supplier / JBP.
    # =========================================================
    inventory_table = df[[
        "SKU","Product","Brand","Supplier","Payment_Term_Days","Weekly_Units",
        "Current_Stock_Units","On_Order_Qty","ETA_Date","Days_To_ETA",
        "Expected_Units_Until_ETA","Projected_Stock_Before_ETA","Projected_Stock_After_ETA",
        "Projected_Stock_Cover_Weeks","Inbound_Status","Stock_Growth_Supported",
        "Expected_Weekly_Demand","Dynamic_Safety_Stock","Dynamic_Reorder_Point","Dynamic_Min_Stock","Dynamic_Target_Stock","Dynamic_Max_Stock","Supply_Action",
        "Unit_Cost","Current_Stock_Value","Safety_Stock_Units","Reorder_Point_Units",
        "Stock_Cover_Weeks","Days_To_Sell_Current_Stock","Cash_Gap_Days","Target_Stock_Units",
        "Excess_Stock_Units","Excess_Stock_Value","Best_Before_Date","Days_To_Expiry","Expiry_Risk",
        "At_Risk_Expiry_Units","At_Risk_Expiry_Value","Inventory_Status","Supplier_Term_Status"
    ]].copy()
    inventory_xlsx = dataframe_to_xlsx_bytes(inventory_table, sheet_name="Inventory Analysis")

    supplier_sku_table = df[[
        "SKU","Product","Brand","Supplier","Payment_Term_Days",
        "Current_Stock_Value","Stock_Cover_Weeks","Days_To_Sell_Current_Stock",
        "Cash_Gap_Days","Supplier_Funded_Days","Post_Payment_Exposure_Days",
        "Gross_Margin_Payback_Days","Required_Term_For_Margin_Payback",
        "Margin_Payback_Term_Gap","GMROII_Proxy","Supplier_Term_Status"
    ]].copy()
    working_capital_xlsx = dataframe_to_xlsx_bytes(supplier_sku_table, sheet_name="Working Capital")

    def weighted_avg(group, value_col, weight_col="Current_Stock_Value"):
        weights = group[weight_col].clip(lower=0)
        vals = group[value_col].fillna(0)
        if weights.sum() > 0:
            return float(np.average(vals, weights=weights))
        return float(vals.mean()) if len(vals) else 0.0

    supplier_rows = []
    for supplier, g in df.groupby("Supplier", dropna=False):
        inv_value = float(g["Current_Stock_Value"].sum())
        weekly_margin = float(g["Weekly_Margin"].sum())
        supplier_rows.append({
            "Supplier": supplier,
            "SKU_Count": int(g["SKU"].nunique()),
            "Inventory_Value": inv_value,
            "Weekly_Revenue": float(g["Weekly_Revenue"].sum()),
            "Weekly_Margin": weekly_margin,
            "Weighted_Payment_Term_Days": weighted_avg(g, "Payment_Term_Days"),
            "Weighted_Sell_Through_Days": weighted_avg(g, "Days_To_Sell_Current_Stock"),
            "Weighted_Cash_Gap_Days": weighted_avg(g, "Cash_Gap_Days"),
            "Required_Term_For_Margin_Payback": weighted_avg(g, "Gross_Margin_Payback_Days"),
            "GMROII_Proxy": ((weekly_margin * 52.0) / inv_value) if inv_value > 0 else np.nan
        })
    supplier_summary = pd.DataFrame(supplier_rows)
    supplier_summary["Term_Coverage"] = np.where(
        supplier_summary["Weighted_Cash_Gap_Days"] <= 0,
        "Terms cover sell-through", "Cash exposure after payment"
    )
    supplier_summary_xlsx = dataframe_to_xlsx_bytes(supplier_summary, sheet_name="Supplier Summary")

    # =========================================================
    # DETAIL TABS
    # =========================================================
    st.markdown("---")
    detail1, detail2, detail3 = st.tabs(["Shelf Performance","Facing Recommendations","Contribution Breakdown"])
    with detail1:
        if physical_data_available:
            shelf_perf = pd.concat([current_shelf_kpis.assign(Plan="Current"), proposed_shelf_kpis.assign(Plan="Optimized"), manual_shelf_kpis.assign(Plan="Manual")], ignore_index=True)
            st.dataframe(shelf_perf.style.format({"Used_cm":"{:.0f}","Utilization_Pct":"{:.1f}%","Revenue":"€{:,.0f}","Margin":"€{:,.0f}"}), width="stretch")
        else:
            st.info("Shelf Performance in cm is hidden in Commercial Planogram Mode because reliable product dimensions are not available.")
    with detail2:
        analysis_df = df[["SKU","Product","Brand","Weekly_Units","Weekly_Revenue","Weekly_Margin","Stock_Cover_Weeks","Inventory_Status","Current_Facings","Suggested_Facings","Current_Shelf","Suggested_Shelf","Strategic_Priority","Action","Reason","Placement_Reason","Recommendation_Score"]].copy()
        st.dataframe(analysis_df.style.format({"Weekly_Revenue":"€{:,.0f}","Weekly_Margin":"€{:,.0f}","Stock_Cover_Weeks":"{:.2f}","Strategic_Priority":"{:.2f}","Recommendation_Score":"{:.2f}"}), width="stretch")
    with detail3:
        contrib = df[["SKU","Product","Facing_Delta","Revenue_Contribution","Margin_Contribution","Action","Reason"]].copy().sort_values("Margin_Contribution", ascending=False)
        st.dataframe(contrib.style.format({"Revenue_Contribution":"€{:+,.0f}","Margin_Contribution":"€{:+,.0f}"}), width="stretch")

    # =========================================================
    # EXCEL EXPORT
    # =========================================================
    def build_excel_export():
        output = BytesIO()
        with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
            workbook = writer.book
            header_fmt = workbook.add_format({"bold":True,"font_color":"white","bg_color":"#1F4E78","border":1,"align":"center","valign":"vcenter"})
            money_fmt = workbook.add_format({"num_format":'€#,##0.00'}); wrap_fmt = workbook.add_format({"text_wrap":True,"valign":"top"})

            sku_cols = ["Source_File","Store","Category","SKU","Product","Brand","Supplier","Payment_Term_Days","Width_cm","Depth_cm","Height_cm","Weekly_Units","Unit_Price","Gross_Margin_Pct","Unit_Cost","Current_Stock_Units","Safety_Stock_Units","Lead_Time_Days","Target_Stock_Weeks","Best_Before_Date","Current_Stock_Value","Reorder_Point_Units","Stock_Cover_Weeks","Excess_Stock_Units","Excess_Stock_Value","Days_To_Expiry","Expiry_Risk","At_Risk_Expiry_Value","Inventory_Status","Days_To_Sell_Current_Stock","Cash_Gap_Days","Supplier_Funded_Days","Post_Payment_Exposure_Days","Gross_Margin_Payback_Days","Required_Term_For_Margin_Payback","Margin_Payback_Term_Gap","GMROII_Proxy","Supplier_Term_Status","Current_Facings","Suggested_Facings","Current_Shelf","Suggested_Shelf","Action","Reason","Placement_Reason","Recommendation_Score","Incremental_Margin_per_cm","Smart_Fill_Value","Projected_Units","Projected_Revenue","Projected_Margin","Revenue_Contribution","Margin_Contribution","On_Order_Qty","ETA_Date","Days_To_ETA","Projected_Stock_Before_ETA","Projected_Stock_After_ETA","Projected_Stock_Cover_Weeks","Inbound_Status","Stock_Growth_Supported","Physically_Fits","Current_Dimension_Warning"]
            sku_export = df[sku_cols].copy(); sku_export.to_excel(writer, sheet_name="SKU Analysis", index=False)
            ws = writer.sheets["SKU Analysis"]
            for c,v in enumerate(sku_export.columns): ws.write(0,c,v,header_fmt)
            ws.freeze_panes(1,0); ws.autofilter(0,0,len(sku_export),len(sku_export.columns)-1); ws.set_column(0,len(sku_export.columns)-1,14); ws.set_column(3,4,22); ws.set_column(31,32,34,wrap_fmt)

            comparison.to_excel(writer, sheet_name="Plan Comparison", index=False)
            ws2 = writer.sheets["Plan Comparison"]
            for c,v in enumerate(comparison.columns): ws2.write(0,c,v,header_fmt)
            ws2.set_column("A:A",24); ws2.set_column("B:E",18); ws2.freeze_panes(1,0)

            if "_plan_stock_all" in globals() and isinstance(_plan_stock_all, pd.DataFrame) and not _plan_stock_all.empty:
                _plan_stock_all.to_excel(writer, sheet_name="Planogram Stock Impact", index=False)
                wsp = writer.sheets["Planogram Stock Impact"]
                for c,v in enumerate(_plan_stock_all.columns): wsp.write(0,c,v,header_fmt)
                wsp.freeze_panes(1,0); wsp.autofilter(0,0,len(_plan_stock_all),len(_plan_stock_all.columns)-1)
                wsp.set_column(0,len(_plan_stock_all.columns)-1,18)

            inventory_table.to_excel(writer, sheet_name="Inventory Analysis", index=False)
            ws3 = writer.sheets["Inventory Analysis"]
            for c,v in enumerate(inventory_table.columns): ws3.write(0,c,v,header_fmt)
            ws3.freeze_panes(1,0); ws3.autofilter(0,0,len(inventory_table),len(inventory_table.columns)-1); ws3.set_column(0,len(inventory_table.columns)-1,16); ws3.set_column(1,3,24)

            supplier_sku_table.to_excel(writer, sheet_name="Working Capital", index=False)
            wsw = writer.sheets["Working Capital"]
            for c,v in enumerate(supplier_sku_table.columns): wsw.write(0,c,v,header_fmt)
            wsw.freeze_panes(1,0); wsw.autofilter(0,0,len(supplier_sku_table),len(supplier_sku_table.columns)-1)
            wsw.set_column(0,len(supplier_sku_table.columns)-1,18); wsw.set_column("B:D",24)

            supplier_summary.to_excel(writer, sheet_name="Supplier Summary", index=False)
            wss = writer.sheets["Supplier Summary"]
            for c,v in enumerate(supplier_summary.columns): wss.write(0,c,v,header_fmt)
            wss.freeze_panes(1,0); wss.autofilter(0,0,len(supplier_summary),len(supplier_summary.columns)-1)
            wss.set_column(0,len(supplier_summary.columns)-1,20)

            shelf_export = pd.concat([current_shelf_kpis.assign(Plan="Current"), proposed_shelf_kpis.assign(Plan="Optimized"), manual_shelf_kpis.assign(Plan="Manual")], ignore_index=True)[["Plan","Shelf","Used_cm","Utilization_Pct","Revenue","Margin"]]
            shelf_export.to_excel(writer, sheet_name="Shelf Performance", index=False)
            ws4 = writer.sheets["Shelf Performance"]
            for c,v in enumerate(shelf_export.columns): ws4.write(0,c,v,header_fmt)
            ws4.set_column("A:F",16); ws4.freeze_panes(1,0)

            rec_export = df[["SKU","Product","Brand","Inventory_Status","Current_Facings","Suggested_Facings","Current_Shelf","Suggested_Shelf","Action","Reason","Placement_Reason","Recommendation_Score"]].copy()
            rec_export.to_excel(writer, sheet_name="Recommendations", index=False)
            ws5 = writer.sheets["Recommendations"]
            for c,v in enumerate(rec_export.columns): ws5.write(0,c,v,header_fmt)
            ws5.set_column("A:L",16); ws5.set_column("B:B",24); ws5.set_column("J:K",36,wrap_fmt); ws5.freeze_panes(1,0)

            # V5.8.0 — Manual export follows the block architecture.
            # Manual_Order belongs to manual_blocks, not the SKU-level manual_df.
            manual_block_export = manual_blocks[[
                "Block_ID","SKU","Product","Brand","Manual_Shelf","Manual_Order",
                "Manual_Facings","Width_cm","Min_Facings","Max_Facings","Hard_Max_Facings"
            ]].copy()

            manual_block_export["Block_Used_cm"] = (
                manual_block_export["Width_cm"] * manual_block_export["Manual_Facings"]
            )

            # Allocate SKU-level commercial estimates back to physical blocks
            # using each block's share of the SKU's total manual facings.
            _sku_totals = manual_df.set_index("SKU")[[
                "Current_Shelf","Current_Facings","Manual_Facings",
                "Manual_Projected_Units","Manual_Projected_Revenue","Manual_Projected_Margin",
                "Manual_Revenue_Contribution","Manual_Margin_Contribution",
                "Manual_Stock_Cover_Weeks","Manual_Stock_Risk"
            ]].copy()

            manual_block_export["SKU_Total_Manual_Facings"] = manual_block_export["SKU"].map(
                _sku_totals["Manual_Facings"].to_dict()
            ).fillna(0)

            manual_block_export["Block_Facing_Share"] = np.where(
                manual_block_export["SKU_Total_Manual_Facings"] > 0,
                manual_block_export["Manual_Facings"] / manual_block_export["SKU_Total_Manual_Facings"],
                0
            )

            for _src, _dst in [
                ("Manual_Projected_Units","Block_Projected_Units"),
                ("Manual_Projected_Revenue","Block_Projected_Revenue"),
                ("Manual_Projected_Margin","Block_Projected_Margin"),
                ("Manual_Revenue_Contribution","Block_Revenue_Contribution"),
                ("Manual_Margin_Contribution","Block_Margin_Contribution"),
            ]:
                _map = _sku_totals[_src].to_dict()
                manual_block_export[_dst] = (
                    manual_block_export["SKU"].map(_map).fillna(0)
                    * manual_block_export["Block_Facing_Share"]
                )

            manual_block_export["Current_Shelf"] = manual_block_export["SKU"].map(
                _sku_totals["Current_Shelf"].to_dict()
            )
            manual_block_export["Current_Facings"] = manual_block_export["SKU"].map(
                _sku_totals["Current_Facings"].to_dict()
            )
            manual_block_export["Manual_Stock_Cover_Weeks"] = manual_block_export["SKU"].map(
                _sku_totals["Manual_Stock_Cover_Weeks"].to_dict()
            )
            manual_block_export["Manual_Stock_Risk"] = manual_block_export["SKU"].map(
                _sku_totals["Manual_Stock_Risk"].to_dict()
            )

            manual_block_export = manual_block_export[[
                "Block_ID","SKU","Product","Brand",
                "Current_Shelf","Manual_Shelf","Manual_Order",
                "Current_Facings","Manual_Facings","SKU_Total_Manual_Facings",
                "Width_cm","Block_Used_cm","Block_Facing_Share",
                "Block_Projected_Units","Block_Projected_Revenue","Block_Projected_Margin",
                "Block_Revenue_Contribution","Block_Margin_Contribution",
                "Manual_Stock_Cover_Weeks","Manual_Stock_Risk",
                "Min_Facings","Max_Facings","Hard_Max_Facings"
            ]].sort_values(["Manual_Shelf","Manual_Order","SKU","Block_ID"])

            manual_block_export.to_excel(writer, sheet_name="Manual Plan", index=False)
            wsm = writer.sheets["Manual Plan"]
            for c,v in enumerate(manual_block_export.columns): wsm.write(0,c,v,header_fmt)
            wsm.freeze_panes(1,0)
            wsm.autofilter(0,0,len(manual_block_export),len(manual_block_export.columns)-1)
            wsm.set_column(0,len(manual_block_export.columns)-1,18)
            wsm.set_column("C:D",24)

            # Separate SKU-level summary so commercial totals are clear and not duplicated.
            manual_sku_export = manual_df[[
                "SKU","Product","Brand","Current_Shelf","Manual_Shelves","Manual_Block_Count",
                "Current_Facings","Manual_Facings","Manual_Projected_Units",
                "Manual_Projected_Revenue","Manual_Projected_Margin",
                "Manual_Revenue_Contribution","Manual_Margin_Contribution",
                "Manual_Stock_Cover_Weeks","Manual_Stock_Risk"
            ]].copy()

            manual_sku_export.to_excel(writer, sheet_name="Manual SKU Summary", index=False)
            wsm2 = writer.sheets["Manual SKU Summary"]
            for c,v in enumerate(manual_sku_export.columns): wsm2.write(0,c,v,header_fmt)
            wsm2.freeze_panes(1,0)
            wsm2.autofilter(0,0,len(manual_sku_export),len(manual_sku_export.columns)-1)
            wsm2.set_column(0,len(manual_sku_export.columns)-1,18)
            wsm2.set_column("B:C",24)

            scenario_df = pd.DataFrame({
                "Setting":[
                    "Store","Category","Max Shelf Width","Number of Shelves",
                    "Max Shelf Depth","Max Shelf Height Clearance","Scenario","Elasticity",
                    "Shelf Distance Effect","Sales Weight","Margin Weight","OOS Weight",
                    "Stock Weight","Strategic Weight","Brand Blocking","Eye-Level Priority",
                    "Prefer Fuller Shelves","Prefer Single-Shelf SKU","Max Shelves per SKU",
                    "Strong Brand Blocking","Target Utilization %","Minimum Shelf Utilization %",
                    "Preferred Max SKU Share %","Emergency Max SKU Share %","Hard Fill Extra Facings","Expiry Increase Guardrail","Active Assortment Protection"
                ],
                "Value":[
                    store,category,shelf_width,shelf_count,shelf_depth,shelf_height_clearance,
                    scenario,elasticity,shelf_position_penalty,sales_weight,margin_weight,
                    oos_weight,stock_weight,strategic_weight,brand_blocking,eye_level_priority,
                    prefer_fuller_shelves,prefer_single_shelf_sku,max_shelves_per_sku,
                    strong_brand_blocking,target_utilization_pct,minimum_shelf_utilization_pct,
                    max_sku_shelf_share_pct,hard_fill_max_sku_share_pct,hard_fill_extra_facings,
                    "High/Critical/Expired cannot grow above Current Facings",minimum_active_facing
                ]
            })
            scenario_df.to_excel(writer, sheet_name="Scenario", index=False)
            ws6 = writer.sheets["Scenario"]
            for c,v in enumerate(scenario_df.columns): ws6.write(0,c,v,header_fmt)
            ws6.set_column("A:A",28); ws6.set_column("B:B",24)
        return output.getvalue()

    excel_bytes = build_excel_export()
    st.download_button(
        "⬇ Export Full Excel Report (.xlsx)",
        data=excel_bytes,
        file_name=f"{store}_{category}_planogram_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        help="Creates a real multi-sheet Excel workbook. Recommended instead of the table toolbar CSV download."
    )

    # =========================================================
    # V5.8.0 — PINNED SIDEBAR EXCEL DOWNLOAD CENTER
    # =========================================================
    with excel_download_placeholder.container():
        st.markdown("### Excel Downloads")
        st.caption("Download native Excel (.xlsx) workbooks, not CSV files.")

        st.download_button(
            "⬇ Full Excel Report (.xlsx)",
            data=excel_bytes,
            file_name=f"{store}_{category}_full_planogram_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"pinned_full_excel_{store}_{category}",
            use_container_width=True,
        )

        if "manual_summary_xlsx" in globals():
            st.download_button(
                "⬇ Manual SKU Summary (.xlsx)",
                data=manual_summary_xlsx,
                file_name=f"{store}_{category}_manual_sku_summary.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"pinned_manual_summary_{store}_{category}",
                use_container_width=True,
            )

        if "commercial_analysis_xlsx" in globals():
            st.download_button(
                "⬇ Commercial Analysis (.xlsx)",
                data=commercial_analysis_xlsx,
                file_name=f"{store}_{category}_commercial_analysis.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"pinned_commercial_{store}_{category}",
                use_container_width=True,
            )

    # =========================================================
    # This is intentionally duplicated in the sidebar so Excel export is always
    # visible regardless of where the user is scrolled in the main page.
    with st.sidebar:
        st.markdown("---")
        st.markdown("### Excel Downloads")
        st.caption("Use these .xlsx buttons. They create real Excel workbooks with separate columns.")

        st.download_button(
            "⬇ Full Excel Report",
            data=excel_bytes,
            file_name=f"{store}_{category}_full_planogram_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"sidebar_full_excel_{store}_{category}",
            use_container_width=True,
        )

        if "manual_summary_xlsx" in globals():
            st.download_button(
                "⬇ Manual SKU Summary",
                data=manual_summary_xlsx,
                file_name=f"{store}_{category}_manual_sku_summary.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"sidebar_manual_summary_{store}_{category}",
                use_container_width=True,
            )

        if "commercial_analysis_xlsx" in globals():
            st.download_button(
                "⬇ Commercial Analysis",
                data=commercial_analysis_xlsx,
                file_name=f"{store}_{category}_commercial_analysis.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"sidebar_commercial_{store}_{category}",
                use_container_width=True,
            )

        if "top_contrib_xlsx" in globals():
            st.download_button(
                "⬇ Optimized SKU Impact",
                data=top_contrib_xlsx,
                file_name=f"{store}_{category}_optimized_sku_impact.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"sidebar_top_contrib_{store}_{category}",
                use_container_width=True,
            )

        if "inventory_xlsx" in globals():
            st.download_button(
                "⬇ Inventory Analysis",
                data=inventory_xlsx,
                file_name=f"{store}_{category}_inventory_analysis.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"sidebar_inventory_{store}_{category}",
                use_container_width=True,
            )

        if "working_capital_xlsx" in globals():
            st.download_button(
                "⬇ Working Capital",
                data=working_capital_xlsx,
                file_name=f"{store}_{category}_working_capital.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"sidebar_working_capital_{store}_{category}",
                use_container_width=True,
            )

        if "supplier_summary_xlsx" in globals():
            st.download_button(
                "⬇ Supplier Summary",
                data=supplier_summary_xlsx,
                file_name=f"{store}_{category}_supplier_summary.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"sidebar_supplier_summary_{store}_{category}",
                use_container_width=True,
            )

