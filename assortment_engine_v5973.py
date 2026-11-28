"""Planogram V5.9.73 — read-only assortment swap scenario engine.

Keeps assortment decisions separate from the existing shelf corrections engine.
No SKU change or purchase decision is written back to the live planogram.
Other-store sales are explicitly labeled *proxies*, never local forecasts.
"""
from __future__ import annotations

import math
import pandas as pd
import numpy as np


def _n(value, default=0.0):
    try:
        number = float(value)
        return number if math.isfinite(number) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _label(value):
    return str(value).strip() if pd.notna(value) else ""


def assortment_candidate_pool(snapshot, store, category, current, additional=None):
    """Find non-listed SKUs from other stores + explicitly supplied candidate file.

    A candidate with no observed units/cost/dimensions remains in the audit table
    but cannot enter a profit-ranked automatic swap.
    """
    columns = ["SKU", "Product", "Brand", "Category", "Width_cm", "Depth_cm",
               "Height_cm", "Weekly_Units", "Unit_Price", "Unit_Cost", "Current_Facings",
               "Min_Facings", "Max_Facings", "Current_Stock_Units"]
    if snapshot is None:
        snapshot = pd.DataFrame()
    known = set(current["SKU"].dropna().astype(str).str.strip())
    sources = []
    if not snapshot.empty and {"Store", "Category", "SKU"}.issubset(snapshot.columns):
        other = snapshot[
            snapshot["Category"].astype(str).eq(str(category)) &
            ~snapshot["Store"].astype(str).eq(str(store)) &
            ~snapshot["SKU"].astype(str).str.strip().isin(known)
        ].copy()
        if not other.empty:
            other["_Source"] = "Other store snapshot (proxy)"
            other["_Store_Source"] = other["Store"].astype(str)
            sources.append(other)
    if additional is not None and not additional.empty:
        supplied = additional.copy()
        if "SKU" in supplied.columns:
            if "Category" in supplied.columns:
                supplied = supplied[supplied["Category"].astype(str).eq(str(category))]
            supplied = supplied[~supplied["SKU"].astype(str).str.strip().isin(known)].copy()
            if not supplied.empty:
                supplied["_Source"] = "Explicit candidate file (verify commercial inputs)"
                supplied["_Store_Source"] = "Candidate upload"
                sources.append(supplied)
    empty_columns = ["SKU", "Product", "Brand", "Source", "Evidence Stores", "Width_cm",
                     "Depth_cm", "Height_cm", "Weekly_Units", "Unit_Price", "Unit_Cost",
                     "Reference Facings", "Min Facings", "Max Facings", "Proxy Weekly Revenue €",
                     "Proxy Weekly GP €", "Ready for Scenario", "Data Issue"]
    if not sources:
        return pd.DataFrame(columns=empty_columns)
    data = pd.concat(sources, ignore_index=True, sort=False)
    for col in columns:
        if col not in data.columns:
            data[col] = np.nan
    data["SKU"] = data["SKU"].astype(str).str.strip()
    data = data[~data["SKU"].isin(["", "nan", "None"])].copy()
    numbers = ["Width_cm", "Depth_cm", "Height_cm", "Weekly_Units", "Unit_Price",
               "Unit_Cost", "Current_Facings", "Min_Facings", "Max_Facings"]
    for col in numbers:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    rows = []
    for sku, group in data.groupby("SKU", sort=True):
        # Prefer explicit user candidate inputs, then cross-store median observations.
        direct = group[group["_Source"].str.startswith("Explicit")]
        evidence = direct if len(direct) else group
        def median(col):
            non_null = evidence[col].dropna()
            return float(non_null.median()) if len(non_null) else float("nan")
        first = evidence.iloc[0]
        width, depth, height = (median(c) for c in ("Width_cm", "Depth_cm", "Height_cm"))
        units, price, cost = (median(c) for c in ("Weekly_Units", "Unit_Price", "Unit_Cost"))
        ref_facings = max(1, int(_n(median("Current_Facings"), 1)))
        min_facings = max(1, int(_n(median("Min_Facings"), 1)))
        max_facings = max(min_facings, int(_n(median("Max_Facings"), max(ref_facings, min_facings))))
        issues = []
        if any(not math.isfinite(x) or x <= 0 for x in (width, depth, height)):
            issues.append("Missing/invalid product dimensions")
        if any(not math.isfinite(x) for x in (units, price, cost)) or units < 0 or price <= 0 or cost < 0 or cost > price:
            issues.append("Missing/invalid demand, price or cost evidence")
        if len(evidence) > 1 and evidence["Width_cm"].dropna().max() - evidence["Width_cm"].dropna().min() > 1.0:
            issues.append("Conflicting widths between evidence rows")
        stores = ", ".join(sorted({str(s) for s in group["_Store_Source"].dropna()}))
        is_ready = not issues
        rows.append({
            "SKU": sku, "Product": _label(first.get("Product")), "Brand": _label(first.get("Brand")),
            "Source": _label(first.get("_Source")), "Evidence Stores": stores,
            "Width_cm": width, "Depth_cm": depth, "Height_cm": height,
            "Weekly_Units": units, "Unit_Price": price, "Unit_Cost": cost,
            "Reference Facings": ref_facings, "Min Facings": min_facings, "Max Facings": max_facings,
            "Proxy Weekly Revenue €": (units * price) if is_ready else float("nan"),
            "Proxy Weekly GP €": (units * (price - cost)) if is_ready else float("nan"),
            "Ready for Scenario": is_ready,
            "Data Issue": " | ".join(issues) if issues else "Other-store / uploaded demand is NOT a local forecast",
        })
    return pd.DataFrame(rows, columns=empty_columns)


def assortment_swap_scenarios(current, candidates, placed_shelves, shelf_specs,
                              proxy_transfer_pct=60.0, protect_strategic=True,
                              max_results=200):
    """Enumerate physically feasible single-SKU replacement proposals.

    Unlike a claim of global optimum, this searches *one-for-one swaps* only.
    Baseline remains unchanged. All economics are auditable and scenario-only.
    Placement uses actual occupied shelf widths and keeps all unaffected blocks.
    """
    cols = ["Action", "Remove SKU", "Remove Product", "Add SKU", "Add Product",
            "Placement Shelf", "Old Facings", "New Facings", "Old Width cm", "New Width cm",
            "Shelf Utilization After %", "Baseline Weekly Revenue €", "Scenario Weekly Revenue €",
            "Scenario Revenue Delta €", "Baseline Weekly GP €", "Scenario Weekly GP €",
            "Scenario GP Delta €", "Data Basis", "Validation"]
    if current is None or current.empty or candidates is None or candidates.empty:
        return pd.DataFrame(columns=cols)
    if not {"SKU", "Current_Facings", "Width_cm", "Weekly_Revenue", "Weekly_Margin"}.issubset(current.columns):
        return pd.DataFrame(columns=cols)
    used = {}
    blocks_by_sku = {}
    for shelf, blocks in placed_shelves.items():
        used[int(shelf)] = 0.0
        for b in blocks:
            sku = str(b.get("SKU", "")).strip()
            w = _n(b.get("Width_cm"))
            used[int(shelf)] += max(0., w)
            blocks_by_sku.setdefault(sku, []).append((int(shelf), max(0., w)))
    total_rev = float(pd.to_numeric(current["Weekly_Revenue"], errors="coerce").fillna(0).sum())
    total_gp = float(pd.to_numeric(current["Weekly_Margin"], errors="coerce").fillna(0).sum())
    factor = max(0.0, min(1.0, float(proxy_transfer_pct) / 100.0))
    output = []
    for _, old in current.iterrows():
        old_sku = str(old["SKU"]).strip()
        old_blocks = blocks_by_sku.get(old_sku, [])
        if not old_blocks or _n(old.get("Width_cm")) <= 0:
            continue
        if protect_strategic and _n(old.get("Strategic_Priority")) >= 4.0:
            continue
        old_rev = _n(old.get("Weekly_Revenue"))
        old_gp = _n(old.get("Weekly_Margin"))
        if old_rev < 0 or old_gp < 0:
            continue  # don't reward missing/invalid observations
        old_facings = max(1, int(_n(old.get("Current_Facings"), 1)))
        old_width = sum(w for _, w in old_blocks)
        old_freed = {}
        for sn, width in old_blocks:
            old_freed[sn] = old_freed.get(sn, 0.) + width
        for _, c in candidates[candidates["Ready for Scenario"] == True].iterrows():
            if str(c["SKU"]) == old_sku:
                continue
            w = _n(c.get("Width_cm")); d = _n(c.get("Depth_cm")); h = _n(c.get("Height_cm"))
            if w <= 0 or d <= 0 or h <= 0:
                continue
            min_f = max(1, int(_n(c.get("Min Facings"), 1)))
            max_f = max(min_f, int(_n(c.get("Max Facings"), 1)))
            proxy_rev = _n(c.get("Proxy Weekly Revenue €"))
            proxy_gp = _n(c.get("Proxy Weekly GP €"))
            ref_f = max(1, int(_n(c.get("Reference Facings"), 1)))
            for shelf, specs in shelf_specs.items():
                shelf = int(shelf)
                if shelf not in used:
                    continue
                width_limit = _n(specs.get("width"))
                if (width_limit <= 0 or d > _n(specs.get("depth"), 0) + 1e-6
                    or h > _n(specs.get("height"), 0) + 1e-6):
                    continue
                remaining = width_limit - used[shelf] + old_freed.get(shelf, 0.)
                max_fit = min(max_f, int(math.floor((remaining + 1e-8) / w)))
                if max_fit < min_f:
                    continue
                # Only one replacement SKU and one shelf; choose economically supported facings.
                f = min(max_fit, max(min_f, ref_f))
                new_width = f * w
                # No revenue upside from adding extra facings beyond reference without evidence.
                transfer_scale = factor * min(1., f / ref_f)
                new_rev = proxy_rev * transfer_scale
                new_gp = proxy_gp * transfer_scale
                after = (used[shelf] - old_freed.get(shelf, 0.) + new_width) / width_limit * 100
                if after > 100.000001:
                    continue
                result = {
                    "Action": "REPLACE (scenario)", "Remove SKU": old_sku,
                    "Remove Product": _label(old.get("Product")), "Add SKU": str(c["SKU"]),
                    "Add Product": str(c.get("Product", "")), "Placement Shelf": shelf,
                    "Old Facings": old_facings, "New Facings": f,
                    "Old Width cm": round(old_width, 2), "New Width cm": round(new_width, 2),
                    "Shelf Utilization After %": round(after, 2),
                    "Baseline Weekly Revenue €": round(total_rev, 2),
                    "Scenario Weekly Revenue €": round(total_rev - old_rev + new_rev, 2),
                    "Scenario Revenue Delta €": round(new_rev - old_rev, 2),
                    "Baseline Weekly GP €": round(total_gp, 2),
                    "Scenario Weekly GP €": round(total_gp - old_gp + new_gp, 2),
                    "Scenario GP Delta €": round(new_gp - old_gp, 2),
                    "Data Basis": str(c.get("Source", "Candidate proxy")),
                    "Validation": "SCENARIO ONLY — verify local demand, substitution, stock, supplier terms and fixture fit",
                }
                output.append(result)
    if not output:
        return pd.DataFrame(columns=cols)
    result = pd.DataFrame(output, columns=cols)
    # Best fit for each candidate/replacement pair; avoid repetitive shelves.
    result = result.sort_values(["Scenario GP Delta €", "Shelf Utilization After %"], ascending=False)
    result = result.drop_duplicates(subset=["Remove SKU", "Add SKU"], keep="first")
    return result.head(int(max_results)).reset_index(drop=True)


def assortment_facing_reallocations(current, placed_shelves, shelf_specs,
                                    elasticity=0.065, protect_strategic=True,
                                    protect_low_stock=True, max_results=200):
    """Find one-facing donor/recipient commercial swaps, preserving every current SKU.

    This is a transparent scenario search distinct from correcting erroneous shelf
    placement. It can generate useful options even when no unlisted SKU exists.
    It does not apply decisions to the live planogram.
    """
    cols = ["Action", "Shelf", "Reduce SKU", "Reduce Product", "Grow SKU", "Grow Product",
            "Reduce Facing From", "Reduce Facing To", "Grow Facing From", "Grow Facing To",
            "Shelf Utilization After %", "Weekly Revenue Delta €", "Weekly GP Delta €",
            "Current Weekly GP €", "Scenario Weekly GP €", "Validation"]
    required = {"SKU", "Current_Facings", "Width_cm", "Weekly_Margin", "Weekly_Revenue",
                "Min_Facings", "Max_Facings"}
    if current is None or current.empty or not required.issubset(current.columns):
        return pd.DataFrame(columns=cols)
    by_sku = {str(r["SKU"]): r for _, r in current.iterrows()}
    total_gp = float(pd.to_numeric(current["Weekly_Margin"], errors="coerce").fillna(0).sum())
    observed = {}
    occupied = {}
    for shelf_no, blocks in placed_shelves.items():
        shelf_no = int(shelf_no)
        occupied[shelf_no] = sum(max(0., _n(b.get("Width_cm"))) for b in blocks)
        observed[shelf_no] = set(str(b.get("SKU", "")) for b in blocks)
    rows = []
    for shelf_no, sku_set in observed.items():
        spec = shelf_specs.get(shelf_no, {})
        capacity = _n(spec.get("width"))
        if capacity <= 0: continue
        for donor_id in sorted(sku_set):
            donor = by_sku.get(donor_id)
            if donor is None: continue
            old_d = int(_n(donor.get("Current_Facings")))
            min_d = max(1, int(_n(donor.get("Min_Facings"), 1)))
            if old_d <= min_d: continue
            if protect_strategic and _n(donor.get("Strategic_Priority")) >= 4.: continue
            width_d = _n(donor.get("Width_cm"))
            margin_d, revenue_d = _n(donor.get("Weekly_Margin")), _n(donor.get("Weekly_Revenue"))
            if width_d <= 0 or margin_d < 0 or revenue_d < 0: continue
            for grow_id in sorted(sku_set - {donor_id}):
                grow = by_sku.get(grow_id)
                if grow is None: continue
                old_g = int(_n(grow.get("Current_Facings")))
                max_g = max(1, int(_n(grow.get("Max_Facings"), 1)))
                if old_g >= max_g: continue
                if bool(grow.get("Expiry_Increase_Blocked", False)): continue
                if protect_low_stock and bool(grow.get("Below_Safety_Stock", False)) and not bool(grow.get("Stock_Growth_Supported", False)):
                    continue
                width_g = _n(grow.get("Width_cm"))
                new_used = occupied[shelf_no] - width_d + width_g
                if width_g <= 0 or new_used > capacity + 1e-7: continue
                margin_g, revenue_g = _n(grow.get("Weekly_Margin")), _n(grow.get("Weekly_Revenue"))
                if margin_g <= 0 or revenue_g <= 0: continue
                # Elasticity is explicitly a per-facing *scenario* assumption.
                delta_gp = float(elasticity) * (margin_g - margin_d)
                delta_rev = float(elasticity) * (revenue_g - revenue_d)
                if delta_gp <= 0.01: continue
                rows.append({
                    "Action": "REBALANCE (same SKU set)", "Shelf": shelf_no,
                    "Reduce SKU": donor_id, "Reduce Product": _label(donor.get("Product")),
                    "Grow SKU": grow_id, "Grow Product": _label(grow.get("Product")),
                    "Reduce Facing From": old_d, "Reduce Facing To": old_d-1,
                    "Grow Facing From": old_g, "Grow Facing To": old_g+1,
                    "Shelf Utilization After %": round(new_used/capacity*100, 2),
                    "Weekly Revenue Delta €": round(delta_rev, 2),
                    "Weekly GP Delta €": round(delta_gp, 2),
                    "Current Weekly GP €": round(total_gp, 2),
                    "Scenario Weekly GP €": round(total_gp+delta_gp, 2),
                    "Validation": "SCENARIO — facing elasticity is assumed; validate demand, supply, expiry and execution",
                })
    if not rows:
        return pd.DataFrame(columns=cols)
    return (pd.DataFrame(rows, columns=cols)
            .sort_values("Weekly GP Delta €", ascending=False)
            .head(int(max_results)).reset_index(drop=True))


def assortment_addition_scenarios(current, candidates, placed_shelves, shelf_specs,
                                 proxy_transfer_pct=60.0, max_results=200):
    """Evaluate adding unlisted SKUs into genuine free shelf space (no delisting)."""
    cols = ["Action", "Add SKU", "Add Product", "Placement Shelf", "New Facings",
            "Added Width cm", "Shelf Utilization After %", "Proxy Weekly Revenue Add €",
            "Proxy Weekly GP Add €", "Data Basis", "Validation"]
    if candidates is None or candidates.empty or not "Ready for Scenario" in candidates.columns:
        return pd.DataFrame(columns=cols)
    occupied = {int(s):sum(max(0.,_n(b.get('Width_cm'))) for b in blocks)
                for s, blocks in placed_shelves.items()}
    factor = max(0.0, min(1.0, float(proxy_transfer_pct)/100.0))
    rows = []
    for _, c in candidates[candidates['Ready for Scenario'] == True].iterrows():
        w, d, h = _n(c.get('Width_cm')), _n(c.get('Depth_cm')), _n(c.get('Height_cm'))
        if w <= 0 or d <= 0 or h <= 0: continue
        min_f = max(1, int(_n(c.get('Min Facings'), 1)))
        max_f = max(min_f, int(_n(c.get('Max Facings'), 1)))
        reference_f = max(1, int(_n(c.get('Reference Facings'), 1)))
        for shelf, spec in shelf_specs.items():
            shelf = int(shelf)
            capacity = _n(spec.get('width'))
            if (capacity <= 0 or shelf not in occupied or
                d > _n(spec.get('depth')) or h > _n(spec.get('height'))): continue
            free_cm = capacity - occupied[shelf]
            max_fit = min(max_f, int(math.floor((free_cm+1e-8)/w)))
            if max_fit < min_f: continue
            facings = min(max_fit, max(min_f, reference_f))
            scale = factor * min(1.0, facings/reference_f)
            rows.append({
                'Action':'ADD (scenario)', 'Add SKU':str(c['SKU']),
                'Add Product':_label(c.get('Product')), 'Placement Shelf':shelf,
                'New Facings':facings, 'Added Width cm':round(facings*w,2),
                'Shelf Utilization After %':round((occupied[shelf]+facings*w)/capacity*100,2),
                'Proxy Weekly Revenue Add €':round(_n(c.get('Proxy Weekly Revenue €'))*scale,2),
                'Proxy Weekly GP Add €':round(_n(c.get('Proxy Weekly GP €'))*scale,2),
                'Data Basis':str(c.get('Source', 'Candidate proxy')),
                'Validation':'SCENARIO ONLY — validate local demand, stock, listing, substitution, supplier and launch cost',
            })
    if not rows:
        return pd.DataFrame(columns=cols)
    return (pd.DataFrame(rows,columns=cols)
            .sort_values('Proxy Weekly GP Add €',ascending=False)
            .drop_duplicates(subset=['Add SKU'],keep='first')
            .head(int(max_results)).reset_index(drop=True))
