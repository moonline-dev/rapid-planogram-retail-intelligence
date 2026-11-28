"""V5.9.77 - Data Preparation Studio.

Source-agnostic, auditable staged data cleaning. No source files or SQL tables
are changed. SQL sources use an allowlisted, read-only reporting view.
Only published and validated Current/History outputs are used by core modules.
Supplier Reference is export-only: the legacy full JBP workbook remains separate.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import hashlib
import json
import re
from typing import Any

import numpy as np
import pandas as pd

VERSION = '5.9.77'
MAX_SOURCE_ROWS = 100_000

SNAPSHOT_REQUIRED = (
    'Store','Category','SKU','Product','Brand','Weekly_Units','Unit_Price',
    'Unit_Cost','Gross_Margin_Pct','Current_Stock_Units',
    'Safety_Stock_Units','Lead_Time_Days','Target_Stock_Weeks',
    'Best_Before_Date','Current_Facings','Min_Facings','Max_Facings',
    'Current_Shelf'
)
HISTORY_REQUIRED = ('Store','Category','SKU','Week_Start','Units_Sold')
REFERENCE_REQUIRED = ('Supplier',)

CURRENT_FIELDS = tuple(dict.fromkeys(SNAPSHOT_REQUIRED + (
    'Supplier', 'Supplier_ID', 'Product_ID', 'Width_cm','Depth_cm','Height_cm',
    'On_Order_Qty','ETA_Date','Launch_Date','Stock_Units','Payment_Term_Days',
    'Min_Stock_Units','Max_Stock_Units','Strategic_Priority','Eye_Level_Eligible',
    'Expiry_Risk','Expiry_Days','Promo_Flag','Weekly_Revenue','Weekly_Margin',
)))
HISTORY_FIELDS = tuple(dict.fromkeys(HISTORY_REQUIRED + (
    'Year','Week_No','Revenue','Promo_Flag','OOS_Days','Actual_Unit_Price',
    'Base_Unit_Price','Ending_Stock_Units','Transaction_ID','Sales_Date',
)))
REFERENCE_FIELDS = ('Supplier','Supplier_ID','Country','Category','Contact','Payment_Term_Days',
                    'Lead_Time_Days','MOQ','Currency','Supplier_Risk','Quality_Status')

SCHEMAS = {
    'current': {'name':'Current Store Data', 'fields': CURRENT_FIELDS, 'required':SNAPSHOT_REQUIRED},
    'history': {'name':'Historical Sales', 'fields': HISTORY_FIELDS, 'required':HISTORY_REQUIRED},
    'supplier': {'name':'Supplier Reference (export only)', 'fields': REFERENCE_FIELDS,
                 'required':REFERENCE_REQUIRED},
}

ALIASES = {
    'branch_id':'Store','branch':'Store','store_id':'Store','store_code':'Store',
    'item_no':'SKU','item_code':'SKU','item_id':'SKU','product_code':'SKU',
    'item_description':'Product','item_name':'Product','product_name':'Product',
    'qty_sold':'Units_Sold','quantity_sold':'Units_Sold','sales_qty':'Units_Sold',
    'sale_date':'Sales_Date','transaction_date':'Sales_Date',
    'sales_date':'Sales_Date','week':'Week_Start','week_date':'Week_Start',
    'net_sales':'Revenue','sales_amount':'Revenue','total_sales':'Revenue',
    'purchase_cost':'Unit_Cost','cost_price':'Unit_Cost',
    'selling_price':'Unit_Price','retail_price':'Unit_Price',
    'stock_on_hand':'Current_Stock_Units','stock_qty':'Current_Stock_Units',
    'quantity_on_hand':'Current_Stock_Units',
    'supplier_name':'Supplier','vendor_name':'Supplier','vendor_id':'Supplier_ID',
    'category_name':'Category','dept':'Category','brand_name':'Brand',
    'facings':'Current_Facings','shelf_number':'Current_Shelf',
}
NUMERIC_FIELDS = {
    'Weekly_Units','Unit_Price','Unit_Cost','Gross_Margin_Pct',
    'Current_Stock_Units','Safety_Stock_Units','Lead_Time_Days',
    'Target_Stock_Weeks','Current_Facings','Min_Facings','Max_Facings',
    'Current_Shelf','On_Order_Qty','Stock_Units','Payment_Term_Days',
    'Width_cm','Depth_cm','Height_cm','Strategic_Priority','Eye_Level_Eligible',
    'Expiry_Days','Weekly_Revenue','Weekly_Margin','Units_Sold','Revenue',
    'Year','Week_No','OOS_Days','Actual_Unit_Price','Base_Unit_Price',
    'Ending_Stock_Units','MOQ','Min_Stock_Units','Max_Stock_Units',
}
DATE_FIELDS = {'Best_Before_Date','ETA_Date','Launch_Date','Week_Start','Sales_Date'}
IDENTIFIER_FIELDS = {'Store','Category','SKU','Supplier','Supplier_ID','Product_ID','Transaction_ID'}
NONNEGATIVE_FIELDS = {
    'Weekly_Units','Unit_Cost','Current_Stock_Units','Safety_Stock_Units',
    'Lead_Time_Days','Target_Stock_Weeks','Current_Facings','Min_Facings',
    'Max_Facings','On_Order_Qty','Width_cm','Depth_cm','Height_cm',
    'Payment_Term_Days','OOS_Days',
}

@dataclass
class PreparedResult:
    accepted: pd.DataFrame
    rejected: pd.DataFrame
    issues: list[str]
    stats: dict[str, int]
    blocker: bool

class VirtualUpload:
    """Minimal UploadedFile-compatible in-memory object for the legacy loader."""
    def __init__(self, name: str, content: bytes):
        self.name = name
        self._content = bytes(content)
    def getvalue(self) -> bytes:
        return self._content


def recommended_mapping(columns: list[str], dataset: str) -> dict[str, str]:
    fields = set(SCHEMAS[dataset]['fields'])
    norm = {x.casefold():x for x in fields}
    assigned = {}
    for source in columns:
        key = re.sub(r'[^a-z0-9]+','_',str(source).lower()).strip('_')
        suggestion = ALIASES.get(key) or norm.get(str(source).casefold())
        if suggestion in fields and suggestion not in assigned.values():
            assigned[str(source)] = suggestion
    return assigned


def _safe_number(value: Any, locale: str='Conservative (auto)'):
    """Conservative numeric coercion, including EU/US decimal separators.

    Ambiguous forms are rejected instead of silently interpreted: '1,234'
    could mean 1.234 or 1234. Users should select a locale/clean upstream.
    """
    if value is None or (not isinstance(value,(list,dict)) and pd.isna(value)):
        return np.nan
    if isinstance(value, (int,float,np.number)) and not isinstance(value,bool):
        return float(value)
    s = str(value).strip().replace('\u00a0','').replace(' ','')
    if not s or s.lower() in ('nan','none','null','na'):
        return np.nan
    negative = s.startswith('(') and s.endswith(')')
    if negative: s=s[1:-1]
    s=s.replace('€','').replace('$','').replace('£','')
    if not re.fullmatch(r'[+-]?[\d.,]+',s):
        return np.nan
    if locale=='European (1.234,56)':
        if s.count(',')>1: return np.nan
        s=s.replace('.','').replace(',','.')
    elif locale=='US (1,234.56)':
        if s.count('.')>1: return np.nan
        s=s.replace(',','')
    elif ',' in s and '.' in s:
        decimal = ',' if s.rfind(',') > s.rfind('.') else '.'
        group = '.' if decimal==',' else ','
        s=s.replace(group,'').replace(decimal,'.')
    elif ',' in s:
        pieces=s.split(',')
        if len(pieces)==2 and len(pieces[-1])==3:
            return np.nan  # ambiguous locale
        if len(pieces)>2 and all(len(x)==3 for x in pieces[1:]):
            s=''.join(pieces)
        elif len(pieces)==2:
            s=s.replace(',','.')
        else:
            return np.nan
    elif '.' in s:
        pieces=s.split('.')
        if len(pieces)>2 and all(len(x)==3 for x in pieces[1:]):
            s=''.join(pieces)
        elif len(pieces)>2:
            return np.nan
    try:
        number=float(s)
    except ValueError:
        return np.nan
    return -number if negative else number


def _safe_dates(series: pd.Series, day_first: bool=False) -> pd.Series:
    raw=pd.Series(series,copy=True)
    # Excel serial day numbers, with explicit bounds to avoid 1->1970 mistakes.
    numeric=pd.to_numeric(raw,errors='coerce')
    serial=numeric.between(20000,80000)
    other=raw.where(~serial)
    try:
        parsed=pd.to_datetime(other,errors='coerce',format='mixed',dayfirst=day_first)
    except TypeError:  # older pandas
        parsed=pd.to_datetime(other,errors='coerce',dayfirst=day_first)
    if serial.any():
        parsed.loc[serial]=pd.to_datetime(numeric.loc[serial],unit='D',origin='1899-12-30')
    return pd.Series(parsed,index=raw.index)


def prepare_dataframe(source: pd.DataFrame, mapping: dict[str,str], dataset: str,
                      *, transaction_grain: bool=False,
                      week_starts_monday: bool=True,
                      trim_text: bool=True, uppercase_ids: bool=False,
                      numeric_locale: str='Conservative (auto)', day_first: bool=False,
                      lookup: pd.DataFrame|None=None, lookup_key: str|None=None,
                      lookup_columns: list[str]|None=None) -> PreparedResult:
    """Pure preparation step with explicit rejection ledger and blocking validation."""
    if dataset not in SCHEMAS:
        raise ValueError('Unsupported dataset type')
    if source is None or source.empty:
        return PreparedResult(pd.DataFrame(),pd.DataFrame(),['No rows imported'],
                              {'received':0,'accepted':0,'rejected':0,'exact_duplicates':0},True)
    df=source.copy().reset_index(drop=True)
    df.insert(0,'_Source_Row',np.arange(2,len(df)+2))
    dest=[x for x in mapping.values() if x and x!='Ignore']
    missing_source=[x for x in mapping if x not in df.columns]
    errors=[]
    if missing_source:
        errors.append('Source columns are missing: '+', '.join(missing_source))
    if len(dest)!=len(set(dest)):
        errors.append('Multiple source fields map to the same output field')
    if any(t not in SCHEMAS[dataset]['fields'] for t in dest):
        errors.append('One or more target fields are unknown')
    if errors:
        return PreparedResult(pd.DataFrame(),df.assign(_Rejection_Reason='; '.join(errors)),errors,
                              {'received':len(df),'accepted':0,'rejected':len(df),'exact_duplicates':0},True)
    clean=pd.DataFrame(index=df.index)
    clean['_Source_Row']=df['_Source_Row']
    for src,dst in mapping.items():
        if dst and dst!='Ignore':
            clean[dst]=df[src]
    if dataset=='history' and transaction_grain and 'Sales_Date' in clean:
        if 'Week_Start' not in clean:
            clean['Week_Start']=clean['Sales_Date']
    required=SCHEMAS[dataset]['required']
    missing=[x for x in required if x not in clean.columns]
    if missing:
        errors.append('Missing required mappings: '+', '.join(missing))
        return PreparedResult(pd.DataFrame(),clean.assign(_Rejection_Reason='; '.join(errors)),errors,
                              {'received':len(df),'accepted':0,'rejected':len(df),'exact_duplicates':0},True)
    if trim_text:
        for c in clean.columns:
            if c not in NUMERIC_FIELDS and c not in DATE_FIELDS and c!='_Source_Row':
                clean[c]=clean[c].astype('string').str.strip()
                clean[c]=clean[c].mask(clean[c].isin(['','nan','None','<NA>']))
    if uppercase_ids:
        for c in ('SKU','Supplier_ID','Product_ID'):
            if c in clean: clean[c]=clean[c].astype('string').str.upper()
    problems=pd.Series('',index=clean.index,dtype='string')
    def flag(mask,reason):
        nonlocal problems
        mask=pd.Series(mask,index=clean.index).fillna(False)
        problems.loc[mask]=problems.loc[mask] + reason + '; '
    for field in required:
        # some current optional date fields may legitimately be unavailable per SKU.
        if field not in {'Best_Before_Date'}:
            flag(clean[field].isna() | (clean[field].astype('string').str.strip()==''),f'Missing {field}')
    for field in [x for x in clean.columns if x in NUMERIC_FIELDS]:
        old=clean[field].copy()
        clean[field]=old.map(lambda value: _safe_number(value,numeric_locale))
        nonempty=old.notna() & old.astype('string').str.strip().ne('')
        flag(nonempty & clean[field].isna(),f'Invalid or ambiguous number {field}')
        if field in NONNEGATIVE_FIELDS:
            flag(clean[field].lt(0),f'Negative {field}')
    for field in [x for x in clean.columns if x in DATE_FIELDS]:
        old=clean[field].copy()
        clean[field]=_safe_dates(old,day_first=day_first)
        flag(old.notna() & old.astype('string').str.strip().ne('') & clean[field].isna(),f'Invalid date {field}')
    if dataset=='current':
        flag(clean['Unit_Price'].le(0),'Selling price must be > 0')
        # Stop silent missing-margin placeholders; 0..1 is the model convention.
        flag(clean['Gross_Margin_Pct'].notna() & ~clean['Gross_Margin_Pct'].between(0,1),
             'Gross_Margin_Pct must be a 0..1 fraction')
        for c in ('Current_Facings','Min_Facings','Max_Facings'):
            flag(clean[c].notna() & (clean[c] % 1 != 0),f'Non-integer {c}')
        flag(clean['Min_Facings'].gt(clean['Max_Facings']),'Min_Facings > Max_Facings')
        flag(clean['Current_Facings'].gt(clean['Max_Facings']),'Current_Facings > Max_Facings')
        if 'Width_cm' not in clean or 'Depth_cm' not in clean or 'Height_cm' not in clean:
            errors.append('Physical dimensions incomplete: shelf optimization will need verified dimensions or the existing fallback')
    elif dataset=='history':
        if week_starts_monday:
            clean['Week_Start']=(clean['Week_Start']-pd.to_timedelta(clean['Week_Start'].dt.weekday,unit='D')).dt.normalize()
        if transaction_grain:
            group=['Store','Category','SKU','Week_Start']
            # Duplicate sales transactions are NOT removed: matching rows can be real sales.
            bad=problems.str.len().gt(0)
            rejected=clean.loc[bad].copy()
            rejected['_Rejection_Reason']=problems.loc[bad].str.rstrip('; ')
            valid=clean.loc[~bad].copy()
            aggregation={'Units_Sold':'sum'}
            if 'Revenue' in valid: aggregation['Revenue']='sum'
            result=valid.groupby(group,as_index=False,dropna=False).agg(aggregation)
            result['Source_File']='Prepared SQL/Excel transactions'
            stats={'received':len(df),'accepted':len(result),'rejected':len(rejected),
                   'exact_duplicates':0,'aggregated_transactions':len(valid)}
            return PreparedResult(result,rejected,errors,stats,False)
    if lookup is not None and lookup_key and lookup_columns:
        if lookup_key not in clean.columns or lookup_key not in lookup.columns:
            errors.append(f'Lookup key {lookup_key} missing from source or lookup')
        elif lookup[lookup_key].isna().any() or lookup[lookup_key].duplicated().any():
            errors.append('Lookup has empty or duplicate keys; enrichment blocked')
        else:
            additions=[c for c in lookup_columns if c in lookup.columns and c not in clean.columns]
            if additions:
                clean=clean.merge(lookup[[lookup_key]+additions],on=lookup_key,how='left',validate='many_to_one',sort=False)
    if any(x.startswith('Lookup ') for x in errors):
        return PreparedResult(pd.DataFrame(),clean.assign(_Rejection_Reason='; '.join(errors)),errors,
                              {'received':len(df),'accepted':0,'rejected':len(df),'exact_duplicates':0},True)
    keys={'current':['Store','Category','SKU'],
          'history':['Store','Category','SKU','Week_Start'],
          'supplier':['Supplier']}[dataset]
    # Drop fully identical repeated exports, never silently choose between conflicts.
    valid=clean.loc[problems.str.len().eq(0)].copy()
    bad=clean.loc[problems.str.len().gt(0)].copy()
    bad['_Rejection_Reason']=problems.loc[bad.index].str.rstrip('; ')
    payload=[c for c in valid if c!='_Source_Row']
    exact=valid.duplicated(subset=payload,keep='first')
    exact_count=int(exact.sum())
    if exact_count:
        dropped=valid.loc[exact].copy()
        dropped['_Rejection_Reason']='Exact duplicate source row (kept first)'
        bad=pd.concat([bad,dropped],ignore_index=True)
        valid=valid.loc[~exact].copy()
    # Weekly aggregates with the same week/SKU but differing figures are a conflict;
    # quarantine *all* involved rows, not an arbitrary newest/last value.
    duplicate_keys=valid.duplicated(subset=keys,keep=False)
    if duplicate_keys.any():
        conflict=valid.loc[duplicate_keys].copy()
        conflict['_Rejection_Reason']='Conflicting duplicate business key: '+', '.join(keys)
        bad=pd.concat([bad,conflict],ignore_index=True)
        valid=valid.loc[~duplicate_keys].copy()
        errors.append(f'{len(conflict)} conflicting rows quarantined for duplicate keys')
    valid=valid.drop(columns=['_Source_Row'],errors='ignore').reset_index(drop=True)
    stats={'received':len(df),'accepted':len(valid),'rejected':len(bad),
           'exact_duplicates':exact_count}
    return PreparedResult(valid,bad.reset_index(drop=True),errors,stats,False)


def _load_excel_or_csv(upload, *, sheet=None) -> tuple[pd.DataFrame,bool,list[str]]:
    if upload is None: return pd.DataFrame(),False,[]
    b=BytesIO(upload.getvalue())
    if upload.name.lower().endswith('.csv'):
        # Read identifier columns as strings until user has mapped them.
        frame=pd.read_csv(b,dtype=str,nrows=MAX_SOURCE_ROWS+1,keep_default_na=False)
        sheets=[]
    else:
        book=pd.ExcelFile(b)
        sheets=book.sheet_names
        chosen=sheet if sheet in sheets else sheets[0]
        frame=pd.read_excel(book,sheet_name=chosen,dtype=str,nrows=MAX_SOURCE_ROWS+1)
    too_large=len(frame)>MAX_SOURCE_ROWS
    return frame.head(MAX_SOURCE_ROWS).copy(),too_large,sheets


def _safe_view(view: str) -> str:
    """Only allow a simple one- or two-part SQL view identifier."""
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?',view):
        raise ValueError('Unsafe SQL view identifier')
    return view


def fetch_sql_view(view: str, *, max_rows: int=MAX_SOURCE_ROWS) -> tuple[pd.DataFrame,bool]:
    """Read-only query against an administrator-allowlisted reporting view.

    secrets.toml example:
      [data_studio_sql]
      url = 'mssql+pyodbc://...'  # keep credentials in secrets, NEVER in source
      allowed_views = ['reporting.vw_planogram_current', 'reporting.vw_sales_transactions']
    """
    import streamlit as st
    try:
        from sqlalchemy import create_engine, text
    except ImportError as exc:
        raise RuntimeError('Install SQL support: pip install sqlalchemy pyodbc') from exc
    try:
        cfg=st.secrets.get('data_studio_sql',{})
    except (FileNotFoundError, Exception):
        cfg={}
    views=list(cfg.get('allowed_views',[]))
    if not cfg.get('url') or view not in views:
        raise ValueError('Missing SQL connection or selected view is not allowlisted in secrets.toml')
    safe=_safe_view(view)
    db_url=str(cfg['url'])
    engine=create_engine(db_url,pool_pre_ping=True)
    dialect=engine.dialect.name
    count=int(max_rows)+1
    if dialect=='mssql':
        sql=f'SELECT TOP ({count}) * FROM {safe}'
    elif dialect in ('postgresql','mysql','mariadb','sqlite'):
        sql=f'SELECT * FROM {safe} LIMIT {count}'
    else:
        raise ValueError(f'Unsupported SQL dialect for limited preview: {dialect}')
    try:
        with engine.connect() as c:
            frame=pd.read_sql_query(text(sql),c)
    finally:
        engine.dispose()
    return frame.head(max_rows).copy(),len(frame)>max_rows


def make_virtual_workbook(dataset: str, frame: pd.DataFrame) -> VirtualUpload:
    out=BytesIO()
    name={'current':'Planogram Data', 'history':'Weekly Sales','supplier':'Supplier Reference'}[dataset]
    with pd.ExcelWriter(out,engine='xlsxwriter') as writer:
        frame.to_excel(writer,sheet_name=name,index=False)
    return VirtualUpload('Prepared_'+dataset+'_V5977.xlsx',out.getvalue())


def _preview_results(st, result: PreparedResult):
    a,b,c,d=st.columns(4)
    a.metric('Input rows',f'{result.stats["received"]:,}')
    b.metric('Accepted rows',f'{result.stats["accepted"]:,}')
    c.metric('Exception rows',f'{result.stats["rejected"]:,}')
    d.metric('Exact duplicates',f'{result.stats["exact_duplicates"]:,}')
    for msg in result.issues:
        st.warning(msg)
    if result.blocker:
        st.error('Publishing blocked until required mappings or source errors are resolved.')
    tabs=st.tabs(['Accepted data preview','Exception ledger'])
    with tabs[0]:
        st.dataframe(result.accepted.head(150),use_container_width=True)
    with tabs[1]:
        st.dataframe(result.rejected.head(150),use_container_width=True)
        if not result.rejected.empty:
            st.download_button('Download exceptions CSV',
                result.rejected.to_csv(index=False).encode('utf-8-sig'),
                'data_studio_exceptions.csv','text/csv',key='dps_exceptions_download')


def render_data_studio():
    import streamlit as st
    st.title('Data Preparation Studio')
    st.caption('V5.9.78 · SQL / Excel → Map → Clean → Validate → Publish → Save & Auto Refresh. Source data is never edited.')
    st.info('Excel Mode remains supported. SQL Mode requires administrator-provided read-only connection credentials and allowlisted reporting views. Supplier Reference exports do not replace the separate annual JBP workbook.')

    # Local persistence is separate from the underlying transaction/forecast logic.
    from data_sync_v5978 import (
        source_details, snapshot_details, register_source, refresh_source,
        disable_source, persist_snapshot, load_snapshot,
    )
    with st.expander('Saved Data Connections & Automatic Refresh',expanded=True):
        st.caption('One-time setup: link an existing saved XLSX/CSV path or a read-only SQL reporting view. On a new app session, the system checks registered sources and keeps the last validated version if refresh fails. Unsaved Excel edits are not visible.')
        _src=source_details()
        _snap=snapshot_details()
        _rows=[]
        for _ds in ('current','history','jbp'):
            _one=_src.get(_ds,{})
            _last=_snap.get(_ds,{})
            _rows.append({'Dataset':{'current':'Current Store Data','history':'Historical Sales','jbp':'Supplier / JBP Master'}[_ds],
                 'Linked Source':_one.get('location') or 'Not linked',
                 'Last Validated':_last.get('published_at') or 'None',
                 'Last Check':_one.get('last_checked') or 'None',
                 'Refresh Error':_one.get('last_error') or '',
                 'Enabled':bool(_one.get('enabled'))})
        st.dataframe(pd.DataFrame(_rows),hide_index=True,use_container_width=True)
        if st.button('Refresh all linked sources now',key='sync_all_now_v5978'):
            from data_sync_v5978 import refresh_all
            results=refresh_all()
            for _ds,_status in results.items():
                if _status=='updated':
                    st.session_state.pop(f'dps_published_{_ds}',None)
            st.write(results)
            st.caption('Updated sources are available when you return to the Planogram/Supplier workspace.')
        st.markdown('**Link a multi-sheet Supplier/JBP Master workbook**')
        _jbp_path=st.text_input('Saved JBP Master .xlsx full path',key='sync_jbp_path_v5978',placeholder=r'C:\CompanyData\Supplier_JBP_Master.xlsx')
        if st.button('Save JBP connection and validate',key='sync_link_jbp_v5978'):
            try:
                register_source('jbp','excel_path',_jbp_path)
                _status=refresh_source('jbp',force=True)
                if _status=='updated': st.success('JBP Master linked. Original multi-sheet file remains unchanged. The validated copy will load on app start.')
                else: st.error('Linked JBP could not be published: '+_status)
            except Exception as exc:
                st.error(f'Unable to register JBP: {exc}')
        if st.button('Back up local validated database now',key='sync_backup_now_v5978'):
            try:
                from data_sync_v5978 import backup_database, DB_PATH
                _backup=backup_database()
                st.success(f'Backup created: {_backup}')
                st.caption(f'Active database: {DB_PATH}. Protect both files using your Windows account permissions.')
            except Exception as exc:
                st.error(f'Backup failed: {exc}')
        if _src:
            _choose=st.selectbox('Disable a saved automatic connection',list(_src),key='sync_disable_pick_v5978',format_func=lambda k:{'current':'Current Store','history':'Historical Sales','jbp':'JBP Master'}[k])
            if st.button('Disable automatic refresh for selected source',key='sync_disable_v5978'):
                disable_source(_choose)
                st.info('Automatic refresh disabled. Last validated dataset was preserved.')

    dataset=st.selectbox('Target data model',options=list(SCHEMAS),
       format_func=lambda d:SCHEMAS[d]['name'],key='dps_dataset')
    source_mode=st.radio('Source', ['Excel / CSV','Linked Excel file (auto refresh)','SQL reporting view'],
                         horizontal=True,key='dps_source_mode')
    raw=pd.DataFrame()
    too_large=False
    source_signature=''
    sheets=[]
    with st.expander('1. Connect & Preview',expanded=True):
        if source_mode=='Excel / CSV':
            upload=st.file_uploader('Choose Excel or CSV',type=['xlsx','csv'],key=f'dps_file_{dataset}')
            if upload:
                if upload.name.lower().endswith('.xlsx'):
                    try:
                        xls=pd.ExcelFile(BytesIO(upload.getvalue()))
                        sheets=xls.sheet_names
                    except Exception as exc:
                        st.error(f'Cannot read Excel workbook: {exc}')
                        st.stop()
                    sheet=st.selectbox('Worksheet',sheets,key=f'dps_sheet_{dataset}')
                else:
                    sheet=None
                try:
                    raw,too_large,_=_load_excel_or_csv(upload,sheet=sheet)
                except Exception as exc:
                    st.error(f'Import failed: {exc}')
                    st.stop()
                source_signature=hashlib.sha256(upload.getvalue()).hexdigest()[:16]+str(sheet)
        elif source_mode=='Linked Excel file (auto refresh)':
            from pathlib import Path
            _path=st.text_input('Saved Excel/CSV full path (visible to this computer running Streamlit)',key=f'dps_path_{dataset}',placeholder=r'C:\CompanyData\CurrentStore.xlsx')
            if _path.strip():
                try:
                    _file=Path(_path).expanduser()
                    if not _file.is_file():
                        raise FileNotFoundError('File not found; use a full local/synced/network path')
                    if _file.suffix.lower() not in ('.xlsx','.csv'):
                        raise ValueError('Only saved .xlsx/.csv source files are supported')
                    if _file.stat().st_size>100*1024*1024:
                        raise ValueError('Source exceeds the 100 MB local file limit')
                    _bytes=_file.read_bytes()
                    upload=VirtualUpload(_file.name,_bytes)
                    if _file.suffix.lower()=='.xlsx':
                        xls=pd.ExcelFile(BytesIO(_bytes))
                        sheets=xls.sheet_names
                        sheet=st.selectbox('Worksheet',sheets,key=f'dps_linked_sheet_{dataset}')
                    else: sheet=None
                    raw,too_large,_=_load_excel_or_csv(upload,sheet=sheet)
                    source_signature=hashlib.sha256(_bytes).hexdigest()[:16]+str(sheet)
                except Exception as exc:
                    st.error(f'Cannot open linked Excel file: {type(exc).__name__}: {exc}')
        else:
            try:
                sql=st.secrets.get('data_studio_sql',{})
            except Exception:
                sql={}
            views=list(sql.get('allowed_views',[]))
            if not views or not sql.get('url'):
                st.warning('SQL is not configured yet. Add a secure URL and allowed_views to .streamlit/secrets.toml; see README. Do not enter SQL passwords into this page.')
            else:
                view=st.selectbox('Allowlisted reporting view',views,key=f'dps_view_{dataset}')
                if st.button('Fetch SQL preview',type='primary'):
                    try:
                        raw,too_large=fetch_sql_view(view)
                        st.session_state[f'dps_sql_result_{dataset}']=(raw,too_large,view)
                    except Exception as exc:
                        st.error(f'SQL fetch failed: {type(exc).__name__}: {exc}')
                if f'dps_sql_result_{dataset}' in st.session_state:
                    raw,too_large,view=st.session_state[f'dps_sql_result_{dataset}']
                    source_signature=hashlib.sha256((view+str(len(raw))+str(raw.columns.tolist())).encode()).hexdigest()[:16]
        if not raw.empty:
            st.caption(f'{len(raw):,} rows loaded for preparation · {len(raw.columns)} source fields')
            st.dataframe(raw.head(12),use_container_width=True)
            if too_large:
                st.error(f'The source exceeds {MAX_SOURCE_ROWS:,} rows. This is a bounded preview, not a complete dataset. Publishing is blocked. Create a date/store-limited reporting view or use incremental ingestion.')
        else:
            st.caption('Connect a source to begin configuring the transformation.')
    if raw.empty:
        _published_status(st)
        return
    with st.expander('2. Column Mapping',expanded=True):
        defaults=recommended_mapping(raw.columns.tolist(),dataset)
        config_upload=st.file_uploader('Optional: Load a saved mapping JSON',type=['json'],
                                      key=f'dps_config_upload_{dataset}')
        import_cfg={}
        if config_upload:
            try:
                import_cfg=json.loads(config_upload.getvalue().decode('utf-8'))
                if import_cfg.get('dataset')!=dataset:
                    st.error('Saved profile is for a different data model.')
                    import_cfg={}
            except Exception as exc:
                st.error(f'Invalid JSON profile: {exc}')
        if import_cfg and st.button('Apply saved profile',key=f'dps_apply_profile_{dataset}'):
            for source in raw.columns:
                value=import_cfg.get('mapping',{}).get(source,'Ignore')
                st.session_state[f'dps_map_{dataset}_{source}_{source_signature}']=value
            rulekeys={
                'trim_text':f'dps_trim_{dataset}',
                'uppercase_ids':f'dps_upper_{dataset}',
                'transaction_grain':'dps_transactions',
                'week_starts_monday':'dps_week_monday',
                'numeric_locale':f'dps_numeric_locale_{dataset}',
                'day_first':f'dps_date_dayfirst_{dataset}',
            }
            for item,value in import_cfg.get('rules',{}).items():
                if item in rulekeys:
                    st.session_state[rulekeys[item]]=value if item=='numeric_locale' else bool(value)
            st.success('Saved mapping and cleaning rules applied.')
        options=['Ignore']+list(SCHEMAS[dataset]['fields'])
        mapping={}
        used_targets=[]
        for source in raw.columns:
            suggested=import_cfg.get('mapping',{}).get(source,defaults.get(source,'Ignore'))
            if suggested not in options: suggested='Ignore'
            chosen=st.selectbox(str(source),options,index=options.index(suggested),
                         key=f'dps_map_{dataset}_{source}_{source_signature}',
                         help='Select a standardized field or Ignore')
            if chosen!='Ignore':
                mapping[source]=chosen
                used_targets.append(chosen)
        doubles=sorted({x for x in used_targets if used_targets.count(x)>1})
        if doubles:
            st.error('Duplicate output field mappings: '+', '.join(doubles))
        missing=[x for x in SCHEMAS[dataset]['required'] if x not in used_targets]
        if missing and not (dataset=='history' and 'Week_Start' in missing and 'Sales_Date' in used_targets):
            st.warning('Required targets not mapped: '+', '.join(missing))
    with st.expander('3. Cleaning & Transformation Rules',expanded=True):
        trim=st.checkbox('Trim whitespace in identifiers and text',value=True,key=f'dps_trim_{dataset}')
        upper=st.checkbox('Uppercase SKU and product identifiers (optional)',value=False,key=f'dps_upper_{dataset}',help='Only enable when your company identifiers are case-insensitive.')
        num_locale=st.selectbox('Number format / locale',
            ['Conservative (auto)','European (1.234,56)','US (1,234.56)'],
            key=f'dps_numeric_locale_{dataset}',
            help='Use a fixed locale for financial and quantity fields. Auto rejects some ambiguous values.')
        day_first=st.checkbox('Interpret ambiguous dates as DD/MM/YYYY',
            key=f'dps_date_dayfirst_{dataset}',value=True)
        tx=False
        mond=True
        if dataset=='history':
            tx=st.checkbox('Source is transaction/daily grain — aggregate into weekly sales',
                           key='dps_transactions',value=False,help='Transactions with the same date and SKU may all be valid; sum them into weekly totals. No transaction de-duplication is performed.')
            mond=st.checkbox('Normalize Week_Start to Monday',value=True,key='dps_week_monday')
            if tx and 'Sales_Date' not in mapping.values():
                st.warning('Map the transaction date to Sales_Date to enable weekly aggregation.')
        st.caption('Duplicates and invalid values are reported in a separate exception ledger. Conflicting business keys are quarantined, not arbitrarily overwritten.')
        # Optional left-join to a reference source, without overriding existing target columns.
        lookup=None;key=None;enrich=[]
        if st.checkbox('Enrich with a reference lookup (left join)',key=f'dps_join_enable_{dataset}'):
            lookup_file=st.file_uploader('Lookup CSV / Excel',type=['csv','xlsx'],key=f'dps_lookup_file_{dataset}')
            if lookup_file:
                try:
                    lookup,lookup_too_large,_=_load_excel_or_csv(lookup_file)
                    if lookup_too_large: st.error('Lookup exceeds row limit; join disabled.');lookup=None
                    if lookup is not None and len(lookup.columns):
                        common=[x for x in lookup.columns if x in list(mapping.values())]
                        if common:
                            key=st.selectbox('Join key (must be unique in lookup)',common,key=f'dps_lookup_key_{dataset}')
                            enrich=st.multiselect('Add these lookup fields',
                                         [x for x in lookup.columns if x!=key],
                                         key=f'dps_lookup_cols_{dataset}')
                        else: st.warning('No matching mapped target field names. Rename lookup columns before upload.')
                except Exception as exc:
                    st.error(f'Lookup error: {exc}')
                    lookup=None
    st.subheader('4. Validate')
    try:
        result=prepare_dataframe(raw,mapping,dataset,transaction_grain=tx,
                  week_starts_monday=mond,trim_text=trim,uppercase_ids=upper,
                  numeric_locale=num_locale,day_first=day_first,
                  lookup=lookup,lookup_key=key,lookup_columns=enrich)
    except Exception as exc:
        st.error(f'Validation could not finish: {type(exc).__name__}: {exc}')
        st.stop()
    _preview_results(st,result)
    if {'Store','Category'}.issubset(result.accepted.columns):
        st.caption('Validated Store / Category coverage (review missing groups before publishing)')
        good=result.accepted.groupby(['Store','Category'],dropna=False).size().rename('Accepted Rows')
        if {'Store','Category'}.issubset(result.rejected.columns):
            bad=result.rejected.groupby(['Store','Category'],dropna=False).size().rename('Exception Rows')
            coverage=pd.concat([good,bad],axis=1).fillna(0).astype(int)
        else:
            coverage=good.to_frame().assign(**{'Exception Rows':0})
        st.dataframe(coverage.reset_index().head(300),use_container_width=True)
    profile={'schema_version':1,'dataset':dataset,'mapping':mapping,
             'rules':{'trim_text':trim,'uppercase_ids':upper,'transaction_grain':tx,
                      'week_starts_monday':mond,'numeric_locale':num_locale,'day_first':day_first}}
    st.download_button('Download reusable cleaning profile (.json)',
                       json.dumps(profile,indent=2).encode('utf-8'),
                       f'data_studio_{dataset}_mapping.json','application/json',key=f'dps_profile_{dataset}')
    st.subheader('5. Publish / Export')
    if result.issues:
        st.caption('Review all warnings before publishing. Data with unrecoverable row errors is not published.')
    valid=(not result.blocker) and (not too_large) and (not result.accepted.empty) and not doubles
    if len(result.rejected):
        acknowledged=st.checkbox('I reviewed the exception ledger and accept publishing only the valid rows.',
                                value=False,key=f'dps_acknowledge_{dataset}_{source_signature}')
        valid=valid and acknowledged
        st.warning('Rejected rows will not be sent to the business modules. Check that exclusions do not remove an entire store, category or reporting period.')
    if valid:
        file=make_virtual_workbook(dataset,result.accepted)
        st.download_button('Download validated dataset (.xlsx)',file.getvalue(),file.name,
                           'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                           key=f'dps_out_{dataset}')
    if dataset=='supplier':
        st.info('Supplier Reference can be exported but is NOT automatically substituted for the annual Supplier/JBP Master, which contains additional interconnected sheets.')
    else:
        if st.button('Publish validated data to application',disabled=not valid,
                     type='primary',key=f'dps_publish_{dataset}'):
            virtual=make_virtual_workbook(dataset,result.accepted)
            persist_snapshot(dataset,virtual.getvalue(),virtual.name,len(result.accepted),len(result.rejected),origin='Manual Data Studio publish')
            st.session_state[f'dps_published_{dataset}']={
                'name':virtual.name,'bytes':virtual.getvalue(),
                'rows':len(result.accepted),'published_from':source_mode,
                'source_signature':source_signature,
                'exception_count':len(result.rejected),
            }
            st.success('Validated dataset saved to the local database and published. It survives app restarts. No automatic refresh is configured unless you link a saved file or SQL view below.')
        if source_mode in ('Linked Excel file (auto refresh)','SQL reporting view'):
            st.markdown('**Automatic refresh — save source and cleaning rules**')
            st.caption('Register a source only after reviewing the rules. Every future refresh re-runs these rules and blocks changed/invalid data. Invalid rows require manual review; the previous validated snapshot remains available.')
            if lookup is not None and enrich:
                st.warning('Linked lookups are not yet persisted for automatic refresh. Disable enrichment before registering, or prepare a joined reporting view.')
            if st.button('Save connection, cleaning profile and refresh now',disabled=not valid or bool(len(result.rejected)) or bool(lookup is not None and enrich),key=f'dps_register_{dataset}'):
                try:
                    _mode='excel_path' if source_mode.startswith('Linked') else 'sql_view'
                    _loc=_path if _mode=='excel_path' else view
                    _sheet=sheet if _mode=='excel_path' else None
                    register_source(dataset,_mode,_loc,_sheet,profile)
                    status=refresh_source(dataset,force=True)
                    if status=='updated':
                        virtual=load_snapshot(dataset)
                        st.session_state[f'dps_published_{dataset}']={
                            'name':virtual.name,'bytes':virtual.getvalue(),
                            'rows':len(result.accepted),'published_from':_mode,
                            'source_signature':'saved-auto-sync','exception_count':0,
                        }
                        st.success('Connected and persisted. On next app opening, the program will check this source automatically.')
                    else: st.error('Connection stored but refresh was blocked: '+status)
                except Exception as exc:
                    st.error(f'Automatic connection setup failed: {type(exc).__name__}: {exc}')
    _published_status(st)


def _published_status(st):
    st.markdown('#### Validated datasets (current session or SQLite cache)')
    for ds in ('current','history'):
        item=st.session_state.get(f'dps_published_{ds}')
        if item:
            st.success(f'{SCHEMAS[ds]["name"]}: {item["rows"]:,} records prepared · {item["exception_count"]:,} exceptions excluded')
        else:
            st.caption(SCHEMAS[ds]['name']+': no prepared dataset published')


def get_prepared_uploads(st):
    """Return only vetted virtual uploads; the JBP Master remains independent."""
    result={}
    for ds in ('current','history'):
        entry=st.session_state.get(f'dps_published_{ds}')
        if entry:
            result[ds]=VirtualUpload(entry['name'],entry['bytes'])
    return result
