"""V5.9.78 local-first persistence and opt-in automatic source refresh.

Stores the last VALIDATED workbook and mapping profile in SQLite. Registered
file paths and allowlisted SQL views are read-only, and finance/Planogram data
is never overwritten when an automatic refresh fails.

Single-user/local Streamlit installation only. Do not expose the Studio to
untrusted users without adding authentication, authorization and path policy.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
import zlib

import pandas as pd

from data_prep_studio_v5977 import (
    SCHEMAS, VirtualUpload, _load_excel_or_csv, fetch_sql_view,
    make_virtual_workbook, prepare_dataframe, MAX_SOURCE_ROWS,
)

# Keep the SQLite/WAL files OUTSIDE OneDrive-synchronized source folders on Windows.
# A custom directory can be selected with PLANOGRAM_DATA_DIR.
_DEFAULT_ROOT = (Path(os.environ['LOCALAPPDATA']) / 'PlanogramOptimizer' / 'data'
                 if os.name == 'nt' and os.environ.get('LOCALAPPDATA')
                 else Path(__file__).resolve().parent / 'data')
DB_PATH = Path(os.environ.get('PLANOGRAM_DATA_DIR', str(_DEFAULT_ROOT))) / 'planogram_sync.sqlite3'
MAX_FILE_BYTES = 100 * 1024 * 1024
JBP_SHEETS = {'Planogram Data', 'JBP Targets', 'JBP Action Plan'}
DATASETS = {'current','history','jbp'}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _connect(db_path=None):
    path=Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(path,timeout=20)
    conn.row_factory=sqlite3.Row
    conn.execute('PRAGMA busy_timeout=20000')
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('''CREATE TABLE IF NOT EXISTS sources (
        dataset TEXT PRIMARY KEY, mode TEXT NOT NULL, location TEXT NOT NULL,
        sheet TEXT, profile_json TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1,
        fingerprint TEXT, last_checked TEXT, last_success TEXT, last_error TEXT
    )''')
    conn.execute('''CREATE TABLE IF NOT EXISTS snapshots (
        dataset TEXT PRIMARY KEY, name TEXT NOT NULL, packed BLOB NOT NULL,
        sha256 TEXT NOT NULL, rows INTEGER NOT NULL, exceptions INTEGER NOT NULL,
        origin TEXT NOT NULL, published_at TEXT NOT NULL
    )''')
    return conn


def source_details(db_path=None) -> dict:
    with _connect(db_path) as conn:
        return {row['dataset']:dict(row) for row in conn.execute('SELECT * FROM sources')}


def snapshot_details(db_path=None) -> dict:
    with _connect(db_path) as conn:
        return {row['dataset']:{k:row[k] for k in row.keys() if k!='packed'}
                for row in conn.execute('SELECT * FROM snapshots')}


def load_snapshot(dataset, db_path=None):
    if dataset not in DATASETS: raise ValueError('Unknown dataset')
    with _connect(db_path) as conn:
        row=conn.execute('SELECT * FROM snapshots WHERE dataset=?',(dataset,)).fetchone()
    if not row: return None
    payload=zlib.decompress(row['packed'])
    if hashlib.sha256(payload).hexdigest()!=row['sha256']:
        raise ValueError(f'{dataset}: last validated snapshot checksum mismatch')
    return VirtualUpload(row['name'],payload)


def persist_snapshot(dataset, payload, name, rows, exceptions=0, origin='manual', *, db_path=None, fingerprint=None):
    if dataset not in DATASETS: raise ValueError('Unknown dataset')
    if not payload or len(payload)>MAX_FILE_BYTES: raise ValueError('Snapshot is empty or oversized')
    if not str(name).lower().endswith('.xlsx'): raise ValueError('Snapshots must be XLSX')
    digest=hashlib.sha256(payload).hexdigest()
    timestamp=_now()
    with _connect(db_path) as conn:
        conn.execute('''INSERT INTO snapshots (dataset,name,packed,sha256,rows,exceptions,origin,published_at)
            VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(dataset) DO UPDATE SET
            name=excluded.name, packed=excluded.packed, sha256=excluded.sha256,
            rows=excluded.rows, exceptions=excluded.exceptions, origin=excluded.origin,
            published_at=excluded.published_at''',
            (dataset,name,sqlite3.Binary(zlib.compress(bytes(payload),6)),digest,int(rows),int(exceptions),origin,timestamp))
        if fingerprint is not None:
            conn.execute('''UPDATE sources SET fingerprint=?,last_checked=?,last_success=?,last_error=NULL
                WHERE dataset=?''',(fingerprint,timestamp,timestamp,dataset))
    return digest


def backup_database(*, db_path=None):
    """Consistent on-demand backup, including active WAL pages."""
    target=Path(db_path or DB_PATH)
    target.parent.mkdir(parents=True,exist_ok=True)
    folder=target.parent / 'backups'
    folder.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    dest=folder / f'planogram_sync_{stamp}.sqlite3'
    with _connect(target) as source:
        with sqlite3.connect(dest) as backup:
            source.backup(backup)
    return dest


def _path_bytes(location, suffixes):
    path=Path(location).expanduser()
    if not path.is_file(): raise FileNotFoundError(f'Source file unavailable: {location}')
    if path.suffix.lower() not in suffixes: raise ValueError('Unsupported source file type')
    if path.stat().st_size>MAX_FILE_BYTES: raise ValueError('Source is larger than the 100 MB safety limit')
    return path, path.read_bytes()


def _validate_jbp(payload):
    from io import BytesIO
    xls=pd.ExcelFile(BytesIO(payload))
    missing=JBP_SHEETS-set(xls.sheet_names)
    if missing: raise ValueError('JBP Master missing required sheets: '+', '.join(sorted(missing)))
    # Legacy readers use the original workbook; do not flatten or transform sheets.
    top=pd.read_excel(xls,sheet_name='Planogram Data',nrows=3)
    if top.empty: raise ValueError('JBP Master Planogram Data sheet is empty')
    return len(xls.sheet_names)


def register_source(dataset, mode, location, sheet=None, profile=None, *, db_path=None):
    if dataset not in DATASETS: raise ValueError('Unknown data model')
    if mode not in ('excel_path','sql_view'): raise ValueError('Unsupported connection type')
    if dataset=='jbp' and mode!='excel_path':
        raise ValueError('Multi-sheet JBP Master currently supports a linked XLSX path only')
    if not location.strip(): raise ValueError('Source location cannot be empty')
    # This registration is a local administrator action, not a permission bypass.
    if mode=='excel_path':
        _path_bytes(location, {'.xlsx'} if dataset=='jbp' else {'.xlsx','.csv'})
    if dataset!='jbp':
        if not isinstance(profile,dict) or profile.get('dataset')!=dataset or not profile.get('mapping'):
            raise ValueError('Save an explicit, validated cleaning profile first')
    with _connect(db_path) as conn:
        conn.execute('''INSERT INTO sources (dataset,mode,location,sheet,profile_json,enabled)
          VALUES (?,?,?,?,?,1) ON CONFLICT(dataset) DO UPDATE SET
          mode=excluded.mode,location=excluded.location,sheet=excluded.sheet,
          profile_json=excluded.profile_json,enabled=1,
          fingerprint=NULL,last_checked=NULL,last_error=NULL''',
          (dataset,mode,location,sheet,json.dumps(profile or {},ensure_ascii=False)))


def disable_source(dataset, *, db_path=None):
    with _connect(db_path) as conn:
        conn.execute('UPDATE sources SET enabled=0 WHERE dataset=?',(dataset,))


def _set_error(dataset, msg, db_path=None):
    with _connect(db_path) as conn:
        conn.execute('UPDATE sources SET last_checked=?,last_error=? WHERE dataset=?',
                     (_now(),str(msg)[:700],dataset))


def _raw_from_source(source):
    mode,location,ds=source['mode'],source['location'],source['dataset']
    if mode=='excel_path':
        path,payload=_path_bytes(location,{'.xlsx'} if ds=='jbp' else {'.xlsx','.csv'})
        signature=hashlib.sha256(payload).hexdigest()
        if ds=='jbp':
            rows=_validate_jbp(payload)
            return payload,False,signature,rows
        upload=VirtualUpload(path.name,payload)
        raw,too_large,sheets=_load_excel_or_csv(upload,sheet=source['sheet'])
        if source['sheet'] and path.suffix.lower()=='.xlsx' and source['sheet'] not in sheets:
            raise ValueError('Previously selected worksheet is missing')
        return raw,too_large,signature,len(raw)
    if mode=='sql_view':
        if ds=='jbp': raise ValueError('JBP SQL adapter not yet configured')
        raw,too_large=fetch_sql_view(location,max_rows=MAX_SOURCE_ROWS)
        # Full result gets checked; SQL sources refresh on each new session.
        signature=hashlib.sha256(pd.util.hash_pandas_object(raw.astype(str),index=False).values.tobytes()).hexdigest()
        return raw,too_large,signature,len(raw)
    raise ValueError('Unsupported connection mode')


def refresh_source(dataset, *, db_path=None, force=False):
    """Try to atomically replace last-good data; never delete it on an error."""
    with _connect(db_path) as conn:
        row=conn.execute('SELECT * FROM sources WHERE dataset=?',(dataset,)).fetchone()
        source=dict(row) if row else None
    if not source or not source['enabled']: return 'not configured'
    try:
        raw,too_large,signature,source_rows=_raw_from_source(source)
        if too_large:
            raise ValueError('Source exceeds bounded batch size; data not updated')
        if not force and signature==source['fingerprint'] and load_snapshot(dataset,db_path):
            with _connect(db_path) as conn:
                conn.execute('UPDATE sources SET last_checked=?,last_error=NULL WHERE dataset=?',(_now(),dataset))
            return 'unchanged'
        if dataset=='jbp':
            payload=raw
            filename=Path(source['location']).name
            rows=source_rows
            exceptions=0
        else:
            profile=json.loads(source['profile_json'])
            rules=profile.get('rules',{})
            mapping=profile.get('mapping',{})
            if not mapping: raise ValueError('Saved column mapping is empty')
            result=prepare_dataframe(raw,mapping,dataset,**{k:v for k,v in rules.items()
                 if k in ('transaction_grain','week_starts_monday','trim_text','uppercase_ids',
                          'numeric_locale','day_first')})
            if result.blocker or result.accepted.empty:
                raise ValueError('Validation failed or returned no valid rows')
            if result.stats['rejected']:
                raise ValueError(f"{result.stats['rejected']} exception rows; manual review required before replacing last-good data")
            previous=load_snapshot(dataset,db_path)
            if previous:
                from io import BytesIO
                sheet_name='Planogram Data' if dataset=='current' else 'Weekly Sales'
                previous_frame=pd.read_excel(BytesIO(previous.getvalue()),sheet_name=sheet_name,dtype={'Store':str,'SKU':str})
                if len(result.accepted)<max(1,int(len(previous_frame)*0.8)):
                    raise ValueError('More than 20% of previously published records are missing; review source scope')
                if {'Store','Category'}.issubset(previous_frame.columns) and {'Store','Category'}.issubset(result.accepted.columns):
                    old_groups=set(map(tuple,previous_frame[['Store','Category']].astype(str).drop_duplicates().values.tolist()))
                    new_groups=set(map(tuple,result.accepted[['Store','Category']].astype(str).drop_duplicates().values.tolist()))
                    if not old_groups.issubset(new_groups):
                        raise ValueError('Previously validated store/category groups disappeared; review before publishing')
            virtual=make_virtual_workbook(dataset,result.accepted)
            payload=virtual.getvalue();filename=virtual.name
            rows=result.stats['accepted']; exceptions=0
        persist_snapshot(dataset,payload,filename,rows,exceptions,origin=source['mode'],
                         db_path=db_path,fingerprint=signature)
        return 'updated'
    except Exception as exc:
        _set_error(dataset,f'{type(exc).__name__}: {exc}',db_path)
        return 'error: '+str(exc)


def refresh_all(*, db_path=None):
    return {ds:refresh_source(ds,db_path=db_path) for ds in source_details(db_path)}


def hydrate_published(st, *, db_path=None):
    """Rebuild virtual uploaded files across Streamlit restarts; never load unvalidated raw data."""
    for ds in ('current','history'):
        key=f'dps_published_{ds}'
        if key not in st.session_state:
            virtual=load_snapshot(ds,db_path)
            if virtual:
                info=snapshot_details(db_path)[ds]
                st.session_state[key]={
                    'name':virtual.name,'bytes':virtual.getvalue(),'rows':info['rows'],
                    'exception_count':info['exceptions'],'published_from':info['origin'],
                    'source_signature':'persisted:'+info['sha256'][:16],
                }


def get_jbp_upload(*, db_path=None):
    return load_snapshot('jbp',db_path)
