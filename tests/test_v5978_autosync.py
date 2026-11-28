"""Portable, offline local persistence & refresh regression tests (no SQL needed)."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import sys
from io import BytesIO
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from data_prep_studio_v5977 import prepare_dataframe,recommended_mapping
from data_sync_v5978 import (register_source,refresh_source,load_snapshot,
    snapshot_details,source_details,disable_source,backup_database)

folder=Path(__file__).resolve().parent.parent
base={
 'Store':'Store 001','Category':'Laundry Detergent','SKU':'LD001','Product':'Detergent 1L','Brand':'Sample',
 'Weekly_Units':120,'Unit_Price':7.0,'Unit_Cost':4.2,'Gross_Margin_Pct':0.4,
 'Current_Stock_Units':300,'Safety_Stock_Units':80,'Lead_Time_Days':7,
 'Target_Stock_Weeks':4.0,'Best_Before_Date':'2028-01-01',
 'Current_Facings':3,'Min_Facings':1,'Max_Facings':8,'Current_Shelf':1,
 'Width_cm':10,'Depth_cm':20,'Height_cm':30
}
rows=[]
for store in ('Store 001','Store 002'):
    for n in range(1,5):
        rows.append({**base,'Store':store,'SKU':f'LD{n:03d}'})
frame=pd.DataFrame(rows)
profile={'schema_version':1,'dataset':'current',
    'mapping':recommended_mapping(frame.columns.tolist(),'current'),
    'rules':{'trim_text':True,'uppercase_ids':False,'transaction_grain':False,
             'week_starts_monday':True,'numeric_locale':'Conservative (auto)','day_first':True}}
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp); db=tmp/'data'/'planogram_sync.sqlite3'
    source=tmp/'store.xlsx'
    def save(df):
        with pd.ExcelWriter(source,engine='xlsxwriter') as writer:
            df.to_excel(writer,sheet_name='Planogram Data',index=False)
    save(frame)
    register_source('current','excel_path',str(source),'Planogram Data',profile,db_path=db)
    assert refresh_source('current',db_path=db)=='updated',source_details(db)['current']['last_error']
    assert snapshot_details(db)['current']['rows']==8
    assert refresh_source('current',db_path=db)=='unchanged'
    h1=snapshot_details(db)['current']['sha256']
    print('PASS: saved connection, 8 validated records, SQLite persistence')

    changed=frame.copy(); changed.loc[0,'Weekly_Units']=175; save(changed)
    assert refresh_source('current',db_path=db)=='updated'
    h2=snapshot_details(db)['current']['sha256'];assert h2!=h1
    print('PASS: changed Excel automatically replaces the validated snapshot')

    save(changed.loc[changed['Store'].eq('Store 001')])
    assert refresh_source('current',db_path=db).startswith('error:')
    assert snapshot_details(db)['current']['sha256']==h2
    print('PASS: missing store blocks changed import, preserves last good data')

    source.write_bytes(b'corrupt')
    assert refresh_source('current',db_path=db).startswith('error:')
    assert load_snapshot('current',db).getvalue().startswith(b'PK')
    print('PASS: corrupt source preserved old snapshot and displayed error status')

    # Structural validation and persistence for independent, multi-sheet JBP Excel.
    jbp=tmp/'jbp.xlsx'
    with pd.ExcelWriter(jbp,engine='xlsxwriter') as writer:
        frame.to_excel(writer,sheet_name='Planogram Data',index=False)
        pd.DataFrame({'Supplier':['Demo'],'Target':[100]}).to_excel(writer,sheet_name='JBP Targets',index=False)
        pd.DataFrame({'Supplier':['Demo'],'Action':['Review']}).to_excel(writer,sheet_name='JBP Action Plan',index=False)
    register_source('jbp','excel_path',str(jbp),db_path=db)
    assert refresh_source('jbp',db_path=db)=='updated'
    assert load_snapshot('jbp',db).name=='jbp.xlsx'
    print('PASS: multi-sheet Supplier/JBP Master survives app sessions separately')

    copied=backup_database(db_path=db)
    assert copied.is_file() and copied.stat().st_size>0
    disable_source('current',db_path=db)
    assert refresh_source('current',db_path=db)=='not configured'
    assert load_snapshot('current',db)
    print('PASS: backup and disabling automatic refresh without deleting saved data')

# Code-preservation verification against V5.9.77 AST fingerprints.
expected=json.loads((folder/'v5977_function_fingerprints.json').read_text(encoding='utf-8'))
new=ast.parse((folder/'Planogram_V5978_AutoSync.py').read_text(encoding='utf-8'))
actual={node.name:hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
        for node in new.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))}
assert expected==actual,'Legacy top-level functions unexpectedly changed'
print(f'PASS: all {len(expected)} legacy business/helper functions preserved')
print('PASS: V5.9.78 self-contained regression checks')
