# Setup
import os, time, shutil, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_URL = 'https://data.cityofnewyork.us/api/views/43nn-pn8j/rows.csv?accessType=DOWNLOAD'
SNAPSHOT = 'raw_snapshot.csv'
FIG = 'figures'
os.makedirs(FIG, exist_ok=True)

if not os.path.exists(SNAPSHOT):
    for attempt in range(6):
        try:
            print('downloading (attempt', attempt + 1, ')...')
            with urllib.request.urlopen(DATA_URL, timeout=600) as r, open(SNAPSHOT, 'wb') as w:
                shutil.copyfileobj(r, w)
            break
        except Exception as e:
            print('  fail:', e)
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))

raw = pd.read_csv(SNAPSHOT, low_memory=False)
print('rows:', len(raw), '| cols:', len(raw.columns))
raw.head()

cols = ['CAMIS','DBA','BORO','CUISINE DESCRIPTION','INSPECTION DATE','ACTION',
        'VIOLATION CODE','VIOLATION DESCRIPTION','CRITICAL FLAG','SCORE','GRADE',
        'GRADE DATE','INSPECTION TYPE','Latitude','Longitude','ZIPCODE','BIN','BBL']
print('present columns (of interest):', [c for c in cols if c in raw.columns])
print('\ndtypes:'); print(raw.dtypes.value_counts())
print('\nmissing (top 12):')
print(raw.isna().mean().sort_values(ascending=False).head(12).round(3))

# Dates: the 1900-01-01 placeholder is not a real visit
raw['INSPECTION DATE'] = pd.to_datetime(raw['INSPECTION DATE'], errors='coerce')
placeholder = (raw['INSPECTION DATE'] == '1900-01-01').sum()
print('rows dated 1900-01-01 (placeholder):', placeholder)
print('date range (all):', raw['INSPECTION DATE'].min(), '->', raw['INSPECTION DATE'].max())
print('rows per year:'); print(raw['INSPECTION DATE'].dt.year.value_counts().sort_index())

print('GRADE counts:'); print(raw['GRADE'].value_counts(dropna=False))
print('\nSCORE describe:'); print(raw['SCORE'].describe().round(2))
band = pd.cut(raw['SCORE'], bins=[-1, 13, 27, float('inf')], labels=['0-13','14-27','28+'])
print('\nscore band vs grade crosstab:')
print(pd.crosstab(band, raw['GRADE'], margins=True))

types = raw['INSPECTION TYPE'].value_counts(dropna=False)
print('inspection type counts (top 15):'); print(types.head(15))
re = raw[raw['INSPECTION TYPE'].str.casefold().str.strip().eq('cycle inspection / re-inspection')]
print('\ncycle re-inspection rows:', len(re))
print('cycle re-inspection grades:'); print(re['GRADE'].value_counts(dropna=False))

print('BORO counts:'); print(raw['BORO'].value_counts(dropna=False))
cuisine = raw['CUISINE DESCRIPTION'].value_counts()
print('\ntop 12 cuisines:'); print(cuisine.head(12))
abc = raw[raw['GRADE'].isin(['A','B','C'])].copy()
abc['bc'] = abc['GRADE'].isin(['B','C']).astype(int)
print('\nB/C share by borough:')
print(abc.groupby('BORO')['bc'].agg(['mean','size']).round(3))

print('CRITICAL FLAG counts:'); print(raw['CRITICAL FLAG'].value_counts(dropna=False))
print('\ncitation-grain: # violation rows per CAMIS-date')
print(raw.groupby(['CAMIS','INSPECTION DATE']).size().describe().round(2))
print('\nmost common violation codes (top 10):')
print(raw['VIOLATION CODE'].value_counts().head(10))

visits = re.drop_duplicates(subset=['CAMIS','INSPECTION DATE','INSPECTION TYPE']).copy()
visits['year'] = visits['INSPECTION DATE'].dt.year
visits['bc'] = visits['GRADE'].isin(['B','C']).astype(int)
graded = visits[visits['GRADE'].isin(['A','B','C'])]
print('cycle re-inspection visits:', len(visits), '| graded:', len(graded))
print('B/C base rate (all graded):', round(graded['bc'].mean(), 4))
print('\nB/C rate by year:')
print(graded.groupby('year')['bc'].agg(['mean','size']).round(3))

per = visits.groupby('CAMIS').agg(n=('INSPECTION DATE','size'),
                                  first=('INSPECTION DATE','min'),
                                  last=('INSPECTION DATE','max'))
print('visits per CAMIS:'); print(per['n'].describe().round(2))
print('\nestablishments with >1 visit:', (per['n'] > 1).sum(), '/', len(per))
print('\nfirst vs last visit span (days):')
print((per['last'] - per['first']).dt.days.describe().round(1))

summary = {
    'citation_rows_total': len(raw),
    'placeholder_1900_rows': int(placeholder),
    'date_min': str(raw['INSPECTION DATE'].min().date()),
    'date_max': str(raw['INSPECTION DATE'].max().date()),
    'unique_camis': int(raw['CAMIS'].nunique()),
    'cycle_reinspection_rows': int(len(re)),
    'graded_cycle_reinspection': int(len(graded)),
    'BC_base_rate': round(float(graded['bc'].mean()), 4),
    'boroughs': int(raw['BORO'].nunique()),
    'top_cuisine': cuisine.index[0] if len(cuisine) else None,
}
import json as _json
print(_json.dumps(summary, indent=2, default=str))
graded.groupby('year')['bc'].mean().plot(marker='o', figsize=(7,3.5),
    title='B/C rate by year (graded cycle re-inspections)')
plt.axhline(graded['bc'].mean(), ls='--', color='gray', label='overall')
plt.ylabel('B/C share'); plt.legend(); plt.tight_layout()
plt.savefig(FIG + '/bc_rate_by_year.png', dpi=160); plt.show()
print('\nfigure saved to', FIG)
