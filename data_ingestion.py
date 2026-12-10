from pathlib import Path
import pandas as pd

def ingest(directory):
    frames=[]
    for path in sorted(Path(directory).glob('*.json')):
        df=pd.read_json(path)
        df.columns=[str(c).strip().lower().replace(' ','_') for c in df.columns]
        df=df.rename(columns={'price':'revenue','times_viewed':'views','stream_views':'views','total_price':'revenue'})
        # Some source files use different names; inspect source schema before training.
        if 'date' not in df:
            df['date']=pd.to_datetime(df[['year','month','day']],errors='coerce')
        else:
            df['date']=pd.to_datetime(df['date'],errors='coerce')
        required=['date','country','revenue']
        if not set(required).issubset(df):
            raise ValueError(f'{path}: missing {set(required)-set(df.columns)}')
        df['revenue']=pd.to_numeric(df['revenue'],errors='coerce')
        df['country']=df['country'].astype('string').str.strip()
        frames.append(df.dropna(subset=required))
    if not frames: raise ValueError('No JSON files found')
    return pd.concat(frames,ignore_index=True)

def daily(df,country='all'):
    subset=df if country=='all' else df[df.country==country]
    if subset.empty: raise ValueError('Unknown country')
    index=pd.date_range(df.date.min().normalize(),df.date.max().normalize(),freq='D')
    return subset.groupby(subset.date.dt.normalize()).revenue.sum().reindex(index,fill_value=0).astype(float)
