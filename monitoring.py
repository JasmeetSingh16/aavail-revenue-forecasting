import pandas as pd
from logger import read_logs
from data_ingestion import ingest,daily

def monitor(log_path,data_dir):
    df=ingest(data_dir); rows=[]
    for item in read_logs(log_path):
        if item.get('request_type')!='predict': continue
        d=pd.Timestamp(item['date']); end=d+pd.Timedelta(days=29)
        if d<df.date.min() or end>df.date.max(): continue
        actual=float(daily(df,item['country']).loc[d:end].sum())
        rows.append({**item,'actual':actual,'absolute_error':abs(actual-item['prediction'])})
    return pd.DataFrame(rows)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--logs',default='logs/events.jsonl'); p.add_argument('--data',default='cs-production'); args=p.parse_args()
    frame=monitor(args.logs,args.data)
    if frame.empty: print('No matured forecasts available')
    else: print(frame.groupby('country').absolute_error.agg(['mean','count']).to_string())
