from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from data_ingestion import ingest,daily

def charts(data_dir='cs-train',report_dir='reports'):
    out=Path(report_dir); out.mkdir(exist_ok=True,parents=True)
    df=ingest(data_dir)
    daily(df).plot(title='Daily revenue',figsize=(11,4)); plt.tight_layout(); plt.savefig(out/'daily_revenue.png'); plt.close()
    df.groupby('country').revenue.sum().nlargest(10).sort_values().plot.barh(title='Revenue by country'); plt.tight_layout(); plt.savefig(out/'country_revenue.png'); plt.close()
    df.groupby(df.date.dt.to_period('M')).size().plot.bar(title='Monthly transaction records'); plt.tight_layout(); plt.savefig(out/'monthly_transactions.png'); plt.close()
    comparison=pd.read_csv(out/'comparison.csv'); comparison=comparison[comparison.country=='all'].copy(); comparison['date']=pd.to_datetime(comparison.date)
    comparison.set_index('date')[['actual','baseline','prediction']].plot(title='Chronological holdout: 30-day revenue',figsize=(11,4)); plt.tight_layout(); plt.savefig(out/'baseline_comparison.png'); plt.close()

if __name__=='__main__': charts()
