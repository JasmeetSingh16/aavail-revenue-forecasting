from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from data_ingestion import ingest,daily

HORIZON=30

def features(series, date):
    d=pd.Timestamp(date).normalize()
    past=series.loc[series.index<d]
    if len(past)<90: raise ValueError('Need 90 days of history before target date')
    if d>past.index[-1]+pd.Timedelta(days=1): raise ValueError('Target date exceeds available history')
    return [past.tail(n).sum() for n in (7,14,30,60,90)]+[np.sin(2*np.pi*d.dayofyear/365.25),np.cos(2*np.pi*d.dayofyear/365.25)]

def dataset(series):
    dates=series.index[90:len(series)-HORIZON+1]
    X=np.array([features(series,d) for d in dates])
    y=np.array([series.loc[d:d+pd.Timedelta(days=29)].sum() for d in dates])
    return X,y,dates

def train(data_dir,model_dir,report_dir):
    df=ingest(data_dir); model_dir=Path(model_dir); report_dir=Path(report_dir)
    model_dir.mkdir(parents=True,exist_ok=True); report_dir.mkdir(parents=True,exist_ok=True)
    results=[]; comparisons=[]; bundle={}
    for country in ['all']+sorted(df.country.unique().tolist()):
        series=daily(df,country); X,y,dates=dataset(series)
        split=int(len(y)*.8); end=split-HORIZON+1
        if end<10 or split>=len(y): raise ValueError('Insufficient history for chronological holdout')
        estimators={'ridge':Ridge(alpha=10),'forest':RandomForestRegressor(n_estimators=60,min_samples_leaf=4,random_state=42,n_jobs=1),'boosting':GradientBoostingRegressor(random_state=42,max_depth=2)}
        scores={}; preds={}
        baseline=X[split:,2]; scores['baseline']=mean_absolute_error(y[split:],baseline)
        for name,est in estimators.items():
            est.fit(X[:end],y[:end]); preds[name]=est.predict(X[split:]); scores[name]=mean_absolute_error(y[split:],preds[name])
        best=min(scores,key=scores.get)
        for name,score in scores.items(): results.append({'country':country,'model':name,'mae':score,'selected':name==best})
        chosen=preds[best] if best!='baseline' else baseline
        comparisons.extend({'country':country,'date':str(d.date()),'actual':float(a),'baseline':float(b),'prediction':float(p)} for d,a,b,p in zip(dates[split:],y[split:],baseline,chosen))
        fitted=estimators[best].fit(X,y) if best!='baseline' else None
        bundle[country]={'model':fitted,'name':best,'series':series,'mae':scores[best],'version':pd.Timestamp.now(tz='UTC').isoformat()}
    joblib.dump(bundle,model_dir/'models.joblib')
    pd.DataFrame(results).to_csv(report_dir/'metrics.csv',index=False)
    pd.DataFrame(comparisons).to_csv(report_dir/'comparison.csv',index=False)
    return results

def predict(model_dir,country,date):
    bundle=joblib.load(Path(model_dir)/'models.joblib')
    if country not in bundle: raise ValueError('Unknown country')
    entry=bundle[country]; d=pd.Timestamp(date)
    # Final model is trained on all historical labels; historical dates are not out-of-sample.
    if d.normalize()!=entry['series'].index[-1]+pd.Timedelta(days=1):
        # Fit using only labels fully observable before requested date to prevent leakage.
        series=entry['series'].loc[entry['series'].index<d.normalize()]
        x=features(series,d); X,y,_=dataset(series)
        if len(y)<10: raise ValueError('Insufficient training history for requested date')
        from sklearn.base import clone
        est=clone(entry['model']).fit(X,y) if entry['model'] is not None else None
    else:
        x=features(entry['series'],d); est=entry['model']
    value=x[2] if est is None else est.predict([x])[0]
    return {'country':country,'date':str(d.date()),'prediction':float(value),'model_version':entry['version'],'model':entry['name']}
