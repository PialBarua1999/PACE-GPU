"""Optionally replay observed request sizes and a real UK grid shape as counterfactual input.

Never treat rescaled, independently sourced datasets as synchronous datacenter data.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .simulator import Request
from .config import Settings


def azure_requests_replay(path:Path,cfg:Settings):
    df=pd.read_csv(path)
    actual={str(x).strip().lower():x for x in df.columns}
    cols=['timestamp','contexttokens','generatedtokens']
    if any(x not in actual for x in cols):
        raise ValueError('Expected Azure 2023 columns: TIMESTAMP, ContextTokens, GeneratedTokens')
    z=df[[actual[k] for k in cols]].copy()
    z.columns=['timestamp','input_tokens','output_tokens']
    z['timestamp']=pd.to_datetime(z.timestamp,utc=True,errors='coerce')
    z['input_tokens']=pd.to_numeric(z.input_tokens,errors='coerce')
    z['output_tokens']=pd.to_numeric(z.output_tokens,errors='coerce')
    z=z.dropna().sort_values('timestamp').head(cfg.requests)
    z=z[(z.input_tokens>0)&(z.output_tokens>0)]
    if len(z)<2:raise ValueError('At least two valid Azure requests required')
    seconds=(z.timestamp-z.timestamp.iloc[0]).dt.total_seconds().to_numpy()
    if seconds[-1]<=0:raise ValueError('No positive time span in Azure trace')
    # Deliberate rescaling to common fixed synthetic experiment duration; document mapping!
    arrivals=seconds/seconds[-1]*(cfg.horizon_s*.72)
    reqs=[]
    for i,(arrival,row) in enumerate(zip(arrivals,z.itertuples(index=False))):
        reqs.append(Request(i,float(arrival),int(row.input_tokens),int(row.output_tokens),False,cfg.interactive_slo_ms))
    return reqs,{'classification':'REAL_AZURE_REQUEST_SIZES_AND_RELATIVE_ARRIVAL_PATTERN_RESCALED',
                 'note':'All requests treated interactive (true class labels unavailable). Original time span rescaled to 72% of model horizon; not synchronized with UK grid.',
                 'original_rows':len(reqs),'original_span_s':float(seconds[-1]),
                 'source_file':str(path)}


def parse_uk_carbon(path:Path):
    payload=json.loads(Path(path).read_text(encoding='utf-8'))
    items=payload.get('data',[])
    if isinstance(items,dict):items=[items]
    actual=[]; forecast=[]; dates=[]
    for i in items:
        ci=i.get('intensity',{})
        if not isinstance(ci,dict):continue
        a=ci.get('actual');f=ci.get('forecast')
        if a is None and f is None:continue
        actual.append(float(a) if a is not None else float('nan'))
        forecast.append(float(f) if f is not None else float('nan'))
        dates.append(i.get('from',''))
    if len(actual)<2:raise ValueError('UK CI must contain at least two actual/forecast intervals')
    a=np.array(actual,dtype=float);f=np.array(forecast,dtype=float)
    # Fail closed: actual observations are not forecasts. Do not interpolate
    # missing forecast slots and never substitute actual CI for a missing forecast.
    if not np.isfinite(a).all():
        raise ValueError('UK CI contains missing actual observations; provide a complete actual series or preprocess with a documented method')
    if not np.isfinite(f).all():
        raise ValueError('UK CI contains missing forecast observations; actual CI cannot be copied/interpolated as a forecast')
    if np.any(a<0) or np.any(f<0):raise ValueError('Negative UK CI values')
    return a,f,{'classification':'UK_NATIONAL_CARBON_ACTUAL_FORECAST_RESHAPED_FOR_COUNTERFACTUAL',
                'intervals':len(a),'period_start':dates[0],'period_end':dates[-1],
                'note':'Both virtual regions assigned SAME observed national grid signal; timestamps rescaled to synthetic simulation horizon, unrelated to Azure datacenter location.'}
