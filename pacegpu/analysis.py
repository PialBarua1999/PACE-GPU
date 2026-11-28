"""Deterministic model sensitivity, ablation and paired-seed bootstrap summaries."""
from dataclasses import replace
import numpy as np
import pandas as pd
from . import config as _config
from .config import Settings
from .simulator import experiment, PRIMARY


def study_sensitivity(cfg: Settings, deep: bool=False):
    sensitivity=[]
    # Repeated same-seed paired comparisons: same requests across all policies.
    # The default run is a bounded pilot sensitivity design. --deep-analysis
    # expands seed counts and per-seed workload for a longer offline study.
    sensitivity_requests=min(cfg.requests,300 if deep else 150)
    nominal_seeds=20 if deep else 10
    other_seeds=5 if deep else 3
    scenario_seeds=5 if deep else 3
    for load in (.7,1.,1.4,1.8):
        seed_count=nominal_seeds if np.isclose(load,1.0) else other_seeds
        for seed in range(cfg.seed,cfg.seed+seed_count):
            c=replace(cfg,seed=seed,load=load,requests=sensitivity_requests)
            _,_,table=experiment(c,policies=PRIMARY)
            for row in table.to_dict('records'):
                sensitivity.append({**row,"seed":seed,"load":load,"scenario":"load_sensitivity"})
    robust=pd.DataFrame(sensitivity)
    forecast=[]
    for noise in (0.,.12,.3,.55):
        for seed in range(cfg.seed,cfg.seed+scenario_seeds):
            c=replace(cfg,seed=seed,forecast_noise=noise,requests=sensitivity_requests)
            _,_,tab=experiment(c,policies=("static","forecast_fixed","pace_adaptive"))
            for row in tab.to_dict('records'):
                forecast.append({**row,"forecast_noise":noise,"seed":seed})
    bursts=[]
    for burst in (1.,1.8,2.6,3.5):
        for seed in range(cfg.seed,cfg.seed+scenario_seeds):
            c=replace(cfg,seed=seed,burstiness=burst,requests=sensitivity_requests)
            _,_,tab=experiment(c,policies=("static","pace_adaptive"))
            for row in tab.to_dict('records'):
                bursts.append({**row,"burstiness":burst,"seed":seed})
    disabled={
        'Full PACE':{},'No adaptive margin':{'adaptive':False},
        'No forecast':{'prediction':False},
        'No spatial routing':{'spatial':False},
        'No temporal deferral':{'temporal':False},
        'No hypothetical DVFS':{'dvfs':False},
        'No microbatching':{'batching':False},
    }
    ab=[]
    for name,flags in disabled.items():
        for seed in range(cfg.seed,cfg.seed+scenario_seeds):
            c=replace(cfg,seed=seed,requests=sensitivity_requests,**flags)
            _,_,tab=experiment(c,policies=("static","pace_adaptive"))
            row=tab.iloc[1].to_dict()
            ab.append({**row,'ablation':name,'seed':seed})
    two=[]
    for kind in (('average',) if _config.OBSERVED_UK_AVG is not None else ('average','marginal')):
        c=replace(cfg,average_vs_marginal=kind)
        _,res,tab=experiment(c,policies=PRIMARY)
        for row in tab.to_dict('records'):
            two.append({**row,'carbon_signal':kind})
    return {'robustness':robust,'forecast':pd.DataFrame(forecast),
            'burst':pd.DataFrame(bursts),'ablation':pd.DataFrame(ab),
            'carbon_signal':pd.DataFrame(two)}


def paired_bootstrap(robust:pd.DataFrame, n_samples=5000, seed=99) -> dict:
    fixed=robust.loc[np.isclose(robust.load,1.)].pivot(index='seed',columns='policy',values='carbon_gco2e_per_1k_req').dropna()
    if 'static' not in fixed or 'pace_adaptive' not in fixed:raise ValueError('Pairing unavailable')
    ratios=100*(1-fixed['pace_adaptive']/fixed['static'])
    rng=np.random.default_rng(seed)
    boot=[]
    values=ratios.to_numpy()
    for i in range(n_samples):
        boot.append(float(np.mean(rng.choice(values,size=len(values),replace=True))))
    return {'measure':'SYNTHETIC_SCENARIO_PAIRED_SEED_BOOTSTRAP',
            'n_seeds':len(values),'mean_savings_pct':float(values.mean()),
            'ci_95_low_pct':float(np.percentile(boot,2.5)),
            'ci_95_high_pct':float(np.percentile(boot,97.5)),
            'interpretation':'Bootstrap interval across simulated seeds, NOT field-measured uncertainty or real-datacenter performance.',
            'seed_count_target':len(values),'sensitivity_request_cap':int(robust.loc[np.isclose(robust.load,1.0),'requests'].iloc[0])}


def bootstrap_p99_interactive(results:dict, n_samples:int=1000, seed:int=20261128) -> pd.DataFrame:
    """Batch-cluster bootstrap CI for successful interactive p99 latency.

    Requests sharing a batch have correlated service/queue conditions. Resampling
    whole batch clusters is preferable to pretending every request is independent.
    This remains within-one-synthetic-trace uncertainty, not field evidence.
    """
    if n_samples < 1:
        raise ValueError('n_samples must be at least 1')
    rows=[]
    for i,(policy,item) in enumerate(results.items()):
        events=item['events']
        selected=events.loc[(~events.flexible)&(events.status=='served')]
        n=len(selected)
        if n==0:
            rows.append({'policy':policy,'p99_interactive_sample_n':0,
                         'p99_interactive_ci95_low_ms':np.nan,
                         'p99_interactive_ci95_high_ms':np.nan,
                         'bootstrap_replicates':n_samples,
                         'bootstrap_clusters':0,
                         'uncertainty_type':'WITHIN_TRACE_BATCH_CLUSTER_BOOTSTRAP_NOT_FIELD_EVIDENCE'})
            continue
        if 'batch_id' in selected.columns:
            clusters=[g.e2e_ms.to_numpy(dtype=float) for _,g in selected.groupby('batch_id',sort=False)]
        else:
            # Backward-compatible fallback for legacy request logs without batch IDs.
            clusters=[np.asarray([v],dtype=float) for v in selected.e2e_ms.to_numpy(dtype=float)]
        k=len(clusters)
        rng=np.random.default_rng(seed+i)
        estimates=[]
        for _ in range(n_samples):
            sampled=rng.integers(0,k,size=k)
            sample=np.concatenate([clusters[j] for j in sampled])
            estimates.append(float(np.quantile(sample,.99,method='linear')))
        lo,hi=np.percentile(estimates,[2.5,97.5],method='linear')
        rows.append({'policy':policy,'p99_interactive_sample_n':n,
                     'p99_interactive_ci95_low_ms':float(lo),
                     'p99_interactive_ci95_high_ms':float(hi),
                     'bootstrap_replicates':n_samples,'bootstrap_clusters':k,
                     'uncertainty_type':'WITHIN_TRACE_BATCH_CLUSTER_BOOTSTRAP_NOT_FIELD_EVIDENCE'})
    return pd.DataFrame(rows)


def bootstrap_request_metrics(results:dict, n_samples:int=1000, seed:int=20261129) -> pd.DataFrame:
    """Batch-cluster bootstrap intervals for SLO and availability proportions.

    This is a within-trace uncertainty diagnostic. It does not represent independent
    datacenter trials or field-population inference. Requests in one batch are
    resampled together to preserve their shared service episode.
    """
    if n_samples < 1:
        raise ValueError('n_samples must be at least 1')
    rows=[]
    for i,(policy,item) in enumerate(results.items()):
        events=item['events']
        if len(events)==0:
            rows.append({'policy':policy,'request_metric_sample_n':0,'request_metric_clusters':0,
                         'slo_failure_ci95_low_pct':np.nan,'slo_failure_ci95_high_pct':np.nan,
                         'latency_miss_ci95_low_pct':np.nan,'latency_miss_ci95_high_pct':np.nan,
                         'availability_ci95_low_pct':np.nan,'availability_ci95_high_pct':np.nan,
                         'request_metric_bootstrap_replicates':n_samples,
                         'request_metric_uncertainty_type':'WITHIN_TRACE_BATCH_CLUSTER_BOOTSTRAP_NOT_FIELD_EVIDENCE'})
            continue
        if 'batch_id' in events.columns:
            grouped=events.groupby('batch_id',sort=False)
            clusters=[(g['violation'].astype(bool).to_numpy() | g['failure'].astype(bool).to_numpy(),
                       g['violation'].astype(bool).to_numpy(),
                       (g['status'].astype(str).to_numpy()=='served')) for _,g in grouped]
        else:
            clusters=[(np.asarray([bool(v or f)]),np.asarray([bool(v)]),np.asarray([str(st)=='served']))
                      for v,f,st in zip(events['violation'],events['failure'],events['status'])]
        k=len(clusters)
        rng=np.random.default_rng(seed+i)
        estimates=np.empty((n_samples,3),dtype=float)
        for b in range(n_samples):
            picks=rng.integers(0,k,size=k)
            combined=np.concatenate([clusters[j][0] for j in picks])
            latency=np.concatenate([clusters[j][1] for j in picks])
            served=np.concatenate([clusters[j][2] for j in picks])
            estimates[b,0]=100.0*np.mean(combined)
            estimates[b,1]=100.0*np.mean(latency)
            estimates[b,2]=100.0*np.mean(served)
        lo,hi=np.percentile(estimates,[2.5,97.5],axis=0,method='linear')
        rows.append({'policy':policy,'request_metric_sample_n':len(events),'request_metric_clusters':k,
                     'slo_failure_ci95_low_pct':float(lo[0]),'slo_failure_ci95_high_pct':float(hi[0]),
                     'latency_miss_ci95_low_pct':float(lo[1]),'latency_miss_ci95_high_pct':float(hi[1]),
                     'availability_ci95_low_pct':float(lo[2]),'availability_ci95_high_pct':float(hi[2]),
                     'request_metric_bootstrap_replicates':n_samples,
                     'request_metric_uncertainty_type':'WITHIN_TRACE_BATCH_CLUSTER_BOOTSTRAP_NOT_FIELD_EVIDENCE'})
    return pd.DataFrame(rows)
