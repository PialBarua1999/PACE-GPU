"""Eighteen reproducible labelled figures (16 mandatory + 2 contextual)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import config as _config
from .config import DEVICES,Settings,carbon_at,forecast_at

CAP='SYNTHETIC / MODELLED — NOT LIVE GPU OR DATA-CENTER MEASUREMENTS'

def draw_all(folder:Path,cfg:Settings,reqs,results,summary:pd.DataFrame,studies:dict):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    output=[]
    def save(fig,filename):
        fig.text(.5,.012,CAP,ha='center',va='bottom',fontsize=7,color='#9b3e3e')
        # Fixed margins avoid expensive layout-engine passes on every figure and
        # keep batch generation stable on memory-constrained desktop machines.
        fig.subplots_adjust(left=.12,right=.97,top=.90,bottom=.24)
        fig.savefig(folder/(filename+'.png'),dpi=120,pil_kwargs={"compress_level":1})
        fig.savefig(folder/(filename+'.svg'))
        plt.close(fig)
        output.append(filename)
        print(f"[PACE-GPU] Figure generated: {filename}", flush=True)
    pace_events=results['pace_adaptive']['events']
    observation_end=max(float(cfg.horizon_s),float(pace_events.end_s.max()))
    x_intervals=np.arange(0,observation_end,5.0)
    x_plot=np.append(x_intervals,observation_end) if len(x_intervals)==0 or x_intervals[-1]<observation_end else x_intervals
    fig,ax=plt.subplots(figsize=(9,4))
    for region in ('Region_A','Region_B'):
        ax.plot(x_plot,[carbon_at(t,region) for t in x_plot],label=region)
    ax.set(xlabel='Time (s)',ylabel='Average CI (gCO₂e/kWh)',title='01 | Regional carbon-intensity variation');ax.legend();save(fig,'01_carbon_intensity_variation')
    fig,ax=plt.subplots(figsize=(9,4))
    for region in ('Region_A','Region_B'):
        ax.plot(x_plot,[carbon_at(t,region) for t in x_plot],label=region+' actual')
        ax.plot(x_plot,[forecast_at(t,region,cfg.seed,cfg.forecast_noise,slot_s=cfg.time_slot_s) for t in x_plot],':',alpha=.7,label=region+' issued forecast')
    ax.set(xlabel='Time (s)',ylabel='CI (gCO₂e/kWh)',title='02 | Actual synthetic CI vs forecast');ax.legend(ncol=2,fontsize=8);save(fig,'02_actual_vs_forecast_CI')
    pace_b=results['pace_adaptive']['batches']
    fig,ax=plt.subplots(figsize=(9,4))
    powers=[];utils=[]
    for t in x_plot:
        rows=pace_b[(pace_b.start_s<=t)&(pace_b.end_s>t)]
        used={r.gpu:r.power_w for r in rows.itertuples()}
        powers.append(sum(used.get(d.name,d.idle_w) for d in DEVICES))
        utils.append(100*len(used)/len(DEVICES))
    ax.plot(x_plot,powers);ax.set(xlabel='Time (s)',ylabel='GPU cluster power (W)',title='03 | Modelled cluster active + idle power');save(fig,'03_gpu_power_consumption')
    # Device-time utilization: busy GPU-seconds divided by provisioned GPU-seconds
    # in each interval, rather than the previous fraction of devices merely active.
    fig,ax=plt.subplots(figsize=(9,4));utils=[]
    step=5.0
    for t in x_intervals:
        end=min(t+step,observation_end)
        width=max(end-t,1e-9)
        busy=0.0
        for row in pace_b.itertuples(index=False):
            busy+=max(0.0,min(row.end_s,end)-max(row.start_s,t))
        utils.append(100.0*busy/(len(DEVICES)*width))
    ax.plot(x_intervals,utils)
    ax.set(xlabel='Time (s)',ylabel='GPU busy-time utilization (%)',ylim=(0,103),title='04 | Aggregate device-time utilization');save(fig,'04_gpu_utilization')
    sub=summary.set_index('policy');names=sub.index.tolist()
    def bars(idx,key,title,ylabel):
        fig,ax=plt.subplots(figsize=(11,4))
        values=sub[key].to_numpy(dtype=float)
        if key=='p99_interactive_ms' and {'p99_interactive_ci95_low_ms','p99_interactive_ci95_high_ms'}.issubset(sub.columns):
            low=sub['p99_interactive_ci95_low_ms'].to_numpy(dtype=float)
            high=sub['p99_interactive_ci95_high_ms'].to_numpy(dtype=float)
            yerr=np.vstack([np.maximum(0,values-low),np.maximum(0,high-values)])
            ax.bar(names,values,yerr=yerr,capsize=3)
            ax.set_yscale('log')
            ylabel='p99 E2E latency (ms, log scale)'
        elif key=='slo_violation_pct' and {'slo_failure_ci95_low_pct','slo_failure_ci95_high_pct'}.issubset(sub.columns):
            low=sub['slo_failure_ci95_low_pct'].to_numpy(dtype=float)
            high=sub['slo_failure_ci95_high_pct'].to_numpy(dtype=float)
            yerr=np.vstack([np.maximum(0,values-low),np.maximum(0,high-values)])
            ax.bar(names,values,yerr=yerr,capsize=3)
        else:
            ax.bar(names,values)
        ax.set(xlabel='Scheduling policy',ylabel=ylabel,title=f'{idx:02d} | {title}');ax.tick_params(axis='x',rotation=45,labelsize=8)
        save(fig,f'{idx:02d}_'+title.lower().replace(' ','_').replace('/','_').replace('–','_'))
    bars(5,'carbon_gco2e_per_1k_req','Carbon emissions comparison','gCO₂e / 1,000 requests')
    bars(6,'energy_kwh_per_1k_req','Energy consumption comparison','kWh / 1,000 requests')
    bars(7,'p99_interactive_ms','P99 interactive latency comparison','p99 E2E latency (ms)')
    bars(8,'slo_violation_pct','SLO violation comparison','Violations (%)')
    dec=results['pace_adaptive']['decisions']
    fig,ax=plt.subplots(figsize=(9,4));ax.step(dec.arrival_s,dec.safety_margin_ms,where='post')
    ax.set(xlabel='Arrival time (s)',ylabel='Modelled safety margin (ms)',title='09 | Adaptive safety-margin controller');save(fig,'09_adaptive_safety_margin')
    bars(10,'throughput_tokens_s','Throughput comparison','Successful output tokens / s (actual completion window)')
    fs=studies['forecast']
    fig,ax=plt.subplots(figsize=(9,4))
    for p in ('forecast_fixed','pace_adaptive'):
        df=fs[fs.policy==p].groupby('forecast_noise').agg(saving=('carbon_saving_vs_static_pct','mean'),violation=('slo_violation_pct','mean'))
        ax.plot(df.index,df.saving,marker='o',label=p+' carbon saving (%)')
        ax.plot(df.index,df.violation,marker='x',linestyle='--',label=p+' SLO violation (%)')
    ax.set(xlabel='Relative forecast-noise scale (modelled)',ylabel='Percent (%)',title='11 | Forecast error: carbon and SLO impact');ax.legend(fontsize=7);save(fig,'11_forecast_error_impact')
    br=studies['burst'];df=br[br.policy=='pace_adaptive'].groupby('burstiness').agg(latency=('p99_interactive_ms','mean'),saving=('carbon_saving_vs_static_pct','mean'))
    fig,ax=plt.subplots(figsize=(9,4));ax.plot(df.index,df.latency,marker='o',label='p99 interactive (ms)')
    ay=ax.twinx();ay.plot(df.index,df.saving,'--',marker='s',label='Carbon saving (%)',color='tab:orange')
    ax.set(xlabel='Burstiness multiplier',ylabel='p99 interactive E2E (ms)',title='12 | Bursty workload: latency and carbon impact');ay.set_ylabel('Carbon saving (%)');save(fig,'12_workload_burstiness_impact')
    sig=studies['carbon_signal'].pivot(index='policy',columns='carbon_signal',values='carbon_gco2e_per_1k_req').reindex(sub.index)
    fig,ax=plt.subplots(figsize=(9,4))
    signal_names=list(sig.columns)
    xpos=np.arange(len(sig.index),dtype=float)
    width=.78/max(1,len(signal_names))
    for k,signal_name in enumerate(signal_names):
        offset=(k-(len(signal_names)-1)/2)*width
        ax.bar(xpos+offset,sig[signal_name].to_numpy(dtype=float),width=width,label=str(signal_name))
    ax.set_xticks(xpos,sig.index.tolist())
    ax.legend(title='Carbon signal')
    if _config.OBSERVED_UK_AVG is not None:
        ax.text(.5,.93,'Marginal CI unavailable — not estimated',transform=ax.transAxes,ha='center',fontsize=11)
    ax.set(xlabel='Policy',ylabel='Modelled gCO₂e / 1,000 requests',title='13 | Average vs marginal signal availability');ax.tick_params(axis='x',rotation=45,labelsize=8);save(fig,'13_average_vs_marginal_CI')
    rt=results['pace_adaptive']['decisions'].copy()
    rt['bucket']=np.floor(rt.arrival_s/cfg.time_slot_s)*cfg.time_slot_s
    groups=rt.groupby(['bucket','region']).size().unstack(fill_value=0).reindex(columns=['Region_A','Region_B'],fill_value=0)
    fig,ax=plt.subplots(figsize=(9,4))
    if len(groups):
        ax.stackplot(groups.index.to_numpy(dtype=float),
                     groups['Region_A'].to_numpy(dtype=float),
                     groups['Region_B'].to_numpy(dtype=float),
                     labels=['Region_A','Region_B'],alpha=.65)
        ax.legend(loc='upper left')
    ax.set(xlabel='Arrival interval start (s)',ylabel=f'Requests / {cfg.time_slot_s:g}s forecast interval',title='14 | Cross-region routing decisions');save(fig,'14_cross_region_routing')
    ab=studies['ablation'].groupby('ablation').agg(saving=('carbon_saving_vs_static_pct','mean'),violations=('slo_violation_pct','mean')).sort_index()
    fig,ax=plt.subplots(figsize=(11,4));idx=np.arange(len(ab));ax.bar(idx-.2,ab.saving,width=.39,label='Carbon savings (%)');ax.bar(idx+.2,ab.violations,width=.39,label='SLO violations (%)')
    ax.set_xticks(idx,labels=ab.index.tolist(),rotation=30,ha='right');ax.set(xlabel='Disabled component',ylabel='Percent',title='15 | Mechanism ablation (model assumptions)');ax.legend();save(fig,'15_ablation_study')
    fig,ax=plt.subplots(figsize=(9,5));
    offsets={
        "static":(8,5),"latency_aware":(-115,-17),"performance_first":(-115,15),
        "oracle_milp":(8,14),"predictive_milp":(8,-19),"energy_first":(-74,-30),
        "carbon_greedy":(10,29),"reactive_carbon":(-110,14),
        "forecast_fixed":(8,17),"pace_adaptive":(8,-18),"round_robin":(8,5)
    }
    for row in summary.itertuples():
        ax.scatter(row.carbon_gco2e_per_1k_req,row.p99_interactive_ms,s=55)
        ax.annotate(row.policy,(row.carbon_gco2e_per_1k_req,row.p99_interactive_ms),
                    fontsize=7,xytext=offsets.get(row.policy,(5,5)),textcoords='offset points',
                    arrowprops=dict(arrowstyle='-',lw=.45,alpha=.4))
    ax.axhline(cfg.interactive_slo_ms,linestyle='--',alpha=.6,label=f'Interactive SLO {cfg.interactive_slo_ms:.0f} ms')
    ax.set_yscale('log')
    ax.set(xlabel='Modelled gCO₂e / 1,000 requests',ylabel='p99 interactive E2E (ms, log scale)',title='16 | Carbon–latency trade-off (log latency axis)');ax.legend(fontsize=8);save(fig,'16_carbon_latency_tradeoff')
    fig,ax=plt.subplots(figsize=(11,4))
    names_d=[d.name for d in DEVICES]
    powers=[d.active_w for d in DEVICES]
    decodes=[d.decode_tok_s for d in DEVICES]
    bars=ax.bar(names_d,powers)
    for bar,rate in zip(bars,decodes):
        ax.annotate(f'decode {rate:g} tok/s',
                    (bar.get_x()+bar.get_width()/2,bar.get_height()),
                    xytext=(0,4),textcoords='offset points',ha='center',va='bottom',fontsize=7,rotation=0)
    ax.set(ylabel='Active power proxy (W)',title='17 | Hypothetical GPU power; labels show decode rate (NOT vendor specifications)')
    ax.tick_params(axis='x',rotation=25,labelsize=8)
    save(fig,'17_gpu_assumption_matrix')
    fig,ax=plt.subplots(figsize=(9,4))
    arr=[r.arrival_s for r in reqs]
    ax.hist(arr,bins=30);ax.set(xlabel='Request arrival time (s)',ylabel='Requests per bin',title='18 | Interactive/batch workload arrivals and bursts');save(fig,'18_workload_arrival_distribution')
    return output
