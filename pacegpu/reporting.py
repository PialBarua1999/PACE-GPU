"""Deterministic pipeline, publication gate, machine-readable outputs and HTML gallery."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
import platform
import html
import json
import numpy as np
import pandas as pd
from .config import Settings,DEVICES,carbon_at,forecast_at,MODEL_PROFILE
from .evidence import create_review_register,sha256_file,write_sha256_manifest
from .public_data import calibration_coverage
from .simulator import experiment,PRIMARY,POLICIES
from .analysis import study_sensitivity,paired_bootstrap,bootstrap_p99_interactive,bootstrap_request_metrics
from .figures import draw_all

PROJECT=Path(__file__).resolve().parents[1]


def to_jsonable(x):
    if isinstance(x,(np.integer,np.floating)):return x.item()
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,Path):return str(x)
    raise TypeError(f'Cannot JSON serialize {type(x)}')


def clean_nonfinite_json(data):
    """JSON-compliant conversion: absent measures become null, not NaN/Infinity."""
    if isinstance(data,dict):return {str(k):clean_nonfinite_json(v) for k,v in data.items()}
    if isinstance(data,(tuple,list)):return [clean_nonfinite_json(v) for v in data]
    if isinstance(data,(np.bool_,)):return bool(data)
    if isinstance(data,(np.integer,np.floating)):data=data.item()
    if isinstance(data,float) and not np.isfinite(data):return None
    if isinstance(data,Path):return str(data)
    return data


def write_html(out:Path,table:pd.DataFrame,figures:list[str],audit:dict,cal:dict,ci:dict):
    table=table.copy()
    table['p99_interactive_ci95_ms']=table.apply(
        lambda r:f"[{r.p99_interactive_ci95_low_ms:.0f}, {r.p99_interactive_ci95_high_ms:.0f}]" if pd.notna(r.p99_interactive_ci95_low_ms) else "NA",axis=1)
    table['slo_failure_ci95_pct']=table.apply(
        lambda r:f"[{r.slo_failure_ci95_low_pct:.2f}, {r.slo_failure_ci95_high_pct:.2f}]" if pd.notna(r.slo_failure_ci95_low_pct) else "NA",axis=1)
    table['availability_ci95_pct']=table.apply(
        lambda r:f"[{r.availability_ci95_low_pct:.2f}, {r.availability_ci95_high_pct:.2f}]" if pd.notna(r.availability_ci95_low_pct) else "NA",axis=1)
    columns=['policy','carbon_gco2e_per_1k_req','carbon_saving_vs_static_pct','energy_kwh_per_1k_req','p99_interactive_ms','p99_interactive_ci95_ms','p99_flexible_ms','slo_violation_pct','slo_failure_ci95_pct','availability_pct','availability_ci95_pct','throughput_req_s','throughput_tokens_s','mean_gpu_utilization_pct']
    head={'policy':'Policy','carbon_gco2e_per_1k_req':'CO₂e / 1k req (g)',
          'carbon_saving_vs_static_pct':'Saving (%)','energy_kwh_per_1k_req':'Energy / 1k req (kWh)',
          'p99_interactive_ms':'p99 interactive (ms)','p99_interactive_ci95_ms':'p99 batch-cluster bootstrap 95% CI (ms)','p99_flexible_ms':'p99 flexible (ms)',
          'slo_violation_pct':'Request SLO failure (%)','slo_failure_ci95_pct':'SLO failure batch-cluster 95% CI (%)',
          'availability_pct':'Successful completion (%)','availability_ci95_pct':'Availability batch-cluster 95% CI (%)',
          'throughput_req_s':'Successful requests/s','throughput_tokens_s':'Successful output tokens / completion window (tokens/s)','mean_gpu_utilization_pct':'GPU busy-time utilization (%)'}
    trs=[]
    for r in table[columns].to_dict('records'):
        tds=[]
        for k in columns:
            v=r[k]
            s=html.escape(str(v)) if isinstance(v,str) else f'{v:.3f}'
            tds.append('<td>'+s+'</td>')
        trs.append('<tr>'+''.join(tds)+'</tr>')
    cards=[]
    for i,f in enumerate(figures,1):
        cards.append(f'<article class="graph" data-fig="{i}"><a href="figures/{f}.png" target="_blank"><img loading="lazy" src="figures/{f}.png" alt="{html.escape(f)}"></a><p>{html.escape(f.replace("_"," "))}</p><a class="file" href="figures/{f}.svg">SVG</a></article>')
    stat=table.set_index('policy').loc['pace_adaptive']
    html_file=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PACE-GPU | Research Evidence Dashboard</title>
<style>
:root{{--ink:#10243c;--accent:#146c86;--muted:#60748a;--pale:#eef5f7;--stroke:#dce4ea}}
*{{box-sizing:border-box}}body{{margin:0;background:#f7f9fb;color:var(--ink);font:15px/1.52 Inter,Arial,sans-serif}}
header{{padding:42px max(22px,calc((100vw - 1320px)/2));background:#102c3f;color:white}}header h1{{font-size:clamp(26px,3.5vw,40px);margin:4px 0}}header p{{max-width:950px;color:#d0e3ea}}
main{{max-width:1320px;margin:auto;padding:26px 20px 60px}}
.notice{{background:#fff0e4;border-left:5px solid #bb6428;padding:16px;margin-bottom:24px}}
.badge{{display:inline-block;border:1px solid #7fbfc4;color:#c8eced;border-radius:40px;padding:4px 12px;letter-spacing:.08em;font-size:11px;text-transform:uppercase}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:14px;margin:18px 0 26px}}
.metric{{background:white;padding:20px;border:1px solid var(--stroke);border-radius:12px}}.metric strong{{font-size:30px;display:block;color:#13687b}}.metric span{{color:var(--muted);font-size:12px}}
section{{margin-top:27px}}h2{{font-size:22px;letter-spacing:-.03em}}
.tablewrap{{overflow-x:auto;border:1px solid var(--stroke);border-radius:11px;background:white}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:12px}}th{{background:#eaf2f5;position:sticky;top:0}}td,th{{padding:11px 13px;border-bottom:1px solid #e5eaf0;text-align:right}}td:first-child,th:first-child{{text-align:left;position:sticky;left:0;background:#fff}}th:first-child{{background:#eaf2f5}}tr:hover td{{background:#f4fafa}}
.controls{{display:flex;gap:10px;align-items:center;flex-wrap:wrap}}button{{border:1px solid #b7c9d0;border-radius:6px;background:white;padding:7px 12px;cursor:pointer}}button.active{{background:var(--accent);color:white}}
.figures{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(460px,100%),1fr));gap:18px;margin-top:18px}}
.graph{{background:white;border:1px solid var(--stroke);border-radius:12px;overflow:hidden;padding:10px}}
.graph img{{width:100%;height:auto;display:block}}.graph p{{padding:0 12px;margin:3px 0;color:#42576e}}.file{{display:block;text-align:right;padding:3px 12px 9px;color:#146c86}}
footer{{font-size:12px;color:var(--muted);margin-top:35px}}
</style></head><body>
<header><span class="badge">RESEARCH PROTOTYPE v0.5.0</span><h1>PACE-GPU Research Evidence Dashboard</h1>
<p>Latency-Constrained, Carbon-Aware GPU Inference Scheduling — 5 primary configurations, 6 additional policies, request-level queue + prefill/decode + batching + KV proxy, sensitivity and offline relaxed MILP.</p></header>
<main><aside class="notice"><b>Research integrity / বৈজ্ঞানিক সতর্কতা:</b> All comparative GPU profiles, regional CI, arrival scenarios and carbon savings are <b>SYNTHETIC MODEL OUTPUT</b>. They are NOT measurements on NVIDIA/AMD hardware or live data centres. An Azure 20-row excerpt is provided separately, not used as measured hardware calibration. PRISMA 46/21 claims cannot be verified without original exports/full texts. The offline MILPs are not deployable schedulers.</aside>
<div class="metrics">
<div class="metric"><strong>{float(stat.carbon_saving_vs_static_pct):+.2f}%</strong><span>PACE saving vs modelled static comparator (can be negative)</span></div>
<div class="metric"><strong>{float(stat.p99_interactive_ms):.0f} ms</strong><span>PACE successful interactive request p99 E2E (modelled; n={int(stat.p99_interactive_sample_n)}; 95% batch-cluster CI [{float(stat.p99_interactive_ci95_low_ms):.0f}, {float(stat.p99_interactive_ci95_high_ms):.0f}] ms)</span>{'<span style="color:#a34a18;font-weight:700">TAIL-SAMPLE WARNING: fewer than 50 expected upper-1% observations; increase request count.</span>' if bool(stat.tail_quantile_warning) else ''}</div>
<div class="metric"><strong>{float(stat.slo_violation_pct):.2f}%</strong><span>PACE request SLO failures (latency miss or simulated failure); 95% batch-cluster CI [{float(stat.slo_failure_ci95_low_pct):.2f}, {float(stat.slo_failure_ci95_high_pct):.2f}]%</span></div>
<div class="metric"><strong>{len(figures)}</strong><span>Downloadable PNG + SVG research figures</span></div>
</div>
<section><h2>Policy comparison — same workload & modelled hardware</h2><div class="tablewrap"><table><thead><tr>{''.join('<th>'+html.escape(head[k])+'</th>' for k in columns)}</tr></thead><tbody>{''.join(trs)}</tbody></table></div><p>Energy boundary: provisioned idle power from t=0 to the actual observation end plus incremental busy power above idle, with modelled PUE. Throughput uses the actual workload completion window. p99 is calculated over successfully served interactive requests; batch-cluster bootstrap intervals and SLO/availability intervals are within-trace diagnostics, not field-measurement confidence intervals. The upper-1% tail warning is raised when fewer than 50 tail observations are expected. These carbon numbers depend on assumed synthetic profile parameters.</p></section>
<section><h2>18 figures — carbon / latency / robustness / routing</h2>
<div class="controls"><button class="active" onclick="filterFig('all',this)">All graphs</button><button onclick="filterFig('core',this)">Core 1–10</button><button onclick="filterFig('robust',this)">Robustness 11–16</button><button onclick="filterFig('other',this)">GPU & workload 17–18</button></div>
<div class="figures">{''.join(cards)}</div></section>
<section><h2>Reproducibility and release gates</h2><p><b>PRISMA release:</b> BLOCKED ({audit['verified_full_text_inclusions']} full-text inclusions verified). <b>Matched six-GPU calibration:</b> BLOCKED. <b>Paired-seed illustrative bootstrap:</b> {ci['mean_savings_pct']:.2f}% [{ci['ci_95_low_pct']:.2f}, {ci['ci_95_high_pct']:.2f}] (modelled seed variability only).</p>
<p>Audit: <a href="../../literature/audit/PRISMA_AUDIT_GATE.json">PRISMA_AUDIT_GATE.json</a> · <a href="run_manifest.json">Run manifest</a> · <a href="policy_comparison.csv">Policy CSV</a> · <a href="robustness_repeated_runs.csv">Robustness CSV</a> · <a href="../..//docs/RESEARCH_METHODS.md">Research methods</a></p></section>
<footer>PACE-GPU v0.5.0 · Offline HTML works in browser with no network · Modelled figures are not real GPU measurements.</footer>
</main><script>function filterFig(mode,button){{document.querySelectorAll('.controls button').forEach(b=>b.classList.remove('active'));button.classList.add('active');document.querySelectorAll('.graph').forEach(g=>{{let i=parseInt(g.dataset.fig);g.style.display=(mode==='all'||mode==='core'&&i<=10||mode==='robust'&&i>=11&&i<=16||mode==='other'&&i>=17)?'':'none';}});}}</script></body></html>'''
    (out/'research_dashboard.html').write_text(html_file,encoding='utf-8')


def _gpu_resource_rows(results:dict) -> pd.DataFrame:
    """Per-policy/per-device busy-time and energy boundary audit."""
    rows=[]
    for policy,item in results.items():
        batches=item["batches"]
        observation_end=float(item["summary"]["observation_end_s"])
        for d in DEVICES:
            part=batches.loc[batches.gpu==d.name] if len(batches) else batches
            busy=float(part.duration_s.sum()) if len(part) else 0.0
            active_j=float((part.power_w*part.duration_s).sum()) if len(part) else 0.0
            incremental_j=float(((part.power_w-d.idle_w).clip(lower=0)*part.duration_s).sum()) if len(part) else 0.0
            idle_j=float(d.idle_w*observation_end)
            weighted_power=active_j/busy if busy>0 else 0.0
            rows.append({
                "policy":policy,"gpu":d.name,"region":d.region,
                "gpu_busy_seconds":busy,"observation_end_seconds":observation_end,
                "gpu_utilization_pct":100.0*busy/observation_end if observation_end>0 else 0.0,
                "batch_count":int(len(part)),
                "mean_batch_size":float(part.batch_size.mean()) if len(part) else 0.0,
                "peak_kv_gb":float(part.kv_gb.max()) if len(part) else 0.0,
                "time_weighted_active_power_w":weighted_power,
                "active_energy_kwh":active_j/3_600_000,
                "incremental_energy_above_idle_kwh":incremental_j/3_600_000,
                "provisioned_idle_energy_kwh":idle_j/3_600_000,
                "total_energy_boundary_kwh":(idle_j+incremental_j)/3_600_000,
                "profile_classification":"SYNTHETIC_OR_USER_SUPPLIED_NOT_INDEPENDENTLY_VERIFIED",
            })
    return pd.DataFrame(rows)


def _source_hashes(root:Path) -> dict:
    return {p.relative_to(root).as_posix():sha256_file(p)
            for p in sorted((root/"pacegpu").glob("*.py")) if p.is_file()}


def run_complete(root=PROJECT, cfg=Settings(), calibration_meta=None, external_inputs=None, deep_analysis=False):
    root=Path(root)
    out=root/'results'/'pilot'
    out.mkdir(parents=True,exist_ok=True)
    gate=create_review_register(root/'literature'/'audit')
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+f"_seed{cfg.seed}"
    external_inputs=external_inputs or {}
    reqs_override=external_inputs.get("requests")
    reqs,res,table=experiment(cfg,reqs_override=reqs_override)
    latency_ci=bootstrap_p99_interactive(res,n_samples=1000,seed=cfg.seed+88001)
    request_ci=bootstrap_request_metrics(res,n_samples=1000,seed=cfg.seed+99001)
    table=table.merge(latency_ci,on=['policy','p99_interactive_sample_n'],how='left',suffixes=('','_bootstrap'))
    table=table.merge(request_ci,on='policy',how='left')
    table.insert(0,"run_id",run_id)
    latency_ci.insert(0,"run_id",run_id)
    request_ci.insert(0,"run_id",run_id)
    latency_ci.to_csv(out/'latency_quantile_bootstrap.csv',index=False,float_format='%.8f')
    request_ci.to_csv(out/'request_metric_bootstrap.csv',index=False,float_format='%.8f')
    table.to_csv(out/'policy_comparison.csv',index=False,float_format='%.8f')

    request_type='SYNTHETIC_GENERATED' if reqs_override is None else 'OBSERVED_TRACE_RELATIVE_ARRIVAL_PATTERN_RESCALED'
    request_frame=pd.DataFrame([r.__dict__ for r in reqs])
    request_frame.insert(0,"run_id",run_id)
    request_frame.insert(1,"request_trace_classification",request_type)
    request_frame.to_csv(out/'request_workload.csv',index=False)
    # Remove the old misleading name if this output folder is reused.
    stale_synthetic=out/'synthetic_requests.csv'
    if stale_synthetic.exists():
        stale_synthetic.unlink()
    for name,item in res.items():
        fname=name.replace('/','_')
        for key,suffix in (("events","request_metrics"),("batches","gpu_batches"),("decisions","routing_decisions")):
            frame=item[key].copy()
            frame.insert(0,"run_id",run_id)
            frame.to_csv(out/f'{fname}_{suffix}.csv',index=False,float_format='%.7f')

    resource_summary=_gpu_resource_rows(res)
    resource_summary.insert(0,"run_id",run_id)
    resource_summary.to_csv(out/'gpu_resource_summary.csv',index=False,float_format='%.8f')

    device_rows=[]
    pace_summary=res['pace_adaptive']['summary']
    pace_events=res['pace_adaptive']['events']
    for d in DEVICES:
        r=pace_events[pace_events.gpu==d.name]
        utilization=resource_summary.loc[
            (resource_summary.policy=='pace_adaptive')&(resource_summary.gpu==d.name),
            'gpu_utilization_pct'].iloc[0]
        device_rows.append({
            'run_id':run_id,'gpu':d.name,'region':d.region,
            'power_assumed_w':d.active_w,'prefill_assumed_tok_s':d.prefill_tok_s,
            'decode_assumed_tok_s':d.decode_tok_s,
            'total_gpu_execution_s_modelled':float(r.gpu_execution_time_s.sum()),
            'energy_kwh_modelled':float(r.energy_kwh.sum()),
            'mean_carbon_intensity_modelled':float(r.carbon_intensity_gco2e_kwh.mean()) if len(r) else float('nan'),
            'mean_latency_ms_modelled':float(r.e2e_ms.mean()) if len(r) else float('nan'),
            'successful_output_tokens_per_actual_completion_window':float(r.loc[r.status=='served','output_tokens'].sum())/pace_summary['completion_window_s'] if len(r) else 0.0,
            'gpu_utilization_pct':float(utilization),
            'power_source_type':'SYNTHETIC_NOT_REAL_SPEC'})
    pd.DataFrame(device_rows).to_csv(out/'six_gpu_metric_matrix_SYNTHETIC.csv',index=False)

    studies=study_sensitivity(cfg,deep=deep_analysis)
    study_names={'robustness':'robustness_repeated_runs','forecast':'forecast_error_study',
                 'burst':'burstiness_study','ablation':'component_ablation',
                 'carbon_signal':'carbon_signal_comparison'}
    for name,frame in studies.items():
        frame.insert(0,"run_id",run_id)
        frame.to_csv(out/(study_names[name]+'.csv'),index=False)
    ci=paired_bootstrap(studies['robustness'])
    ci['run_id']=run_id
    (out/'paired_seed_bootstrap.json').write_text(json.dumps(ci,indent=2),encoding='utf-8')

    # Always overwrite provenance, including an explicit no-external-data record.
    # This prevents metadata from a previous run surviving a later synthetic run.
    grid_type='SYNTHETIC_COUNTERFACTUAL' if not external_inputs.get('uk_ci_loaded') else 'OBSERVED_UK_NATIONAL_AVERAGE_TIME_RESCALED_NOT_GEO_REFERENCED'
    provenance={
        "run_id":run_id,
        "request_trace_classification":request_type,
        "grid_signal_classification":grid_type,
        "gpu_profile_classification":MODEL_PROFILE if calibration_meta is None else calibration_meta.get('status','USER_SUPPLIED_PROFILE_NOT_INDEPENDENTLY_VERIFIED'),
        "external_inputs":external_inputs.get("metadata",{}),
        "synthetic_components":["GPU performance profiles unless a user calibration CSV is supplied",
                                "regional carbon intensity unless UK national CI JSON is supplied",
                                "forecast noise and request failures"],
        "stale_metadata_policy":"This file is overwritten on every run; an empty external_inputs object means no external source was used.",
        "scientific_boundary":"Observed Azure trace and UK national CI, when supplied, are rescaled counterfactual inputs and are not synchronized site-level datacenter measurements."
    }
    (out/'external_input_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')

    figures=draw_all(out/'figures',cfg,reqs,res,table.drop(columns=['run_id']),studies)
    cal=calibration_coverage(root)
    if calibration_meta is not None:
        cal['user_supplied_six_gpu_profile_matched']=True
        cal['independently_verified']=False

    summary={
        'status':'MODELLED_SYNTHETIC_RESEARCH_PILOT_NOT_HARDWARE_CALIBRATED' if calibration_meta is None else 'USER_SUPPLIED_PROFILE_CALIBRATED_MODELLED_COUNTERFACTUAL',
        'project':'PACE-GPU Research Laboratory','version':'0.5.0','run_id':run_id,
        'generated_at_utc':datetime.now(timezone.utc).isoformat(),
        'python_runtime_version':platform.python_version(),
        'python_implementation':platform.python_implementation(),
        'python_requirement':'Requires Python 3.11+; user target Python 3.15.2 must be verified on the user machine/CI.',
        'gpu_profiles_type':MODEL_PROFILE if calibration_meta is None else calibration_meta['status'],
        'provided_calibration_metadata':calibration_meta,
        'external_input_provenance':provenance,
        'request_trace_type':request_type,'regional_grid_signal_type':grid_type,
        'carbon_accounting':'Provisioned idle energy from t=0 to actual observation end plus incremental busy power above idle; operational electricity only; modelled PUE.',
        'metric_definitions':{
            'throughput_req_s':'Successfully served requests divided by actual workload completion window (last completion minus first arrival).',
            'throughput_tokens_s':'Output tokens from successfully served requests divided by actual workload completion window.',
            'gpu_utilization_pct':'Sum of per-GPU busy seconds divided by (number of provisioned GPUs times observation end from t=0).',
            'p99_interactive_ms':'99th percentile E2E latency among successfully served interactive requests; sample count, tail-observation count and within-trace batch-cluster bootstrap CI are reported.',
            'p99_tail_warning':'Raised when fewer than 50 observations are expected in the upper 1% tail.',
            'slo_violation_pct':'Requests with latency deadline miss OR simulated service failure, divided by all offered requests; batch-cluster bootstrap CI is descriptive within-trace uncertainty.',
            'availability_pct':'Successfully served requests divided by all offered requests; batch-cluster bootstrap CI is descriptive within-trace uncertainty.',
            'latency_slo_violation_pct':'Requests whose modelled E2E latency exceeds their deadline, independent of simulated service failure.'},
        'claims':{
            'PRISMA_46_21':'NOT_VERIFIED','GPU_six_device_real_power_latency':'NOT_MEASURED',
            'real_gpu_hardware_experiment':'NOT_EXECUTED','p99_guarantee':'NOT_CLAIMED',
            'milp':'OFFLINE_RELAXED_ASSIGNMENT_WITH_AGGREGATE_DEVICE_TIME_BUDGET; NO_QUEUE_SEQUENCE_OR_HARD_P99_CONSTRAINT'},
        'scenario_settings':asdict(cfg),'policy_count':len(table),'figure_count':len(figures),
        'figures':figures,'prisma_gate':gate,'calibration_gate':cal,
        'modelled_pace_policy':table.loc[table.policy=='pace_adaptive'].iloc[0].to_dict(),
        'illustrative_paired_bootstrap':ci,
        'p99_batch_cluster_bootstrap':{'replicates':1000,'scope':'WITHIN_TRACE_BATCH_CLUSTER_BOOTSTRAP_NOT_FIELD_EVIDENCE','artifact':'latency_quantile_bootstrap.csv'},
        'request_rate_bootstrap':{'replicates':1000,'metrics':['combined_slo_failure','latency_deadline_miss','availability'],'scope':'WITHIN_TRACE_BATCH_CLUSTER_BOOTSTRAP_NOT_FIELD_EVIDENCE','artifact':'request_metric_bootstrap.csv'},
        'tail_latency_warning':'p99 is flagged when fewer than 50 observations are expected in the upper 1% tail (approximately fewer than 5,000 successful interactive requests); practical reporting threshold, not a universal guarantee.',
        'sensitivity_design':{'mode':'DEEP' if deep_analysis else 'BOUNDED_PILOT',
                              'nominal_load_paired_seeds':20 if deep_analysis else 10,
                              'other_load_seeds':5 if deep_analysis else 3,
                              'forecast_burst_ablation_seeds':5 if deep_analysis else 3,
                              'sensitivity_request_cap':300 if deep_analysis else 150},
        'source_code_sha256':_source_hashes(root),
        'downstream_measurement_recommendation':'Run a real GPU inference driver with per-request telemetry, then match model/precision/batch and power samples before calibration.'}
    (out/'run_manifest.json').write_text(json.dumps(clean_nonfinite_json(summary),indent=2,allow_nan=False),encoding='utf-8')
    write_html(out,table.drop(columns=['run_id']),figures,gate,cal,ci)

    cols=['policy','carbon_gco2e_per_1k_req','carbon_saving_vs_static_pct',
          'energy_kwh_per_1k_req','p99_interactive_ms','p99_interactive_ci95_low_ms','p99_interactive_ci95_high_ms','p99_flexible_ms',
          'slo_violation_pct','slo_failure_ci95_low_pct','slo_failure_ci95_high_pct',
          'availability_pct','availability_ci95_low_pct','availability_ci95_high_pct','throughput_req_s',
          'throughput_tokens_s','mean_gpu_utilization_pct']
    overview=(
        '# PACE-GPU v0.5.0 — preliminary modelled results (NOT real GPU measurements)\n\n'
        '**Do not cite as actual datacenter savings; PRISMA screening and physical GPU calibration remain blocked.**\n\n'
        +table[cols].round(3).to_markdown(index=False)
        +f"\n\n## Metric definitions and cautions\n"
        +"- Throughput is successful completed requests/tokens divided by the actual workload completion window, not the nominal arrival horizon.\n"
        +"- GPU utilization is device-time busy fraction across all provisioned devices from t=0 through the observation end; it is not NVML telemetry.\n"
        +"- p99 interactive latency is computed over successfully served interactive requests. Sample counts, approximate upper-1% observation counts and 95% within-trace batch-cluster bootstrap intervals are in `policy_comparison.csv` and `latency_quantile_bootstrap.csv`; these are not field-measurement intervals. A warning is raised when fewer than 50 observations are expected in the upper 1% tail.\n"
        +"- Combined SLO-failure, latency-miss and availability proportions include batch-cluster bootstrap intervals in `policy_comparison.csv` and `request_metric_bootstrap.csv`; these quantify within-trace variability, not field-level reliability.\n"
        +"- `slo_violation_pct` counts either a latency deadline miss or a simulated request failure. `latency_slo_violation_pct` isolates latency misses.\n"
        +"- The same deterministic per-request failure outcome is paired across policies to avoid changing failure assignments when queue order changes.\n"
        +"- Temporal deferral compares the current forecast with the next forecast slot; no actual CI is substituted for missing forecasts.\n"
        +f"\n## Statistical variability\nPaired bootstrap across {ci['n_seeds']} synthetic seeds: mean PACE savings {ci['mean_savings_pct']:.3f}% with 95% resampled interval [{ci['ci_95_low_pct']:.3f}%, {ci['ci_95_high_pct']:.3f}%]. Sensitivity mode: {'DEEP' if deep_analysis else 'BOUNDED_PILOT'}; cap {300 if deep_analysis else 150} requests per seed. This is not field-measured uncertainty.\n"
        +"\n## Mechanistic limitations\n"
        +"- GPU power and tokens/s are hypothetical profiles, not NVIDIA/AMD specifications or matched benchmarks.\n"
        +"- Batch prefill, decode and KV are approximate queue models, not a live vLLM/Triton serving stack.\n"
        +"- Oracle/predictive MILP are offline assignments with future request knowledge and aggregate device-time constraints; they do not model request sequence, queue feasibility or a hard p99 constraint.\n"
        +"- Simulated failures are paired independent request-level drops, not measured infrastructure availability.\n"
        +"- Synthetic average/marginal signals are constructed and cannot substitute real electricity dispatch signals.\n"
        +"- Azure request patterns and UK national CI, if supplied, are rescaled counterfactual inputs and are not synchronized site-level observations.\n"
        +"\n## Publication release gates\nPRISMA: BLOCKED; matched hardware calibration: BLOCKED; real request-level p99 GPU experiment: BLOCKED.\n"
        +"\n## Artifacts\nDashboard: `research_dashboard.html`; plots `figures/*.png` and `*.svg`; raw experiment rows `*_request_metrics.csv`, `*_gpu_batches.csv`, `*_routing_decisions.csv`; device telemetry summary `gpu_resource_summary.csv`; within-trace batch-cluster p99 bootstrap `latency_quantile_bootstrap.csv`; request-rate bootstrap `request_metric_bootstrap.csv`.\n"
    )
    (out/'RESEARCH_RESULTS_PRELIMINARY.md').write_text(overview,encoding='utf-8')
    write_sha256_manifest(root)
    return summary,table
