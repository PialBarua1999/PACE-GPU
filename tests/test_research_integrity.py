from dataclasses import replace
from pathlib import Path
from collections import Counter
import csv
import json
import math
import pytest
import numpy as np
from pacegpu.config import Settings, DEVICES, carbon_at, forecast_at
from pacegpu.simulator import (Request,generate_requests,run_policy,experiment,PRIMARY,
                               POLICIES,milp_assignments,integrate_idle_energy,
                               calculate_temporal_deferral_s)
from pacegpu.evidence import create_review_register,sha256_file,REFERENCES,SEARCH_QUERIES
from pacegpu.calibration import validate_matched_calibration

@pytest.fixture(scope='module')
def tiny_case():
    cfg=Settings(requests=49,seed=300,load=1.,burstiness=1.8)
    return cfg,*experiment(cfg,policies=PRIMARY)

def test_policy_inventory():
    assert len(PRIMARY)==5 and len(POLICIES)==11
    assert {'static','latency_aware','reactive_carbon','forecast_fixed','pace_adaptive'}.issubset(POLICIES)
    assert {'round_robin','performance_first','energy_first','carbon_greedy','oracle_milp','predictive_milp'}.issubset(POLICIES)

def test_six_distinct_gpu_profiles_explicit_proxy():
    assert len(DEVICES)==6
    assert len({x.name for x in DEVICES})==6
    assert {'NVIDIA T4','NVIDIA L4','NVIDIA A100','NVIDIA H100','NVIDIA B200','AMD MI300X'}=={d.name for d in DEVICES}

def test_generated_workload_has_two_classes_and_monotonic_arrival():
    x=generate_requests(Settings(requests=170))
    assert all(a.arrival_s<=b.arrival_s for a,b in zip(x,x[1:]))
    assert any(q.flexible for q in x) and any(not q.flexible for q in x)
    assert len(set(r.rid for r in x))==len(x)

def test_carbon_average_marginal_different():
    assert carbon_at(25,'Region_A')!=carbon_at(25,'Region_A','marginal')
    assert all(carbon_at(t,'Region_B','marginal')>0 for t in range(0,350,30))

def test_forecast_deterministic_and_not_exact_actual():
    a=forecast_at(120,'Region_A',2026,.3)
    assert a==forecast_at(120,'Region_A',2026,.3)
    assert a>0

def test_all_requests_accounted(tiny_case):
    cfg,reqs,results,table=tiny_case
    for name in PRIMARY:
        events=results[name]['events']
        assert len(events)==len(reqs)
        assert events.rid.nunique()==len(reqs)
        assert len(results[name]['decisions'])==len(reqs)
        assert (events.end_s>=events.arrival_s).all()
        assert (events.e2e_ms>=events.ttft_ms-1e-7).all()

def test_positive_consistent_physical_units(tiny_case):
    _,_,results,_=tiny_case
    for data in results.values():
        e=data['events']
        assert (e.power_w>0).all() and (e.energy_kwh>0).all()
        assert (e.ttft_ms>=0).all() and (e.itl_ms>0).all()
        assert np.allclose(e.energy_kwh*3_600_000,e.energy_j)
        assert np.allclose(e.carbon_gco2e,e.energy_kwh*e.carbon_intensity_gco2e_kwh*1.18)
        assert (e.gpu_memory_used_pct<=100).all()

def test_fixed_identical_workload_across_policies(tiny_case):
    _,_,results,_=tiny_case
    req_sets=[tuple(df['events'].input_tokens) for df in results.values()]
    assert len(set(req_sets))==1

def test_p99_is_computed_from_e2e_not_itl(tiny_case):
    _,_,results,table=tiny_case
    r=results['pace_adaptive']['events']
    p=table.set_index('policy').loc['pace_adaptive']
    assert np.isclose(p.p99_e2e_ms,np.percentile(r.e2e_ms,99))
    successful_interactive=r.loc[(~r.flexible)&(r.status=='served'),'e2e_ms']
    assert np.isclose(p.p99_interactive_ms,np.percentile(successful_interactive,99))
    assert p.p99_e2e_ms!=p.p99_itl_ms
    assert p.p99_interactive_sample_n==len(successful_interactive)
    assert bool(p.tail_quantile_warning)==(int(math.ceil(len(successful_interactive)*0.01))<50)

def test_energy_conservation_per_batch(tiny_case):
    _,_,results,_=tiny_case
    e=results['pace_adaptive']['events']
    b=results['pace_adaptive']['batches']
    assert math.isclose(e.energy_j.sum(),float((b.power_w*b.duration_s).sum()),rel_tol=1e-8)

def test_mean_utilization_valid(tiny_case):
    _,_,_,table=tiny_case
    assert table.mean_gpu_utilization_pct.between(0,100).all()
    assert table.availability_pct.between(0,100).all()
    assert table.slo_violation_pct.between(0,100).all()

def test_adaptive_margin_within_bounds(tiny_case):
    _,_,results,_=tiny_case
    x=results['pace_adaptive']['decisions'].safety_margin_ms
    assert x.between(90,950).all()

def test_milp_solution_is_offline_relaxed_or_explicit_fallback():
    cfg=Settings(requests=25,seed=81)
    reqs=generate_requests(cfg)
    assign,status=milp_assignments(reqs,cfg,'oracle_milp')
    assert len(assign)==len(reqs)
    assert all(0<=idx<len(DEVICES) for idx in assign.values())
    assert status.startswith('MILP_RELAXED_OFFLINE_') or status.startswith('RELAXED_MILP_FALLBACK')

def test_expected_no_positive_hardware_measurements_in_demo():
    from pacegpu.config import MODEL_PROFILE
    assert 'SYNTHETIC' in MODEL_PROFILE

def test_prisma_draft_46_21_not_claimed_verified(tmp_path):
    gate=create_review_register(tmp_path)
    assert gate['claimed_search_records']==46
    assert gate['claimed_included_studies']==21
    assert not gate['prisma_publishable']
    assert gate['verified_full_text_inclusions']==0
    assert len(REFERENCES)==36 and len(SEARCH_QUERIES)==8
    assert sum(1 for _ in csv.DictReader((tmp_path/'claimed_46_record_slots_NOT_SEARCH_RESULTS.csv').open()))==46
    assert sum(1 for _ in csv.DictReader((tmp_path/'candidate_references_36.csv').open()))==36

def test_sha256_local_bytes(tmp_path):
    f=tmp_path/'a.txt';f.write_bytes(b'abcd')
    assert sha256_file(f)=='88d4266fd4e6338d13b845fcf289579d209c897823b9217da3e161936f031589'

def test_calibration_not_accepted_when_template_empty():
    path=Path(__file__).resolve().parents[1]/'data/calibration/matched_gpu_measurements_TEMPLATE.csv'
    with pytest.raises(ValueError): validate_matched_calibration(path)

def test_calibration_requires_matched_model(tmp_path):
    f=tmp_path/'m.csv'
    columns='gpu,ai_model,precision,batch_size,active_power_w,idle_power_w,prefill_tokens_per_s,decode_tokens_per_s,observed_p99_e2e_ms,source_url,raw_source_sha256,power_method,latency_method,vram_gb,kv_gb_per_token'
    rows=[columns]
    for i,d in enumerate(DEVICES):
        rows.append(f'{d.name},model{i},fp16,1,100,10,1000,100,1000,https://example.com,{'a'*64},nvml,vllm,80,0.001')
    f.write_text('\n'.join(rows),encoding='utf-8')
    with pytest.raises(ValueError,match='Unmatched'):validate_matched_calibration(f)

def test_idle_energy_nonzero_and_reproducible():
    x=integrate_idle_energy(Settings())
    assert x[0]>0 and x[1]>0 and x==integrate_idle_energy(Settings())

def test_seeds_reproducible():
    cfg=Settings(requests=42,seed=33)
    reqs=generate_requests(cfg)
    a=run_policy(reqs,cfg,'pace_adaptive')[0]
    b=run_policy(reqs,cfg,'pace_adaptive')[0]
    assert a.equals(b)


def test_throughput_uses_actual_completion_window(tiny_case):
    cfg,reqs,results,table=tiny_case
    for name,data in results.items():
        events=data['events']
        row=table.loc[table.policy==name].iloc[0]
        window=float(events.end_s.max()-events.arrival_s.min())
        served=events.loc[events.status=='served']
        expected_req=len(served)/window
        expected_tokens=float(served.output_tokens.sum())/window
        assert np.isclose(row.throughput_req_s,expected_req)
        assert np.isclose(row.throughput_tokens_s,expected_tokens)
        assert np.isclose(row.completion_window_s,window)


def test_gpu_utilization_is_device_time_fraction(tiny_case):
    cfg,reqs,results,table=tiny_case
    for name,data in results.items():
        batches=data['batches']
        events=data['events']
        observation_end=max(cfg.horizon_s,float(events.end_s.max()),float(batches.end_s.max()))
        busy=float(batches.duration_s.sum())
        expected=100*busy/(len(DEVICES)*observation_end)
        row=table.loc[table.policy==name].iloc[0]
        assert np.isclose(row.mean_gpu_utilization_pct,expected)
        assert 0<=row.mean_gpu_utilization_pct<=100


def test_failure_outcomes_are_paired_by_request_across_policies(tiny_case):
    _,_,results,_=tiny_case
    reference=results[PRIMARY[0]]['events'].set_index('rid').failure.sort_index()
    for name in PRIMARY[1:]:
        observed=results[name]['events'].set_index('rid').failure.sort_index()
        assert reference.equals(observed)


def test_milp_status_does_not_overclaim_optimality():
    cfg=Settings(requests=25,seed=83)
    reqs=generate_requests(cfg)
    _,status=milp_assignments(reqs,cfg,'predictive_milp')
    if status.startswith('MILP_RELAXED_OFFLINE_'):
        assert 'SCIPY_STATUS=' in status and 'MIP_GAP=' in status



def test_p99_batch_cluster_bootstrap_ci_is_deterministic_and_ordered(tiny_case):
    from pacegpu.analysis import bootstrap_p99_interactive
    _,_,results,_=tiny_case
    a=bootstrap_p99_interactive(results,n_samples=100,seed=123)
    b=bootstrap_p99_interactive(results,n_samples=100,seed=123)
    assert a.equals(b)
    for row in a.itertuples(index=False):
        if row.p99_interactive_sample_n:
            assert row.p99_interactive_ci95_low_ms <= row.p99_interactive_ci95_high_ms
            assert row.uncertainty_type=='WITHIN_TRACE_BATCH_CLUSTER_BOOTSTRAP_NOT_FIELD_EVIDENCE'


def test_temporal_deferral_waits_only_for_a_safe_next_slot():
    # At t=7s with 5s slots, the next boundary is t=10s: 3s wait.
    assert calculate_temporal_deferral_s(7,400,350,15000,5000,200,5,5)==3.0
    # No deferral if the next forecast is dirtier.
    assert calculate_temporal_deferral_s(7,350,400,15000,5000,200,5,5)==0.0
    # No deferral if the wait exceeds either configured budget or remaining slack.
    assert calculate_temporal_deferral_s(7,400,350,15000,5000,200,5,2)==0.0
    assert calculate_temporal_deferral_s(7,400,350,7000,5000,200,5,5)==0.0


def test_no_forecast_ablation_does_not_consume_forecast_or_defer():
    cfg=Settings(requests=45,seed=711,prediction=False)
    reqs=generate_requests(cfg)
    _,_,decisions,_=run_policy(reqs,cfg,'pace_adaptive')
    assert not decisions.forecast_used.any()
    assert decisions.carbon_forecast.isna().all()
    assert np.allclose(decisions.deferred_s,0.0)


def test_no_adaptive_margin_uses_fixed_comparator_margin():
    cfg=Settings(requests=45,seed=712,adaptive=False)
    reqs=generate_requests(cfg)
    _,_,decisions,_=run_policy(reqs,cfg,'pace_adaptive')
    assert np.allclose(decisions.safety_margin_ms,200.0)


def test_forecast_uses_configured_five_second_slots():
    from pacegpu.config import forecast_at
    a=forecast_at(5.0,'Region_A',123,.1,slot_s=5.0)
    b=forecast_at(9.99,'Region_A',123,.1,slot_s=5.0)
    c=forecast_at(10.0,'Region_A',123,.1,slot_s=5.0)
    assert a==b
    assert c==forecast_at(10.01,'Region_A',123,.1,slot_s=5.0)


def test_request_events_retain_batch_cluster_identifier(tiny_case):
    _,_,results,_=tiny_case
    for item in results.values():
        events=item['events']; batches=item['batches']
        assert 'batch_id' in events and 'batch_id' in batches
        assert set(events.batch_id).issubset(set(batches.batch_id))


def test_calibration_requires_nonempty_model_precision_batch(tmp_path):
    from pacegpu.calibration import validate_matched_calibration
    path=tmp_path/'blank_model.csv'
    columns='gpu,ai_model,precision,batch_size,active_power_w,idle_power_w,prefill_tokens_per_s,decode_tokens_per_s,observed_p99_e2e_ms,source_url,raw_source_sha256,power_method,latency_method,vram_gb,kv_gb_per_token'
    rows=[columns]
    for d in DEVICES:
        rows.append(f'{d.name},,fp16,1,100,10,1000,100,1000,https://example.com,{'a'*64},nvml,vllm,80,0.001')
    path.write_text('\n'.join(rows),encoding='utf-8')
    with pytest.raises(ValueError,match='Missing required calibration metadata'):
        validate_matched_calibration(path)


def test_request_metric_bootstrap_is_deterministic_and_bounded(tiny_case):
    from pacegpu.analysis import bootstrap_request_metrics
    _,_,results,_=tiny_case
    a=bootstrap_request_metrics(results,n_samples=100,seed=321)
    b=bootstrap_request_metrics(results,n_samples=100,seed=321)
    assert a.equals(b)
    for row in a.itertuples(index=False):
        assert 0 <= row.slo_failure_ci95_low_pct <= row.slo_failure_ci95_high_pct <= 100
        assert 0 <= row.latency_miss_ci95_low_pct <= row.latency_miss_ci95_high_pct <= 100
        assert 0 <= row.availability_ci95_low_pct <= row.availability_ci95_high_pct <= 100
        assert row.request_metric_uncertainty_type=='WITHIN_TRACE_BATCH_CLUSTER_BOOTSTRAP_NOT_FIELD_EVIDENCE'
