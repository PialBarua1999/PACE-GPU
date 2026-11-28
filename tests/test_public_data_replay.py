import json
from dataclasses import replace
from pathlib import Path
import pytest
from pacegpu.config import Settings,carbon_at,clear_observed_uk_profile,set_observed_uk_profile
from pacegpu.real_inputs import azure_requests_replay,parse_uk_carbon
from pacegpu.simulator import experiment


def test_azure_excerpt_replay_is_rescaled_and_honest():
    p=Path(__file__).resolve().parents[1]/'data/observed_excerpts/azure_2023_first20.csv'
    req,meta=azure_requests_replay(p,Settings(requests=20))
    assert len(req)==20
    assert 'RESCALED' in meta['classification']
    assert all(not x.flexible for x in req)
    assert max(x.arrival_s for x in req)<=Settings().horizon_s*.72+1e-8
    assert max(x.input_tokens for x in req)>0


def test_uk_actual_forecast_parser_and_no_marginal_claim(tmp_path):
    p=tmp_path/'uk.json'
    p.write_text(json.dumps({'data':[{'from':'2026-06-01T00:00Z','intensity':{'actual':130,'forecast':148}},
                                    {'from':'2026-06-01T00:30Z','intensity':{'actual':200,'forecast':210}}]}))
    a,f,meta=parse_uk_carbon(p)
    assert list(a)==[130.,200.]
    assert list(f)==[148.,210.]
    try:
        set_observed_uk_profile(a,f,420)
        assert carbon_at(0,'Region_A')==130
        assert carbon_at(0,'Region_B')==130
        with pytest.raises(ValueError):carbon_at(0,'Region_A','marginal')
    finally:
        clear_observed_uk_profile()


def test_azure_20_row_replay_can_run():
    p=Path(__file__).resolve().parents[1]/'data/observed_excerpts/azure_2023_first20.csv'
    cfg=Settings(requests=20)
    r,_=azure_requests_replay(p,cfg)
    reqs,res,tab=experiment(cfg,policies=('static','pace_adaptive'),reqs_override=r)
    assert len(reqs)==20 and len(res['pace_adaptive']['events'])==20


def test_missing_metric_serialization_is_strict_null():
    from pacegpu.reporting import clean_nonfinite_json
    result=clean_nonfinite_json({'missing':float('nan'),'infinite':float('inf'),'valid':2.0})
    assert result=={'missing':None,'infinite':None,'valid':2.0}
    assert json.dumps(result,allow_nan=False)


def test_uk_carbon_missing_forecast_is_rejected(tmp_path):
    p=tmp_path/'uk_missing_forecast.json'
    p.write_text(json.dumps({'data':[{'from':'2026-06-01T00:00Z','intensity':{'actual':130,'forecast':None}},
                                    {'from':'2026-06-01T00:30Z','intensity':{'actual':200,'forecast':210}}]}))
    with pytest.raises(ValueError,match='missing forecast'):
        parse_uk_carbon(p)


def test_p99_bootstrap_resamples_batch_clusters():
    import pandas as pd
    from pacegpu.analysis import bootstrap_p99_interactive
    events=pd.DataFrame({
        'flexible':[False,False,False,False,False],
        'status':['served']*5,
        'e2e_ms':[100.,110.,120.,130.,140.],
        'batch_id':[1,1,2,3,3],
    })
    out=bootstrap_p99_interactive({'demo':{'events':events}},n_samples=50,seed=1)
    row=out.iloc[0]
    assert row.bootstrap_clusters==3
    assert row.p99_interactive_sample_n==5
    assert row.p99_interactive_ci95_low_ms<=row.p99_interactive_ci95_high_ms
    assert 'BATCH_CLUSTER' in row.uncertainty_type
