"""Request-level event simulator with synthetic, clearly labelled GPU profiles.

An analytical QUEUE / BATCH / PREFILL / DECODE / KV model: it is deliberately
NOT a vLLM emulator or a physical machine benchmark. No p99 SLO guarantee.
"""
from dataclasses import dataclass
from collections import deque
from heapq import heappush, heappop
import math
import numpy as np
import pandas as pd
from .config import DEVICES, Settings, carbon_at, forecast_at, network_ms

POLICIES = (
    "static", "latency_aware", "reactive_carbon", "forecast_fixed", "pace_adaptive",
    "round_robin", "performance_first", "energy_first", "carbon_greedy",
    "oracle_milp", "predictive_milp",
)
PRIMARY = POLICIES[:5]

@dataclass(frozen=True)
class Request:
    rid: int
    arrival_s: float
    input_tokens: int
    output_tokens: int
    flexible: bool
    deadline_ms: float


def generate_requests(cfg: Settings) -> list[Request]:
    rng = np.random.default_rng(cfg.seed)
    n = max(20, int(round(cfg.requests * cfg.load)))
    arrivals = rng.uniform(0, cfg.horizon_s * .72, n)
    if cfg.burstiness > 1:
        count = int(n * min(.47, .12 + .10 * cfg.burstiness))
        ids = rng.choice(n, count, replace=False)
        arrivals[ids] = np.clip(
            rng.choice([cfg.horizon_s * .27, cfg.horizon_s * .56], count) +
            rng.normal(0, cfg.horizon_s / (18 * cfg.burstiness), count),
            0, cfg.horizon_s * .77,
        )
    arrivals.sort()
    xs=[]
    for i, a in enumerate(arrivals):
        flexible = bool(rng.random() < .22)
        inp = int(np.clip(rng.lognormal(math.log(410), .62), 48, 4000))
        out = int(np.clip(rng.lognormal(math.log(78), .65), 8, 800))
        xs.append(Request(i, float(a), inp, out, flexible,
                          cfg.batch_slo_ms if flexible else cfg.interactive_slo_ms))
    return xs


def service_time_s(req: Request, gpu, speed_mult: float = 1.0) -> float:
    return 0.011 + req.input_tokens / (gpu.prefill_tok_s * speed_mult) + req.output_tokens / (gpu.decode_tok_s * speed_mult)


def expected_energy_j(req: Request, gpu, low_power: bool = False) -> float:
    speed = .83 if low_power else 1.
    power = gpu.active_w * (.74 if low_power else 1.)
    return power * service_time_s(req, gpu, speed)


def _millipredict(req, gpu, t, busy_until, queued_service_s: float, cfg) -> float:
    """Cheap queue-aware completion estimate using maintained queue-work totals."""
    return 1000 * (max(t, busy_until) + queued_service_s + service_time_s(req, gpu) - req.arrival_s) + 2 * network_ms(gpu.region, cfg)


def milp_assignments(reqs: list[Request], cfg: Settings, policy: str) -> tuple[dict[int, int], str]:
    """Offline relaxed MILP: one choice/request + time-budget/device, not queue feasibility.

    Oracle uses future realized synthetic CI; predictive uses future forecast but
    still sees all future request arrivals. Neither is deployable online.
    """
    try:
        from scipy.optimize import milp, Bounds, LinearConstraint
        from scipy.sparse import lil_matrix
        n, g = len(reqs), len(DEVICES)
        costs=np.zeros(n*g, dtype=float)
        a=lil_matrix((n+g, n*g), dtype=float)
        for i,r in enumerate(reqs):
            for j,d in enumerate(DEVICES):
                idx=i*g+j
                tm=service_time_s(r,d)
                ci=(carbon_at(r.arrival_s,d.region,cfg.average_vs_marginal)
                    if policy=="oracle_milp" else
                    forecast_at(r.arrival_s,d.region,cfg.seed,cfg.forecast_noise,cfg.average_vs_marginal,cfg.time_slot_s))
                emissions=expected_energy_j(r,d)/3_600_000*ci
                net=2*network_ms(d.region,cfg)
                # Proxy latency penalty; no future queue-aware SLO guarantee
                costs[idx]=emissions+0.003*(tm*1000+net)/max(r.deadline_ms,1)
                a[i,idx]=1.
                a[n+j,idx]=tm
        lower=np.r_[np.ones(n),np.zeros(g)]
        upper=np.r_[np.ones(n),np.full(g, cfg.horizon_s*.92)]
        res=milp(costs, integrality=np.ones(n*g),bounds=Bounds(0,1),
                 constraints=LinearConstraint(a.tocsr(),lower,upper),
                 options={"time_limit":12.0,"mip_rel_gap":.02})
        if res.x is None:
            raise ValueError(f"MILP returned no incumbent (status={res.status}; message={res.message})")
        x=np.asarray(res.x,dtype=float).reshape(n,g)
        row_sums=x.sum(axis=1)
        if not np.allclose(row_sums,1.0,atol=1e-5):
            raise ValueError("MILP incumbent failed one-device-per-request feasibility check")
        if np.any(x < -1e-6) or np.any(x > 1.0+1e-6):
            raise ValueError("MILP incumbent violates binary variable bounds")
        assignment={r.rid:int(np.argmax(x[i])) for i,r in enumerate(reqs)}
        used=np.zeros(g,dtype=float)
        for i,r in enumerate(reqs):
            used[assignment[r.rid]]+=service_time_s(r,DEVICES[assignment[r.rid]])
        if np.any(used > cfg.horizon_s*.92+1e-5):
            raise ValueError("MILP incumbent violates aggregate per-device time budget")
        if int(res.status)==0 and bool(res.success):
            quality="OPTIMAL"
        elif int(res.status)==1:
            quality="FEASIBLE_LIMITED"
        else:
            raise ValueError(f"MILP terminated without an accepted feasible status={res.status}: {res.message}")
        gap=getattr(res,"mip_gap",None)
        gap_text="NA" if gap is None or not np.isfinite(gap) else f"{float(gap):.6f}"
        return assignment, f"MILP_RELAXED_OFFLINE_{quality};SCIPY_STATUS={res.status};MIP_GAP={gap_text}"
    except Exception as exc:
        return {r.rid:min(range(len(DEVICES)), key=lambda j:
                  expected_energy_j(r, DEVICES[j])*carbon_at(r.arrival_s,DEVICES[j].region))
                for r in reqs}, f"RELAXED_MILP_FALLBACK:{type(exc).__name__}"


def calculate_temporal_deferral_s(
    arrival_s: float,
    current_forecast: float,
    next_forecast: float,
    deadline_ms: float,
    predicted_e2e_ms: float,
    safety_margin_ms: float,
    slot_s: float,
    max_deferral_s: float,
) -> float:
    """Wait only until the next forecast boundary when it is both useful and safe.

    Deferral is rejected if the next forecast is not cleaner, the next boundary
    exceeds the configured wait budget, or the remaining latency slack is too small.
    """
    if slot_s <= 0 or max_deferral_s < 0:
        raise ValueError("slot_s must be positive and max_deferral_s non-negative")
    if next_forecast >= current_forecast:
        return 0.0
    next_boundary = (math.floor(max(0.0, arrival_s) / slot_s) + 1) * slot_s
    wait_s = max(0.0, next_boundary - arrival_s)
    slack_s = max(0.0, (deadline_ms - predicted_e2e_ms - safety_margin_ms) / 1000.0)
    if wait_s <= 1e-9 or wait_s > max_deferral_s + 1e-9 or wait_s > slack_s + 1e-9:
        return 0.0
    return float(wait_s)


def run_policy(reqs: list[Request], cfg: Settings, policy: str):
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    policy_offline=policy.endswith("milp")
    assignments,milp_status=milp_assignments(reqs,cfg,policy) if policy_offline else ({},"NOT_APPLICABLE")
    queues=[deque() for _ in DEVICES]
    # Maintain estimated queued service work incrementally; recomputing a sum
    # over the full queue for every candidate caused quadratic sensitivity runs.
    queue_service_s=[0.]*len(DEVICES)
    free=[0.]*len(DEVICES)
    done=[]
    batch_events=[]
    decisions=[]
    completed=[] # completion time, violated flag; feedback ONLY after completion
    # Precompute common random-number failures once, keyed by request ID. Every
    # policy then sees identical synthetic service-failure outcomes.
    failure_rng=np.random.default_rng(cfg.seed+11001)
    failure_by_rid={r.rid:bool(x<cfg.failure_probability)
                    for r,x in zip(reqs,failure_rng.random(len(reqs)))}
    seen_violations=deque(maxlen=35)
    margin=120.
    last_carbon_bucket=-1
    recent_forecast_errors=deque(maxlen=12)
    rr=0

    def flush(now):
        nonlocal margin
        # Dispatch eligible queues in event-time order, even if between arrivals.
        while True:
            choices=[]
            for j,d in enumerate(DEVICES):
                if not queues[j]:
                    continue
                first=queues[j][0]
                bw=(.025 if cfg.batching else 0.)
                start=max(free[j],first["eligible_s"],first["req"].arrival_s+bw)
                if start <= now+1e-9:
                    choices.append((start,j))
            if not choices:
                break
            start,j=min(choices)
            d=DEVICES[j]
            first=queues[j].popleft()
            queue_service_s[j]=max(0.0,queue_service_s[j]-service_time_s(first["req"],d,first["frequency_factor"]))
            members=[first]
            max_members=6 if cfg.batching else 1
            # Batch requests already admitted by dispatch time; honor KV limit
            kv=first["req"].input_tokens + first["req"].output_tokens
            while queues[j] and len(members)<max_members:
                c=queues[j][0]
                tokens=c["req"].input_tokens+c["req"].output_tokens
                kv_gb=(kv+tokens)*d.kv_gb_per_token
                if c["eligible_s"]>start or c["req"].arrival_s>start or kv_gb>max(1.,d.vram_gb*.45):
                    break
                member=queues[j].popleft()
                queue_service_s[j]=max(0.0,queue_service_s[j]-service_time_s(member["req"],d,member["frequency_factor"]))
                members.append(member)
                kv+=tokens
            n=len(members)
            batch_id=len(batch_events)
            # A *proxy* for prefill/decode microbatch service time; explicitly synthetic
            freq_mult=min(x["frequency_factor"] for x in members)
            prefill_s=(sum(x["req"].input_tokens for x in members)/d.prefill_tok_s) * (.93 if n>1 else 1.) /freq_mult + .011
            decode_s=(max(x["req"].output_tokens for x in members)/d.decode_tok_s) * (1+.12*(n-1))/freq_mult
            service_s=prefill_s+decode_s
            end=start+service_s
            free[j]=end
            # active power decreases in modeled frequency state; this is NOT measured DVFS
            power=(d.active_w * (.74 if freq_mult<1 else 1.))
            batch_events.append({"batch_id":batch_id,"gpu":d.name,"region":d.region,"start_s":start,"end_s":end,
                                 "duration_s":service_s,"power_w":power,
                                 "batch_size":n,"kv_gb":kv*d.kv_gb_per_token,
                                 "gpu_memory_used_pct":min(100.,55+100*(kv*d.kv_gb_per_token)/d.vram_gb),
                                 "frequency_factor":freq_mult})
            tick_ms=(1000./d.decode_tok_s)*(1+.12*(n-1))/freq_mult
            for x in members:
                r=x["req"]
                network=2*network_ms(d.region,cfg)
                ttft=1000*(start+prefill_s-r.arrival_s)+network+tick_ms
                e2e=ttft+max(r.output_tokens-1,0)*tick_ms
                end_i=r.arrival_s+(e2e/1000.)
                violated=bool(e2e>r.deadline_ms)
                failure=failure_by_rid[r.rid]
                # modelled energy per request, shared batch energy allocated in proportion to tokens
                share=(r.input_tokens+r.output_tokens)/sum(z["req"].input_tokens+z["req"].output_tokens for z in members)
                joules=power*service_s*share
                # Emissions use the *actual* synthetic grid CI, not forecast.
                ci=carbon_at((start+end)/2.,d.region,cfg.average_vs_marginal)
                done.append({"rid":r.rid,"batch_id":batch_id,"policy":policy,"arrival_s":r.arrival_s,"end_s":end_i,
                             "gpu":d.name,"region":d.region,"flexible":r.flexible,
                             "input_tokens":r.input_tokens,"output_tokens":r.output_tokens,
                             "deadline_ms":r.deadline_ms,"ttft_ms":ttft,"tpot_ms":tick_ms,
                             "itl_ms":tick_ms,"e2e_ms":e2e,"queue_wait_ms":1000*(start-r.arrival_s),
                             "batch_size":n,"kv_gb":kv*d.kv_gb_per_token,
                             "gpu_memory_used_pct":min(100.,55+100*(kv*d.kv_gb_per_token)/d.vram_gb),
                             "energy_j":joules,"power_w":power,"power_consumption_w":power,
                             "gpu_execution_time_s":service_s*share,"energy_kwh":joules/3_600_000,
                             "carbon_intensity_gco2e_kwh":ci,
                             "carbon_gco2e":joules/3_600_000*ci*cfg.pue,
                             "violation":violated,"failure":failure,
                             "status":"failed" if failure else "served",
                             "allocated_gpu_time_s":service_s*share})
                heappush(completed,(end_i,1 if violated else 0))

    for r in reqs:
        t=r.arrival_s
        flush(t)
        while completed and completed[0][0] <= t:
            _, violated = heappop(completed)
            seen_violations.append(violated)
        bucket=int(t//cfg.time_slot_s)
        uses_forecast = (
            policy == "forecast_fixed" or policy == "predictive_milp" or
            (policy == "pace_adaptive" and cfg.prediction)
        )
        if bucket!=last_carbon_bucket:
            # At the start of a new interval, score the forecast issued one slot
            # earlier for this interval against the now-observed interval value.
            if bucket>0 and uses_forecast:
                target_t=bucket*cfg.time_slot_s
                errors=[]
                for region in ("Region_A","Region_B"):
                    prediction=forecast_at(target_t,region,cfg.seed,cfg.forecast_noise,
                                           cfg.average_vs_marginal,cfg.time_slot_s)
                    realized=carbon_at(target_t,region,cfg.average_vs_marginal)
                    errors.append(abs(prediction-realized))
                recent_forecast_errors.append(float(np.mean(errors)))
            last_carbon_bucket=bucket
        pred_error=float(np.mean(recent_forecast_errors)) if recent_forecast_errors else 0.
        violation_rate=float(np.mean(seen_violations)) if seen_violations else 0.
        if policy=="pace_adaptive":
            if cfg.adaptive:
                margin=float(np.clip(100 + 2.6*pred_error + (380 if violation_rate>.01 else 0),90,950))
            else:
                # The no-adaptive ablation is a fixed-margin PACE comparator,
                # not a zero-margin configuration.
                margin=200.0
        elif policy=="forecast_fixed":
            margin=200.0
        else:
            margin=0.0
        allowed=range(len(DEVICES)) if cfg.spatial else [0,2,4]
        predicted=[]
        for j in allowed:
            d=DEVICES[j]
            latency_ms=_millipredict(r,d,t,free[j],queue_service_s[j],cfg)
            now_ci=carbon_at(t,d.region,cfg.average_vs_marginal)
            pred_ci=(forecast_at(t,d.region,cfg.seed,cfg.forecast_noise,
                                 cfg.average_vs_marginal,cfg.time_slot_s)
                     if uses_forecast else now_ci)
            energy=expected_energy_j(r,d)
            predicted.append((j,latency_ms,energy,now_ci,pred_ci))
        candidates=[x for x in predicted if x[1] + margin <= r.deadline_ms]
        viable=candidates or predicted
        if policy=="static":
            j=3 if cfg.spatial else 2
        elif policy=="round_robin":
            j=list(allowed)[rr%len(list(allowed))];rr+=1
        elif policy in {"latency_aware","performance_first"}:
            j=min(predicted,key=lambda x:x[1])[0]
        elif policy=="energy_first":
            j=min(viable,key=lambda x:(x[2],x[1]))[0]
        elif policy in {"reactive_carbon","carbon_greedy"}:
            j=min(viable,key=lambda x:(x[2]*x[3],x[1]))[0]
        elif policy in {"forecast_fixed","pace_adaptive"}:
            selection_uses_forecast = (policy == "forecast_fixed" or
                                       (policy == "pace_adaptive" and cfg.prediction))
            j=min(viable,key=lambda x:(x[2]*(x[4] if selection_uses_forecast else x[3]),x[1]))[0]
        elif policy_offline:
            j=assignments[r.rid]
        else:
            raise AssertionError(policy)
        d=DEVICES[j]
        est=next(x[1] for x in predicted if x[0]==j)
        wait=0.0
        can_defer = (
            r.flexible and cfg.temporal and
            (policy in {"forecast_fixed","predictive_milp","oracle_milp"} or
             (policy=="pace_adaptive" and cfg.prediction))
        )
        if can_defer:
            if policy=="oracle_milp":
                current_signal=carbon_at(t,d.region,cfg.average_vs_marginal)
                next_signal=carbon_at(t+cfg.time_slot_s,d.region,cfg.average_vs_marginal)
            else:
                current_signal=forecast_at(t,d.region,cfg.seed,cfg.forecast_noise,
                                           cfg.average_vs_marginal,cfg.time_slot_s)
                next_signal=forecast_at(t+cfg.time_slot_s,d.region,cfg.seed,cfg.forecast_noise,
                                        cfg.average_vs_marginal,cfg.time_slot_s)
            wait=calculate_temporal_deferral_s(
                t,current_signal,next_signal,r.deadline_ms,est,margin,
                cfg.time_slot_s,cfg.temporal_max_deferral_s)
        # Frequency is a simulation knob, never actual device DVFS support.
        dvfs_signal = (forecast_at(t,d.region,cfg.seed,cfg.forecast_noise,
                                   cfg.average_vs_marginal,cfg.time_slot_s)
                       if cfg.prediction else carbon_at(t,d.region,cfg.average_vs_marginal))
        slow=(policy=="pace_adaptive" and cfg.dvfs and
              est+margin+300 < r.deadline_ms and dvfs_signal>340.)
        frequency_factor=.83 if slow else 1.
        queues[j].append({"req":r,"eligible_s":t+wait,"frequency_factor":frequency_factor})
        queue_service_s[j]+=service_time_s(r,d,frequency_factor)
        decisions.append({"rid":r.rid,"arrival_s":t,"policy":policy,"gpu":d.name,
                          "region":d.region,"carbon_actual":carbon_at(t,d.region,cfg.average_vs_marginal),
                          "carbon_forecast":(forecast_at(t,d.region,cfg.seed,cfg.forecast_noise,
                                                         cfg.average_vs_marginal,cfg.time_slot_s)
                                             if uses_forecast else np.nan),
                          "forecast_used":bool(uses_forecast),
                          "predicted_e2e_ms":est,"safety_margin_ms":margin,
                          "deferred_s":wait,"frequency_factor":frequency_factor,
                          "queued":len(queues[j]),"forecast_error_seen":pred_error,
                          "completed_violation_feedback_rate":violation_rate})
    flush(float('inf'))
    # Every job must be accounted for exactly once, never dropped silently.
    if len(done)!=len(reqs):
        raise RuntimeError(f"Lost requests: {len(done)} outcomes vs {len(reqs)} arrivals")
    events=pd.DataFrame(done).sort_values("rid").reset_index(drop=True)
    batches=pd.DataFrame(batch_events)
    dec=pd.DataFrame(decisions)
    return events,batches,dec,milp_status


def integrate_idle_energy(cfg: Settings, observation_end_s: float | None = None) -> tuple[float,float]:
    """Provisioned-idle boundary from t=0 through the actual observation end.

    The end is extended when queued work completes after the nominal arrival horizon,
    so post-horizon service time is not omitted from the energy boundary.
    """
    end=max(float(cfg.horizon_s), float(observation_end_s or cfg.horizon_s))
    step=2.
    en=co2=0.
    for d in DEVICES:
        for t in np.arange(0,end,step):
            duration=min(step,end-t)
            e=d.idle_w*duration/3_600_000
            en+=e
            co2+=e*carbon_at(t+duration/2,d.region,cfg.average_vs_marginal)*cfg.pue
    return en,co2


def summarize(events: pd.DataFrame,batches: pd.DataFrame,decisions: pd.DataFrame,
              cfg: Settings, policy: str, milp_status: str) -> dict:
    n=len(events)
    if n == 0:
        raise ValueError("Cannot summarize an empty request set")

    first_arrival=float(events.arrival_s.min())
    last_completion=float(events.end_s.max())
    completion_window=max(last_completion-first_arrival, 1e-9)
    observation_end=max(float(cfg.horizon_s), last_completion,
                        float(batches.end_s.max()) if len(batches) else 0.0)
    idle_kwh,idle_co2=integrate_idle_energy(cfg, observation_end)

    active_j=float(events.energy_j.sum())
    extra_j=0.0
    extra_co2=0.0
    for row in batches.itertuples(index=False):
        d=next(x for x in DEVICES if x.name==row.gpu)
        incremental_power=max(0.0,row.power_w-d.idle_w)
        joules=incremental_power*row.duration_s
        extra_j+=joules
        extra_co2+=joules/3_600_000*carbon_at((row.start_s+row.end_s)/2.,row.region,cfg.average_vs_marginal)*cfg.pue

    # A request that fails is an availability failure. Latency SLO misses and
    # request-level service failures are reported separately and jointly.
    latency_miss=events.violation.astype(bool)
    failed=events.failure.astype(bool)
    request_slo_failure=latency_miss | failed
    served=events.loc[events.status=="served"]
    interactive=events.loc[~events.flexible]
    flexible=events.loc[events.flexible]
    served_interactive=interactive.loc[interactive.status=="served"]
    served_flexible=flexible.loc[flexible.status=="served"]

    busy_by_gpu=(batches.groupby("gpu").duration_s.sum().to_dict()
                 if len(batches) else {})
    total_busy_s=float(sum(busy_by_gpu.values()))
    mean_utilization=100.0*total_busy_s/(len(DEVICES)*observation_end)
    active_power_time=float((batches.power_w*batches.duration_s).sum()) if len(batches) else 0.0
    busy_duration=float(batches.duration_s.sum()) if len(batches) else 0.0
    mean_active_power=active_power_time/busy_duration if busy_duration>0 else 0.0
    total_cluster_kwh=idle_kwh+extra_j/3_600_000
    total_cluster_carbon=idle_co2+extra_co2
    successful_tokens=float(served.output_tokens.sum()) if len(served) else 0.0

    return {
        "policy":policy,"requests":n,
        "carbon_gco2e_per_1k_req":1000*total_cluster_carbon/n,
        "energy_kwh_per_1k_req":1000*total_cluster_kwh/n,
        "active_only_carbon_gco2e_per_1k_req":1000*float(events.carbon_gco2e.sum())/n,
        "active_only_kwh_per_1k_req":1000*active_j/3_600_000/n,
        "p95_e2e_ms":float(np.percentile(events.e2e_ms,95,method="linear")),
        "p99_e2e_ms":float(np.percentile(events.e2e_ms,99,method="linear")),
        "p99_successful_e2e_ms":float(np.percentile(served.e2e_ms,99,method="linear")) if len(served) else float("nan"),
        "p99_interactive_ms":float(np.percentile(served_interactive.e2e_ms,99,method="linear")) if len(served_interactive) else float("nan"),
        "p99_flexible_ms":float(np.percentile(served_flexible.e2e_ms,99,method="linear")) if len(served_flexible) else float("nan"),
        "p99_interactive_attempted_ms":float(np.percentile(interactive.e2e_ms,99,method="linear")) if len(interactive) else float("nan"),
        "p99_flexible_attempted_ms":float(np.percentile(flexible.e2e_ms,99,method="linear")) if len(flexible) else float("nan"),
        "p99_ttft_ms":float(np.percentile(served.ttft_ms,99,method="linear")) if len(served) else float("nan"),
        "p99_itl_ms":float(np.percentile(served.itl_ms,99,method="linear")) if len(served) else float("nan"),
        "p99_interactive_sample_n":int(len(served_interactive)),
        "p99_tail_observations_interactive":int(math.ceil(len(served_interactive)*0.01)),
        "p99_minimum_tail_observations_for_descriptive_reporting":50,
        "tail_quantile_warning":bool(math.ceil(len(served_interactive)*0.01)<50),
        "latency_slo_violation_pct":float(latency_miss.mean()*100),
        "slo_violation_pct":float(request_slo_failure.mean()*100),
        "interactive_slo_violation_pct":float((interactive.violation.astype(bool)|interactive.failure.astype(bool)).mean()*100) if len(interactive) else 0.0,
        "availability_pct":100*len(served)/n,
        "availability_failure_pct":100*float(failed.mean()),
        "throughput_req_s":len(served)/completion_window,
        "throughput_tokens_s":successful_tokens/completion_window,
        "offered_requests_per_s":n/max(float(events.arrival_s.max()-first_arrival),1e-9),
        "completion_window_s":completion_window,
        "observation_end_s":observation_end,
        "gpu_busy_seconds_total":total_busy_s,
        "mean_power_w_active":mean_active_power,
        "mean_cluster_power_w":total_cluster_kwh*3_600_000/observation_end,
        "mean_gpu_utilization_pct":float(np.clip(mean_utilization,0,100)),
        "max_queue_at_admission":int(decisions.queued.max()) if len(decisions) else 0,
        "mean_kv_gb":float(events.kv_gb.mean()),
        "max_memory_utilization_pct":float(events.gpu_memory_used_pct.max()),
        "energy_per_request_j":float(events.energy_j.mean()),
        "total_cluster_energy_j_per_request":total_cluster_kwh*3_600_000/n,
        "slo_target_interactive_ms":cfg.interactive_slo_ms,
        "milp_status":milp_status,
        "milp_scope":"OFFLINE_RELAXED_ASSIGNMENT_NO_QUEUE_SEQUENCE_OR_HARD_P99_CONSTRAINT" if policy.endswith("milp") else "NOT_APPLICABLE",
        "data_type":"SYNTHETIC_MODEL_OUTPUT",
    }


def experiment(cfg: Settings, policies=POLICIES, reqs_override=None):
    reqs=generate_requests(cfg) if reqs_override is None else reqs_override
    results={}
    for p in policies:
        ev,ba,de,status=run_policy(reqs,cfg,p)
        results[p]={"events":ev,"batches":ba,"decisions":de,"summary":summarize(ev,ba,de,cfg,p,status)}
    tab=pd.DataFrame([results[p]["summary"] for p in policies])
    base=tab.loc[tab.policy==("static" if "static" in policies else policies[0]),"carbon_gco2e_per_1k_req"].iloc[0]
    tab["carbon_saving_vs_static_pct"]=100*(1-tab.carbon_gco2e_per_1k_req/base)
    return reqs,results,tab
