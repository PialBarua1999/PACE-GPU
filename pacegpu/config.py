"""Explicitly synthetic device and electrical profiles, never vendor measurements."""
from dataclasses import dataclass
import math
from functools import lru_cache
import numpy as np

@dataclass(frozen=True)
class Device:
    name: str
    region: str
    active_w: float
    idle_w: float
    prefill_tok_s: float
    decode_tok_s: float
    vram_gb: float
    kv_gb_per_token: float

# Synthetic proxy values for illustration only; do not cite as GPU specifications.
DEVICES = [
    Device("NVIDIA T4", "Region_A", 85, 19, 2300, 70, 16, 0.00022),
    Device("NVIDIA L4", "Region_B", 95, 19, 4500, 115, 24, 0.00022),
    Device("NVIDIA A100", "Region_A", 260, 54, 7800, 180, 80, 0.00022),
    Device("NVIDIA H100", "Region_B", 320, 65, 11200, 265, 80, 0.00022),
    Device("NVIDIA B200", "Region_A", 525, 100, 17500, 355, 180, 0.00022),
    Device("AMD MI300X", "Region_B", 400, 82, 11800, 280, 192, 0.00022),
]
REGIONS = ("Region_A", "Region_B")
MODEL_PROFILE = "SYNTHETIC_PROXY_NOT_HARDWARE_MEASURED"

# Optional observed UK national CI only; explicitly a TIME-RESCALED counterfactual.
OBSERVED_UK_AVG = None
OBSERVED_UK_FORECAST = None
OBSERVED_UK_HORIZON_S = None

def set_observed_uk_profile(actual, forecast, horizon_s):
    global OBSERVED_UK_AVG, OBSERVED_UK_FORECAST, OBSERVED_UK_HORIZON_S
    OBSERVED_UK_AVG = np.asarray(actual,dtype=float)
    OBSERVED_UK_FORECAST = np.asarray(forecast,dtype=float)
    OBSERVED_UK_HORIZON_S = float(horizon_s)

def clear_observed_uk_profile():
    global OBSERVED_UK_AVG, OBSERVED_UK_FORECAST, OBSERVED_UK_HORIZON_S
    OBSERVED_UK_AVG = OBSERVED_UK_FORECAST = OBSERVED_UK_HORIZON_S = None

@dataclass(frozen=True)
class Settings:
    seed: int = 2026
    requests: int = 190
    load: float = 1.0
    burstiness: float = 1.0
    forecast_noise: float = 0.15
    horizon_s: float = 420.0
    interactive_slo_ms: float = 2200.0
    batch_slo_ms: float = 15000.0
    network_a_ms: float = 23.0
    network_b_ms: float = 64.0
    pue: float = 1.18
    time_slot_s: float = 5.0
    average_vs_marginal: str = "average"
    batching: bool = True
    dvfs: bool = True
    spatial: bool = True
    temporal: bool = True
    adaptive: bool = True
    prediction: bool = True
    failure_probability: float = 0.002
    temporal_max_deferral_s: float = 5.0


def carbon_at(t_s: float, region: str, kind: str = "average") -> float:
    """Counterfactual synthetic grid carbon signal gCO2e/kWh; includes no real data."""
    t = float(t_s)
    if OBSERVED_UK_AVG is not None:
        from numpy import interp
        f=float(interp(np.clip(t,0,OBSERVED_UK_HORIZON_S)/OBSERVED_UK_HORIZON_S,
                       np.linspace(0,1,len(OBSERVED_UK_AVG)),OBSERVED_UK_AVG))
        if kind=="marginal":
            raise ValueError("Marginal dispatch CI is not provided by the UK average carbon API; never invent it")
        if kind!="average":raise ValueError("Unknown CI kind")
        return f
    if region == "Region_A":
        avg = 350.0 + 155.0 * math.sin(t / 83.0) + 35.0 * math.sin(t / 27.0)
    else:
        avg = 320.0 + 139.0 * math.cos(t / 74.0 + 0.9) - 24.0 * math.sin(t / 33.0)
    if kind == "marginal":
        return max(35., 1.17 * avg + 48.0 * math.sin(t / 47.0 + (0 if region == "Region_A" else 2)))
    if kind != "average":
        raise ValueError("Carbon signal must be average or marginal")
    return max(35., avg)


@lru_cache(maxsize=32768)
def _synthetic_forecast_for_slot(slot: int, region: str, seed: int,
                                 error_level: float, kind: str, slot_s: float) -> float:
    """Cached deterministic forecast for a configured forecast interval."""
    rng=np.random.default_rng(int(seed)+1009*slot+(0 if region=="Region_A" else 1000003))
    prior=carbon_at(max(0.0,slot*slot_s-slot_s),region,kind)
    return max(25.0,prior*(1.0+error_level*float(rng.normal(0,1))))


def forecast_at(t_s: float, region: str, seed: int, error_level: float,
                kind: str = "average", slot_s: float = 30.0) -> float:
    """Deterministic lagged forecast for target time t_s; it never reads future actual CI.

    ``slot_s`` is the forecast issue interval. The default remains 30 seconds for
    backward compatibility; the simulator passes its configured slot explicitly.
    """
    if slot_s <= 0:
        raise ValueError("slot_s must be positive")
    if OBSERVED_UK_FORECAST is not None:
        if kind!="average":raise ValueError("UK average forecast cannot be used as marginal CI")
        return float(np.interp(np.clip(t_s,0,OBSERVED_UK_HORIZON_S)/OBSERVED_UK_HORIZON_S,
                              np.linspace(0,1,len(OBSERVED_UK_FORECAST)),OBSERVED_UK_FORECAST))
    slot=int(max(0,t_s)//slot_s)
    return _synthetic_forecast_for_slot(slot,region,int(seed),float(error_level),kind,float(slot_s))


def network_ms(region: str, settings: Settings) -> float:
    return settings.network_a_ms if region == "Region_A" else settings.network_b_ms
