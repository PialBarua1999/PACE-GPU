# PACE-GPU Research Laboratory — v0.5.0

**Paper focus:** *Latency-Constrained, Carbon-Aware GPU Inference Scheduling: A Comparative Evaluation of Spatial, Temporal, Optimization-Based and Workload-Aware Approaches*

> **Scientific status:** Auditable *synthetic request-level research simulator with data-ingestion and real-hardware measurement hooks*. This is **not** a verified 46→21 PRISMA review, a measurement of all six GPU types, a vLLM hardware emulator, a p99 guarantee, or a paper-ready proof of carbon savings. The 20-row Azure trace excerpt (copied from an earlier prototype, with local SHA256) is real-source *context*, not the main experimental workload.

## Start here — Windows, Python 3.15.2, VS Code Git Bash

1. Download/extract this repository and open the extracted folder using VS Code **File → Open Folder**.
2. Set Terminal → Select Default Profile → **Git Bash**.
3. Open the terminal at the repository root and run:

```bash
py -3.15 --version
py -3.15 -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pytest -q
python -m pacegpu run
```

The version displayed by `py -3.15 --version` should be **3.15.2** for your requested environment. If it is not, use the official [Python 3.15.2 installer](https://www.python.org/downloads/release/python-3152/) rather than pretending to have the requested interpreter. The authoring environment used **Python 3.13.5**; native Windows Python **3.15.2 has not yet been tested in this build environment**. Check `.github/workflows/research-ci.yml` for an automated Python compatibility check.

**View:** `results/pilot/research_dashboard.html` in a browser, plus the individual `results/pilot/figures/*.png`/`*.svg` (18 figures). The ZIP already includes a generated, audited demonstration run: there is no requirement to rerun just to see the results.

For a one-command Git Bash runner use `bash scripts/run_complete_research_gitbash.sh` (after installing). Running again overwrites the generated pilot output consistently with your installed environment.

## Included workstreams (the five requested steps)

| Step | Implementation / output | Truthful completion boundary |
|---|---|---|
| 1. PRISMA & literature evidence | `literature/audit/candidate_references_36.csv`, 46 **unverified placeholder** records, 8 **planned** searches, screening and extraction templates, `PRISMA_AUDIT_GATE.json` | **BLOCKED**: cannot claim the original 46 search results or 21 full-text studies without actual exports and screening |
| 2. Real measurements & energy calibration | Public-source fetchers, original-byte SHA256, source catalog, 20-row Azure context excerpt, `calibration.py` six-GPU same-model validation, local GPU power sampler | Not hardware-calibrated in the demo. H100/B200 datasets may be acquired separately; no complete six-GPU matched data included |
| 3. Request-level validation | Queues, request arrivals, interactive vs batch deadlines, microbatch eligibility, prefill/decode time, KV memory use, TTFT/ITL/E2E p95/p99, synthetic failures | An *analytical model*. Queue and p99 are not calibrated against a serving engine; no real p99 guarantee |
| 4. Policy comparison | 5 primary: static, latency-aware, reactive-carbon, forecast-fixed, PACE-adaptive; plus 6 comparisons: round-robin, performance-first, energy-first, carbon greedy, offline oracle MILP and offline predicted MILP | Offline MILP has future request access and only relaxed capacity constraints; never claim online deployment |
| 5. Results/robustness | 18 PNG/SVG figures (all 16 specified + 2), interactive HTML report, per-request/microbatch/policy CSV, adaptive ablations, forecast/burst tests, repeated scenarios and paired bootstrap | Percentages are synthetic *scenario outcomes*, not verified physical savings or formal statistical inference on field measurements |

## Exactly how the 15 requested implementation areas map

| # | Component | Code / proof |
|---:|---|---|
| 1 | Workload + arrival, interactive/flexible, token lengths, bursts | `simulator.generate_requests`; `synthetic_requests.csv`; figure 18 |
| 2 | Power, energy, utilization and energy/request | `simulator.run_policy` and `summarize`; figures 3–4; per-request and per-GPU files |
| 3 | Average and marginal CI across region and time | `config.carbon_at`; figures 1,13 |
| 4 | Forecast CI vs actual, forecast error | `config.forecast_at`; figures 2,11 |
| 5 | Static/latency/reactive/forecast baselines | `simulator.run_policy` primary policies; figures 5–10 |
| 6 | PACE adaptive scheduler | `pace_adaptive` in `simulator.run_policy` |
| 7 | TTFT/ITL/p95/p99/SLO rate | Request-event CSV; figures 7–8; note no hard SLO guarantee |
| 8 | Adaptive safety margin, historical error and completed SLO feedback | Controller in `simulator.run_policy`; figure 9 |
| 9 | GPU queues, batching, KV and hypothetical power control | `run_policy.flush` and device-profile frequency multiplier, figure 17 |
| 10 | Geo-routed carbon and network/capacity effects | `config`, six device locations and `decisions`; figure 14 |
| 11 | Operational carbon = energy × CI × modelled PUE | `simulator.integrate_idle_energy`/`summarize`; figure 5 |
| 12 | Identical request set comparison | `experiment` uses same `reqs`; `policy_comparison.csv` |
| 13 | Forecast noise and burst variation | `analysis.study_sensitivity`; figures 11–12 |
| 14 | Adaptive, forecast, spatial, deferral, batching, power ablations | `analysis.study_sensitivity`; figure 15 |
| 15 | Load sensitivity, paired seeds, 95% bootstrap | `robustness_repeated_runs.csv`, `paired_seed_bootstrap.json`; figure 16 |

## Datasets — downloadable from your networked computer

These **are not silently replaced by fake datasets if network access fails**.

```bash
python -m pacegpu.public_data open_telco
python -m pacegpu.public_data leadgreen
python -m pacegpu.public_data azure_2023
python -m pacegpu.public_data uk_carbon
```

Success writes `data/real_downloads/<file>` and an adjacent `.provenance.json` containing SHA-256 of its retrieved raw bytes and source URL. Failure prints an error and exits nonzero, without generating fake input.

- [Open-Telco public energy logs](https://huggingface.co/datasets/emolero/open-telco-energy-logs): measured **H100** aggregate campaign records. They do **not** calibrate six GPUs.
- [Lead Green public energy index](https://huggingface.co/datasets/leadgreen/green-token-index): energy index compiled from prior work, not independent raw GPU power traces.
- [Microsoft Azure inference trace](https://github.com/Azure/AzurePublicDataset): real request arrivals/tokens, **no GPU power data**.
- [UK national carbon intensity](https://api.carbonintensity.org.uk/): observed/forecast Great Britain grid CI; **not** the location of the Azure requests; no genuine UK region is asserted by our fake Region_A/B.
- [ML.ENERGY v3](https://huggingface.co/datasets/ml-energy/benchmark-v3): real H100/B200 experiment data requiring a Hugging Face account/accepted access conditions. Review [data toolkit](https://ml.energy/data/). User must authorize; not auto-bypassed.

For a **matched six-GPU** calibration, populate `data/calibration/matched_gpu_measurements_TEMPLATE.csv` with original power, throughput, p99 E2E, model, precision, batch, power and latency methods, dataset URI and original SHA256 for each of the six models; validate using:

```bash
python -m pacegpu.calibration --input your_six_gpu_matched_measurements.csv
python -m pacegpu run --calibration-file your_six_gpu_matched_measurements.csv
```

A matching CSV schema alone is **not** independent verification of measurements; experiment status will remain "user-supplied profiles". Even with real profiles, the arrival sequence and queue equations are modelled. Vendor power ratings are not measured active power.

## A live NVIDIA GPU experiment (required if your proposal promises it)

You must have a physical NVIDIA GPU, `nvidia-smi`, and a **user-supplied** script that actually executes model inference. This project cannot create real measurements remotely. Run:

```bash
python -m pacegpu.hardware_measure --out results/real_gpu -- python your_inference_driver.py
```

The program records sampled power in `real_gpu_power_trace.csv`, integrates the sampled kWh and documents its GPU inventory. Your driver must additionally produce original **per-request latency data** (arrival, TTFT, ITL/TPOT, E2E and SLO); the power-only sampler **cannot validate p99**. NVML board power is not identical to whole-system or embodied carbon. AMD MI300X would require a separate ROCm-specific telemetry implementation (not bundled).

## Important methodological boundaries

- **No fabricated field claim.** A modelled 1% saving is not an observed 1% saving.
- Device names (T4/L4/A100/H100/B200/MI300X) are categories; all demonstration watts, tokens/s and VRAM allocations are hypothetical parameters, **not manufacturer specifications**.
- Total carbon per 1,000 requests includes a **provisioned-idle electricity baseline from t=0 through the actual observation end** plus additional busy power over idle, times **synthetic** CI and PUE. Active-only carbon and energy are separately exported.
- Interactive and flexible requests have different deadlines and separate p99. A median GPU token latency is not end-to-end p99 latency.
- The `forecast_fixed` policy consumes only issuance forecasts; `oracle_milp` is an explicitly **noncausal offline** theoretical comparison. Neither MILP is production-safe or queue-feasible by construction.
- Increases in SLO violations or negative savings must be displayed, not suppressed.
- PRISMA 2020 is a **reporting guideline**; use an explicit review protocol and screening, not just a PRISMA-shaped diagram.

See `docs/RESEARCH_METHODS.md`, `docs/SUPERVISOR_QA_BN.md`, `docs/PUBLICATION_READINESS.md`, `literature/audit/` and `results/pilot/run_manifest.json`.

## GitHub

Before `git push`, check that `data/real_downloads/`, raw gated files, `.env` and tokens remain excluded. The MIT license covers **this source code**, not third-party datasets. Preserve source dataset licenses and attribution.

```bash
git init
git add .
git commit -m "Research release v0.5.0: metric corrections, paired failures, provenance and integrity audit"
# Create your own GitHub repo and add YOUR URL:
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPO.git
git branch -M main
git push -u origin main
```

Author validation on Python 3.13.5: see `docs/TEST_EXECUTION_REPORT.md`. Users should run the exact commands on Python 3.15.2 before claiming native compatibility.

## Optional observed-source counterfactual replay (after downloading)

This avoids presenting external data as measured on the six hypothetical GPUs:

```bash
python -m pacegpu run \
  --azure-trace data/observed_excerpts/azure_2023_first20.csv

# After fetching an official UK API response:
python -m pacegpu run \
  --azure-trace data/real_downloads/azure_llm_inference_2023.csv \
  --uk-carbon-json data/real_downloads/uk_carbon_2026_06_01.json
```

The Azure **relative arrival pattern and token counts** are real source values, but request timestamps are explicitly **rescaled to 72% of the synthetic observation window** and every request is conservatively classified interactive since the true class is unavailable. The UK **national** grid average/forecast series is likewise **time-rescaled to the simulation horizon** and applied identically to both fictional regions, because it is not a location-matched Azure datacenter observation. The UK dataset does not provide marginal CI, so the marginal-signal chart explicitly marks it unavailable rather than inventing values. Matched GPU power/latency remains mandatory before physical performance claims. **The robustness suite intentionally regenerates wholly synthetic requests even when an optional observed-source main replay is used**, and must not be described as measured Azure load sensitivity.
