# Publication readiness and ethical limits

**Current result status:** EARLY RESEARCH PROTOTYPE / PILOT MODELLED DATA. Not field validated.

## Completion gates

| Gate | State | What must be supplied to change state |
|---|---|---|
| Search records 46 (claimed) | BLOCKED | Original eight source-query result exports with timestamps, original IEEE Xplore file, dedup decisions |
| 21 included studies (claimed) | BLOCKED | Title/abstract/full-text screening and exclusion reasons, actual extraction |
| 36 references candidate | REGISTERED_NOT_VERIFIED | Canonical DOI metadata, revised titles, publication status and individual relevance |
| GPU matched six-device calibration | BLOCKED | Measured six-GPU same-model/precision/batch power, energy and latency traces and raw SHA256 |
| Real physical GPU validation | NOT_PERFORMED | One GPU executing a reproducible LLM inference driver; per-request latency and sampled board-power logs |
| p99 Latency SLO guarantee | NOT_CLAIMED | Deployment-system validation and defined service objective; synthetic p99 is insufficient |
| 11 policy simulator + 18 figures | GENERATED | Transparent synthetic demo, not observational evidence |
| GitHub Python 3.15.2 execution | USER/CI_REQUIRED | Run tests/install/simulation on actual Windows 3.15.2 and capture CI log |

## Rules for scientific reporting

1. Every table and figure sourced from `results/pilot` must be labelled 'synthetic/modelled' and must not be referred to as a physical benchmark or true empirical carbon saving.
2. The referenced works are unscreened bibliographic candidates. Do not claim 46→21 PRISMA verified results without original dated exports.
3. A GPU name in a hypothetical profile is never a vendor claim. The `six_gpu_metric_matrix_SYNTHETIC.csv` file is not a comparative measured hardware benchmark.
4. Public data without matching site/timestamp, precision, model and batch is supporting evidence or an illustrative counterfactual, not a coherent observational measurement.
5. Offline MILP values are **not** a real deployable policy; no online hard latency feasibility guarantee exists.
6. Emissions accounting covers operational electricity only, with assumed PUE; market-based offsets and lifecycle embodied carbon are excluded.
7. Report both negative and positive carbon savings, SLO misses, missing values and simulation noise; never select only convenient favourable cases.
8. For real GPU work, publish the driver version, GPU inventory, runtime, model, quantization, batching, concurrency, power measurement interval, request trace and latency definition.
9. For research reproduction, include `results/pilot/run_manifest.json`, source SHAs, clear license attribution, and exact Python/dependency versions from the environment where empirical runs occur.
10. Peer-reviewed literature synthesis and the software counterfactual experiment are **distinct evidence streams** even if they form one paper.


## v0.5.0 validation notes

The v0.5.0 release corrects the interpretation and calculation of achieved throughput (successful completions divided by the actual completion window) and aggregate GPU utilization (GPU busy-seconds divided by provisioned device-seconds). p99 interactive latency is calculated over successfully served interactive requests, with the sample count and a small-sample warning exported. Request-level synthetic failures are keyed by seed and request ID so policy comparisons use paired failure outcomes. Temporal deferral compares the current forecast with the next forecast slot. The UK carbon parser now rejects missing forecasts rather than substituting actual observations. External-input provenance is rewritten on every run, and SHA256SUMS.txt is regenerated after outputs are written.

These changes improve reproducibility and metric validity; they do not convert the analytical simulator into a live serving engine, establish a real p99 SLO guarantee, verify the 46/21 PRISMA claims, or provide real GPU power measurements.


## v0.5.0 statistical reporting

The main CLI run defaults to 2,000 requests; `--requests 10000` is recommended for stronger tail characterization. The report exports within-trace batch-cluster bootstrap 95% intervals for successful interactive p99 latency (`latency_quantile_bootstrap.csv`) and SLO/latency-miss/availability proportions (`request_metric_bootstrap.csv`), plus a paired-seed bootstrap for carbon savings (`paired_seed_bootstrap.json`). These quantify two different sources of simulated variability and must not be presented as field-measurement confidence intervals. A warning is raised when fewer than 50 observations are expected in the upper 1% tail (about 5,000 successful interactive requests). p99 remains descriptive and is not an SLO guarantee.
