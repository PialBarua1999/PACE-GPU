# Validation execution report — PACE-GPU v0.5.0

## Authoring and validation environment

- Python: **3.13.5** on Linux x86_64.
- Full automated test suite: **43 passed**.
- Full CLI run: **successful in `--deep-analysis` mode**; 2,000 main-trace requests, 11 policy rows, 18 PNG figures, 18 SVG figures, HTML dashboard generated.
- Generated release sensitivity: `--deep-analysis` mode with 20 paired nominal-load seeds; five seeds at other loads and in forecast/burst/ablation studies; 300 requests/seed.
- Quicker default mode: 10 paired nominal-load seeds; three seeds at other loads and in forecast/burst/ablation studies; 150 requests/seed.
- p99 uncertainty: 1,000-replicate within-trace batch-cluster bootstrap exported for each policy; upper-1% tail warning raised when fewer than 50 tail observations are expected.
- Request-rate uncertainty: 1,000-replicate within-trace batch-cluster intervals for combined SLO failure, latency misses and availability.
- Carbon uncertainty: paired-seed bootstrap across 20 synthetic seeds in the generated deep-analysis release.
- Resource output: 66 policy/GPU rows in `gpu_resource_summary.csv`.
- PRISMA audit: 36 user-supplied candidate references, 46 unverified placeholder slots, eight planned (not executed) searches, zero verified full-text inclusions. Publication gate remains blocked.
- Real GPU power/latency experiment: **not performed**. All six demo GPU profiles, power, tokens/s and regional carbon traces remain synthetic assumptions. An optional local inference driver and NVIDIA power sampler are included for the user's hardware.

## Important compatibility boundary

The authoring environment did not run native Windows Python **3.15.2**. The user previously confirmed that Python 3.15.2 could install the v0.4.0 package and pass its 24 tests; that does not automatically validate v0.5.0. Run `python -m pip install -e '.[dev]'`, `python -m pytest -q`, and `python -m pacegpu run --requests 200` in the user's Python 3.15.2 Git Bash environment. GitHub Actions includes a Windows/Python 3.15.2 job, but the remote result must be observed before claiming CI compatibility.

## Claims not validated

- PRISMA 46→21 review outcomes and all candidate bibliography records.
- Real NVIDIA/AMD GPU energy, power, throughput or request-level p99.
- Physical regional carbon routing or actual marginal carbon intensity.
- Production p99 SLO guarantee, live availability or production MILP feasibility.
- Any carbon reduction as a real-world field result.

All dashboard comparisons are explicitly synthetic/modelled. The software corrects metric definitions and integrity handling but remains a research simulation prototype, not a field-validated scheduler.
