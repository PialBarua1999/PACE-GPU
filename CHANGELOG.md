# Changelog

## 0.5.0 — audited research prototype

- Corrected achieved request/token throughput to use successful completions and the actual request completion window.
- Corrected GPU utilization to use device busy-time divided by provisioned device-time.
- Added per-device resource accounting and explicit total-vs-active energy boundaries.
- Added p99 interactive batch-cluster bootstrap intervals and an upper-1%-tail sample warning.
- Added batch-cluster bootstrap intervals for combined SLO failures, latency deadline misses and availability.
- Paired synthetic failure outcomes across scheduling policies.
- Rejected missing UK carbon forecasts rather than substituting observed actual CI.
- Added run IDs and explicit provenance on every simulation run; stale provenance is overwritten.
- Added a release verifier and Windows Python 3.15.2 CI job.
- Kept PRISMA 46/21 and real six-GPU calibration publication gates blocked until source evidence is supplied.

All generated comparison results remain synthetic/modelled unless a run manifest explicitly records observed inputs or user-supplied calibration. No real hardware experiment is included in this package.
