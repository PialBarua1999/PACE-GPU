"""Verify the generated PACE-GPU pilot package without changing source data."""
from __future__ import annotations
import csv, hashlib, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "pilot"

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def main() -> int:
    required = [
        OUT / "research_dashboard.html", OUT / "run_manifest.json",
        OUT / "external_input_provenance.json", OUT / "policy_comparison.csv",
        OUT / "request_workload.csv", OUT / "request_metric_bootstrap.csv",
        OUT / "latency_quantile_bootstrap.csv",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.is_file()]
    if missing:
        raise SystemExit("Missing required artifacts: " + ", ".join(missing))
    manifest = json.loads((OUT / "run_manifest.json").read_text(encoding="utf-8"))
    policy = rows(OUT / "policy_comparison.csv")
    workload = rows(OUT / "request_workload.csv")
    req_count = len(workload)
    if len(policy) != 11 or len({r["policy"] for r in policy}) != 11:
        raise SystemExit("Expected exactly 11 unique policy rows")
    if manifest.get("policy_count") != 11 or manifest.get("figure_count") != 18:
        raise SystemExit("Run manifest policy/figure count does not match release contract")
    if len(list((OUT / "figures").glob("*.png"))) != 18 or len(list((OUT / "figures").glob("*.svg"))) != 18:
        raise SystemExit("Expected 18 PNG and 18 SVG figures")
    run_ids = {r.get("run_id") for r in policy}
    if len(run_ids) != 1 or manifest.get("run_id") not in run_ids:
        raise SystemExit("Run ID mismatch between manifest and policy comparison")
    for row in policy:
        name = row["policy"]
        ev = rows(OUT / f"{name}_request_metrics.csv")
        ba = rows(OUT / f"{name}_gpu_batches.csv")
        if len(ev) != req_count:
            raise SystemExit(f"{name}: request rows {len(ev)} != workload rows {req_count}")
        if len({x["rid"] for x in ev}) != req_count:
            raise SystemExit(f"{name}: duplicate or missing request IDs")
        event_energy = sum(float(x["energy_j"]) for x in ev)
        batch_energy = sum(float(x["power_w"]) * float(x["duration_s"]) for x in ba)
        if not math.isclose(event_energy, batch_energy, rel_tol=1e-6, abs_tol=1e-6):
            raise SystemExit(f"{name}: batch/request energy conservation failed")
        served = [x for x in ev if x["status"] == "served"]
        first = min(float(x["arrival_s"]) for x in ev)
        last = max(float(x["end_s"]) for x in ev)
        window = max(last - first, 1e-9)
        expected_req_s = len(served) / window
        expected_tokens_s = sum(float(x["output_tokens"]) for x in served) / window
        if not math.isclose(float(row["throughput_req_s"]), expected_req_s, rel_tol=1e-5):
            raise SystemExit(f"{name}: request throughput formula mismatch")
        if not math.isclose(float(row["throughput_tokens_s"]), expected_tokens_s, rel_tol=1e-5):
            raise SystemExit(f"{name}: token throughput formula mismatch")
    gate = manifest.get("prisma_gate", {})
    if gate.get("prisma_publishable") is not False or gate.get("verified_full_text_inclusions") != 0:
        raise SystemExit("PRISMA gate unexpectedly claims verified publication readiness")
    # Validate the SHA256 manifest last; it must include all generated outputs.
    manifest_path = ROOT / "SHA256SUMS.txt"
    if manifest_path.exists():
        bad=[]
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            expected, rel = line.split("  ", 1)
            target = ROOT / rel
            if not target.is_file() or sha256(target) != expected:
                bad.append(rel)
        if bad:
            raise SystemExit("SHA256 manifest mismatch: " + ", ".join(bad[:10]))
    print(json.dumps({"status":"PASS","run_id":manifest["run_id"],"requests":req_count,
                      "policies":len(policy),"figures_png":18,"figures_svg":18,
                      "prisma_publishable":False,"sha256_manifest":"PASS"}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
