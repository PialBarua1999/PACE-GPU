"""Fail-closed external six-GPU measured profile validation; never silently fills missing hardware data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from .config import DEVICES,Device

REQUIRED={
 'gpu','ai_model','precision','batch_size','active_power_w','idle_power_w',
 'prefill_tokens_per_s','decode_tokens_per_s','observed_p99_e2e_ms',
 'source_url','raw_source_sha256','power_method','latency_method','vram_gb','kv_gb_per_token'
}

def validate_matched_calibration(path:Path):
    """Return measured-proxy device list ONLY with all 6 matched model/precision/batch.

    Still cannot prove original raw instrument calibration or network-region mapping.
    """
    path=Path(path)
    with path.open(encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        missing=REQUIRED-set(rd.fieldnames or [])
        if missing:raise ValueError(f'Missing columns: {sorted(missing)}')
        rows=list(rd)
    if len(rows)!=len(DEVICES):raise ValueError('Require exactly one measured record for each of six GPUs')
    names={d.name for d in DEVICES}
    if {r['gpu'] for r in rows}!=names:raise ValueError('Hardware names must match all six profiles, no duplicates')
    required_text=['ai_model','precision','batch_size','source_url','raw_source_sha256',
                   'power_method','latency_method']
    for row in rows:
        empty=[key for key in required_text if not str(row.get(key,'')).strip()]
        if empty:
            raise ValueError(f'Missing required calibration metadata for {row.get("gpu", "unknown")}: {empty}')
        try:
            batch=int(row['batch_size'])
        except (TypeError,ValueError):
            raise ValueError(f'Invalid batch_size for {row["gpu"]}; expected a positive integer')
        if batch<1:
            raise ValueError(f'Invalid batch_size for {row["gpu"]}; expected a positive integer')
        row['batch_size']=str(batch)
        row['ai_model']=row['ai_model'].strip()
        row['precision']=row['precision'].strip()
    matches={(r['ai_model'],r['precision'],r['batch_size']) for r in rows}
    if len(matches)!=1:raise ValueError('Unmatched AI model, precision or batch size; direct comparisons prohibited')
    prof={}
    observed_p99={}
    for r in rows:
        vals={k:float(r[k]) for k in ['active_power_w','idle_power_w','prefill_tokens_per_s','decode_tokens_per_s','observed_p99_e2e_ms','vram_gb','kv_gb_per_token']}
        if any(x<=0 for x in vals.values()):raise ValueError(f'Nonpositive measured field: {r["gpu"]}')
        if vals['idle_power_w']>=vals['active_power_w']:raise ValueError('Idle power cannot exceed active power')
        if len(r['raw_source_sha256'])!=64 or any(c not in '0123456789abcdefABCDEF' for c in r['raw_source_sha256']):
            raise ValueError('Require a 64-digit SHA256 of the actual underlying raw measurement source')
        if not r['source_url'].startswith('https://'):raise ValueError('Require cited HTTPS source')
        if not r['power_method'] or not r['latency_method']:raise ValueError('Measurement methods required')
        original=next(d for d in DEVICES if d.name==r['gpu'])
        prof[r['gpu']]=Device(original.name,original.region,vals['active_power_w'],vals['idle_power_w'],
                              vals['prefill_tokens_per_s'],vals['decode_tokens_per_s'],
                              vals['vram_gb'],vals['kv_gb_per_token'])
        observed_p99[r['gpu']]=vals['observed_p99_e2e_ms']
    return [prof[d.name] for d in DEVICES],{"ai_model_precision_batch":list(matches)[0],"input_csv_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "observed_p99_e2e_ms_reference_by_gpu":observed_p99,
        "status":"USER_SUPPLIED_MATCHED_MEASUREMENT_PROFILES_NOT_INDEPENDENTLY_VALIDATED",
        "caveat":"Power and prefill/decode rates parameterize the model. Supplied observed p99 is retained as an external validation reference; it is not injected as simulated latency. CSV consistency does not verify original hardware, method or provenance."}

def activate_matched_csv(path:Path):
    profiles,meta=validate_matched_calibration(path)
    # Mutable in-place list ensures all modules importing DEVICES observe the same inventory.
    DEVICES[:]=profiles
    return meta

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    a=p.parse_args()
    _,report=validate_matched_calibration(a.input)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
