"""Optional live NVIDIA board-power sampler around a user inference command.

This samples nvidia-smi power/utilization/memory while a supplied process runs.
It does not itself measure per-request latency or attribute energy to requests; pair
it with pacegpu.inference_driver or another instrumented inference driver.
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
import numpy as np


def measure(cmd:list[str], dest:Path, interval:float=.25, idle_baseline_w:float|None=None):
    if not cmd:
        raise ValueError('Provide an actual inference command after --')
    if interval <= 0:
        raise ValueError('Sampling interval must be positive')
    if idle_baseline_w is not None and idle_baseline_w < 0:
        raise ValueError('Idle baseline power cannot be negative')
    inventory=subprocess.run(
        ['nvidia-smi','--query-gpu=uuid,name','--format=csv,noheader'],
        capture_output=True,text=True,check=True)
    if not inventory.stdout.strip():
        raise RuntimeError('No NVIDIA GPU found')
    dest.mkdir(parents=True,exist_ok=True)
    proc=subprocess.Popen(cmd)
    readings=[]
    start=time.perf_counter()
    try:
        while proc.poll() is None:
            t=time.perf_counter()-start
            sample=subprocess.run(
                ['nvidia-smi','--query-gpu=uuid,name,power.draw,utilization.gpu,memory.used',
                 '--format=csv,noheader,nounits'],capture_output=True,text=True)
            if sample.returncode==0:
                for line in sample.stdout.strip().splitlines():
                    try:
                        fields=next(csv.reader([line],skipinitialspace=True))
                        uuid,name=fields[0].strip(),fields[1].strip()
                        power,util,memory=(float(x.strip()) for x in fields[2:5])
                        readings.append([t,uuid,name,power,util,memory])
                    except (ValueError,IndexError,StopIteration):
                        continue
            time.sleep(interval)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    if proc.returncode:
        raise RuntimeError(f'Inference workload failed with exit status {proc.returncode}')
    if len(readings)<2:
        raise RuntimeError('Not enough live nvidia-smi power samples')
    trace=dest/'real_gpu_power_trace.csv'
    with trace.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['elapsed_s','gpu_uuid','gpu_name','power_w','utilization_pct','memory_mib'])
        w.writerows(readings)
    energy={}
    for uuid in sorted({row[1] for row in readings}):
        subset=sorted((r for r in readings if r[1]==uuid),key=lambda r:r[0])
        if len(subset)>=2:
            energy[uuid]={
                'gpu_name':subset[0][2],
                'sample_count':len(subset),
                'integrated_board_energy_kwh':float(np.trapezoid([r[3] for r in subset],[r[0] for r in subset])/3_600_000),
                'incremental_energy_above_idle_kwh':(float(np.trapezoid([max(0.0,r[3]-idle_baseline_w) for r in subset],[r[0] for r in subset])/3_600_000) if idle_baseline_w is not None else None),
                'idle_baseline_w_user_supplied':idle_baseline_w,
                'mean_sampled_power_w':float(np.mean([r[3] for r in subset])),
                'mean_utilization_pct':float(np.mean([r[4] for r in subset])),
                'peak_memory_mib':float(max(r[5] for r in subset)),
            }
    meta={
        'measurement_type':'LIVE_LOCAL_NVIDIA_GPU_POWER_SAMPLING',
        'sampler':'nvidia-smi',
        'sample_interval_target_s':interval,
        'idle_baseline_w_user_supplied':idle_baseline_w,
        'measurement_wall_time_s':float(max(r[0] for r in readings)),
        'total_sample_rows':len(readings),
        'gpu_inventory':inventory.stdout.strip().splitlines(),
        'per_gpu_observed_summary':energy,
        'power_sampling_limitations':'Board power sampling only. Does not measure wall-plug/server energy, idle baseline, grid carbon, per-request energy attribution, sampler overhead, or true token-level ITL. Pair with request_latency.csv from an inference driver.',
        'user_supplied_workload_command':cmd,
        'trace_file':trace.name,
    }
    (dest/'real_gpu_measurement_manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return meta

def main():
    p=argparse.ArgumentParser(description='Sample NVIDIA board power while a supplied inference process runs')
    p.add_argument('--out',default='results/real_gpu')
    p.add_argument('--interval',type=float,default=.25)
    p.add_argument('--idle-baseline-w',type=float,default=None,help='Optional measured per-GPU idle power baseline in watts')
    p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args()
    cmd=a.command[1:] if a.command and a.command[0]=='--' else a.command
    print(json.dumps(measure(cmd,Path(a.out),a.interval,a.idle_baseline_w),indent=2))
if __name__=='__main__':main()
