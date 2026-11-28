"""Explicit public-data download with SHA256 + provenance; never silently synthetic."""
import argparse
import csv
import json
import urllib.request
from pathlib import Path
from .evidence import write_provenance

SOURCES={
 'open_telco':('https://huggingface.co/datasets/emolero/open-telco-energy-logs/resolve/main/all_runs.jsonl','open_telco_all_runs.jsonl','MEASURED_PUBLIC_H100_AGGREGATES'),
 'leadgreen':('https://huggingface.co/datasets/leadgreen/green-token-index/resolve/main/index.csv','leadgreen_index.csv','SECONDARY_ENERGY_INDEX'),
 'azure_2023':('https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv','azure_llm_inference_2023.csv','OBSERVED_REQUEST_COUNTS_AND_TOKENS_NO_ENERGY'),
 'uk_carbon':('https://api.carbonintensity.org.uk/intensity/date/2026-06-01','uk_carbon_2026_06_01.json','OBSERVED_UK_GRID_SIGNAL_NOT_AZURE_SITE'),
}

def fetch(name:str, root:Path, timeout:int=40):
    if name not in SOURCES:raise ValueError(f"Unknown source {name}")
    url,fn,kind=SOURCES[name]
    target=root/'data'/'real_downloads'/fn
    target.parent.mkdir(parents=True,exist_ok=True)
    req=urllib.request.Request(url,headers={'User-Agent':'PACEGPU-Research-Data-Audit/0.5.0'})
    try:
        with urllib.request.urlopen(req,timeout=timeout) as response:
            payload=response.read()
        if len(payload)<30:raise ValueError('Unexpectedly small response')
        if name=='open_telco':
            line=next(line for line in payload.decode('utf-8').splitlines() if line.strip())
            j=json.loads(line)
            if not {'hardware','total_energy_wh'}.issubset(j):raise ValueError('Unknown Open-Telco schema')
        if name=='leadgreen':
            head=next(csv.reader(payload.decode('utf-8-sig').splitlines()))
            if len(head)<3:raise ValueError('Unexpected Lead Green CSV schema')
        if name=='uk_carbon' and 'data' not in json.loads(payload):raise ValueError('Missing UK carbon data key')
        if name=='azure_2023' and not payload[:500].lower().count(b'timestamp'):
            raise ValueError('Unexpected Azure trace header')
        target.write_bytes(payload)
        provenance=write_provenance(target,url,kind,'Downloaded original bytes; see source license. No model calibration assumed.')
        return target,provenance
    except Exception as exc:
        raise RuntimeError(f'{name} download or validation FAILED; no synthetic fallback: {exc}') from exc


def calibration_coverage(root:Path) -> dict:
    """This is a strict validation gate, not a pretence of full calibration."""
    downloaded=list((root/'data'/'real_downloads').glob('*.provenance.json'))
    return {"public_files_downloaded":len(downloaded),"matched_six_gpu_model_precision_batch_power_latency":False,
            "hardware_calibrated":False,"reason":"No verified matched six-GPU model/precision/batch/power/latency telemetry; simulation uses synthetic profiles."}


def main():
    p=argparse.ArgumentParser(description='Fetch real open data; fail explicitly if blocked')
    p.add_argument('source',choices=sorted(SOURCES))
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    target,meta=fetch(args.source,root)
    print('Downloaded:',target,'\nSHA256:',meta['sha256_of_local_bytes'])
if __name__=='__main__':main()
