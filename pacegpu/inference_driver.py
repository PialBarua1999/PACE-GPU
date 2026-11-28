"""Measure request-level latency against a local OpenAI-compatible inference endpoint.

This records HTTP end-to-end time, time-to-first-content-chunk and content-chunk
inter-arrival times. Chunk intervals are NOT claimed to be token-level ITL because
servers may stream multiple tokens per chunk. Token counts are recorded only when
the server returns usage metadata.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


def load_prompts(path: Path | None, count: int) -> list[str]:
    if path is None:
        return [f"Write a concise factual response in 80 words. Benchmark request {i+1}." for i in range(count)]
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or "prompt" not in reader.fieldnames:
            raise ValueError("Prompt CSV must contain a 'prompt' column")
        prompts=[str(row.get("prompt", "")).strip() for row in reader]
    prompts=[x for x in prompts if x]
    if not prompts:
        raise ValueError("Prompt CSV contains no non-empty prompts")
    return prompts[:count] if count>0 else prompts


def _content_text(delta) -> str:
    if isinstance(delta,str):
        return delta
    if isinstance(delta,list):
        return "".join(str(x.get("text","")) for x in delta if isinstance(x,dict))
    return ""


def stream_chat_completion(base_url: str, model: str, prompt: str, max_tokens: int,
                           timeout_s: float, api_key: str | None = None) -> dict:
    url=base_url.rstrip("/")+"/chat/completions"
    body={"model":model,"messages":[{"role":"user","content":prompt}],
          "max_tokens":max_tokens,"stream":True,"stream_options":{"include_usage":True}}
    headers={"Content-Type":"application/json"}
    if api_key:
        headers["Authorization"]="Bearer "+api_key
    request=urllib.request.Request(url,data=json.dumps(body).encode("utf-8"),headers=headers,method="POST")
    started=time.perf_counter()
    first_chunk_s=None
    chunk_times=[]
    prompt_tokens=None
    completion_tokens=None
    finish_reason=None
    chunks=0
    try:
        with urllib.request.urlopen(request,timeout=timeout_s) as response:
            for raw in response:
                line=raw.decode("utf-8",errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload=line[5:].strip()
                if payload=="[DONE]":
                    break
                try:
                    item=json.loads(payload)
                except json.JSONDecodeError:
                    continue
                usage=item.get("usage")
                if isinstance(usage,dict):
                    prompt_tokens=usage.get("prompt_tokens",prompt_tokens)
                    completion_tokens=usage.get("completion_tokens",completion_tokens)
                choices=item.get("choices") or []
                if not choices:
                    continue
                choice=choices[0]
                finish_reason=choice.get("finish_reason",finish_reason)
                delta=choice.get("delta",{})
                text=_content_text(delta.get("content")) if isinstance(delta,dict) else ""
                if text:
                    now=time.perf_counter()-started
                    chunks+=1
                    if first_chunk_s is None:
                        first_chunk_s=now
                    chunk_times.append(now)
        elapsed=time.perf_counter()-started
        intervals=np.diff(np.asarray(chunk_times,dtype=float))*1000 if len(chunk_times)>1 else np.asarray([],dtype=float)
        return {"status":"success" if chunks else "empty_stream","http_e2e_ms":elapsed*1000,
                "ttft_first_content_chunk_ms":first_chunk_s*1000 if first_chunk_s is not None else None,
                "content_chunk_count":chunks,
                "chunk_interarrival_mean_ms":float(np.mean(intervals)) if len(intervals) else None,
                "chunk_interarrival_p95_ms":float(np.percentile(intervals,95)) if len(intervals) else None,
                "chunk_interarrival_p99_ms":float(np.percentile(intervals,99)) if len(intervals) else None,
                "prompt_tokens_reported":prompt_tokens,"completion_tokens_reported":completion_tokens,
                "finish_reason":finish_reason,"error":"" if chunks else "HTTP response contained no content chunks"}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        elapsed=time.perf_counter()-started
        return {"status":"error","http_e2e_ms":elapsed*1000,
                "ttft_first_content_chunk_ms":None,"content_chunk_count":chunks,
                "chunk_interarrival_mean_ms":None,"chunk_interarrival_p95_ms":None,
                "chunk_interarrival_p99_ms":None,"prompt_tokens_reported":prompt_tokens,
                "completion_tokens_reported":completion_tokens,"finish_reason":finish_reason,
                "error":f"{type(exc).__name__}: {exc}"}


def run(args) -> dict:
    if args.max_tokens<1 or args.timeout<=0 or args.requests<0:
        raise ValueError("max_tokens and timeout must be positive; requests must be non-negative")
    prompts=load_prompts(Path(args.prompts_csv) if args.prompts_csv else None,args.requests)
    key=os.environ.get(args.api_key_env) if args.api_key_env else None
    output=Path(args.out)
    output.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    started_at=datetime.now(timezone.utc).isoformat()
    for i,prompt in enumerate(prompts,1):
        result=stream_chat_completion(args.base_url,args.model,prompt,args.max_tokens,args.timeout,key)
        rows.append({"request_id":i,"prompt_characters":len(prompt),**result})
        print(f"[{i}/{len(prompts)}] {result['status']} E2E={result['http_e2e_ms']:.1f} ms TTFT={result['ttft_first_content_chunk_ms']}")
    columns=["request_id","prompt_characters","status","http_e2e_ms","ttft_first_content_chunk_ms",
             "content_chunk_count","chunk_interarrival_mean_ms","chunk_interarrival_p95_ms",
             "chunk_interarrival_p99_ms","prompt_tokens_reported","completion_tokens_reported","finish_reason","error"]
    with output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    successful=[r for r in rows if r["status"]=="success"]
    e2e=[r["http_e2e_ms"] for r in successful]
    ttft=[r["ttft_first_content_chunk_ms"] for r in successful if r["ttft_first_content_chunk_ms"] is not None]
    manifest={"measurement_type":"LIVE_OPENAI_COMPATIBLE_STREAMING_REQUEST_LATENCY",
              "started_at_utc":started_at,"completed_at_utc":datetime.now(timezone.utc).isoformat(),
              "endpoint_base_url":args.base_url,"model_label":args.model,
              "requests_attempted":len(rows),"requests_successful":len(successful),
              "success_rate_pct":100*len(successful)/len(rows) if rows else None,
              "http_e2e_p50_p95_p99_ms":{q:float(np.percentile(e,p)) for q,p in (("p50",50),("p95",95),("p99",99))} if e2e else None,
              "ttft_first_content_chunk_p50_p95_p99_ms":{q:float(np.percentile(ttft,p)) for q,p in (("p50",50),("p95",95),("p99",99))} if ttft else None,
              "request_metrics_csv":str(output),
              "token_count_source":"OpenAI-compatible stream usage metadata when returned; null otherwise",
              "itl_limitation":"Chunk inter-arrival intervals are not token-level ITL unless the server emits exactly one token per content chunk.",
              "power_limitation":"Pair with pacegpu.hardware_measure on the same host to sample NVIDIA board power; this driver alone does not measure energy.",
              "privacy":"Prompt text is not written to the output CSV; only prompt character counts are retained."}
    manifest_path=output.with_name("inference_driver_manifest.json")
    manifest_path.write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
    return manifest


def main(argv=None):
    p=argparse.ArgumentParser(description="Measure per-request latency from a local OpenAI-compatible streaming endpoint")
    p.add_argument("--base-url",default="http://127.0.0.1:8000/v1")
    p.add_argument("--model",required=True)
    p.add_argument("--prompts-csv",default=None)
    p.add_argument("--requests",type=int,default=20)
    p.add_argument("--max-tokens",type=int,default=128)
    p.add_argument("--timeout",type=float,default=180.0)
    p.add_argument("--api-key-env",default=None,help="Optional environment variable name holding the API key")
    p.add_argument("--out",default="results/real_gpu/request_latency.csv")
    args=p.parse_args(argv)
    print(json.dumps(run(args),indent=2,allow_nan=False))

if __name__=="__main__":
    main()
