# বাস্তব GPU Inference Measurement — বাংলা নির্দেশিকা

এই ধাপটি কেবল তখনই চালাবেন যখন আপনার নিজের কম্পিউটারে NVIDIA GPU এবং একই কম্পিউটারে চলমান কোনো local OpenAI-compatible inference server আছে। এই প্যাকেজ নিজে কোনো LLM model ডাউনলোড বা server চালু করে না।

## ১. আগে inference endpoint চালু করুন

আপনার পছন্দের local inference server-কে OpenAI-compatible API-তে চালু করুন। উদাহরণ endpoint: `http://127.0.0.1:8000/v1`। Server-এর model name জেনে নিন। Endpoint অবশ্যই streaming `/chat/completions` সমর্থন করবে।

## ২. Latency measurement চালান

Project root-এ Git Bash খুলে চালান:

```bash
python -m pacegpu.inference_driver \
  --base-url http://127.0.0.1:8000/v1 \
  --model YOUR_LOCAL_MODEL_NAME \
  --prompts-csv data/calibration/inference_prompts_TEMPLATE.csv \
  --requests 5 \
  --max-tokens 128 \
  --out results/real_gpu/request_latency.csv
```

ফলাফল: `request_latency.csv` এবং `inference_driver_manifest.json`। Prompt text CSV-তে লেখা হয় না। Token usage server না দিলে input/output token count null থাকবে।

## ৩. Idle baseline আলাদাভাবে মাপুন

Model server চালু রেখে কিন্তু কোনো request না পাঠিয়ে ৬০ সেকেন্ডের idle sample নিন:

```bash
python -m pacegpu.hardware_measure --out results/real_gpu_idle --interval 0.25 -- python -c "import time; time.sleep(60)"
```

`results/real_gpu_idle/real_gpu_power_trace.csv` থেকে প্রতিটি GPU-এর `power_w`-এর গড় বের করুন। এই measured value workload run-এ `--idle-baseline-w` হিসেবে দেবেন। Idle sample এবং workload sample-এ একই server/model configuration রাখুন।

## ৪. একই সঙ্গে NVIDIA board power sample করুন

একই host-এ server ও GPU চলতে হবে। উদাহরণে `IDLE_W`-এর জায়গায় আগের measured average idle watts বসান:

```bash
python -m pacegpu.hardware_measure \
  --out results/real_gpu \
  --interval 0.25 \
  --idle-baseline-w IDLE_W \
  -- python -m pacegpu.inference_driver \
    --base-url http://127.0.0.1:8000/v1 \
    --model YOUR_LOCAL_MODEL_NAME \
    --prompts-csv data/calibration/inference_prompts_TEMPLATE.csv \
    --requests 5 \
    --max-tokens 128 \
    --out results/real_gpu/request_latency.csv
```

এতে `real_gpu_power_trace.csv`, `real_gpu_measurement_manifest.json`, `request_latency.csv` ও `inference_driver_manifest.json` তৈরি হবে। Idle baseline দিলে board power থেকে অতিরিক্ত (above-idle) energy-এর একটি estimate পাওয়া যায়; এটি এখনও per-request energy attribution বা whole-server energy নয়। Power sampling interval 250 ms-এর চেয়ে দ্রুত/ধীর হলে তা report-এ লিখবেন।

## ৫. বৈজ্ঞানিক সীমাবদ্ধতা

- এই driver sequential request পাঠায়; এটি production concurrency বা continuous batching পরীক্ষা নয়।
- `ttft_first_content_chunk_ms` হলো HTTP request শুরু থেকে প্রথম content chunk আসা পর্যন্ত সময়।
- `chunk_interarrival_*` হলো stream chunk-এর আগমনের ব্যবধান; server এক chunk-এ একাধিক token পাঠাতে পারে, তাই এটিকে প্রকৃত token-level ITL বলবেন না।
- `http_e2e_ms` হলো request শুরু থেকে stream শেষ হওয়া পর্যন্ত সময়।
- Power trace একটি GPU host-এর board power; request-level energy attribution-এর জন্য idle baseline, repeated workload, stable sampling এবং একই run ID-তে matched timing দরকার।
- এই script-এর ফলাফল simulator-এর ছয়টি GPU-কে calibrate করে না। কেবল যে বাস্তব GPU-তে পরীক্ষা হয়েছে তার জন্য local validation evidence দেয়।
- API endpoint remote হলে local `nvidia-smi` অন্য GPU মাপতে পারে; server এবং sampler একই host-এ রাখুন।
- AMD ROCm-এর জন্য এই NVIDIA `nvidia-smi` sampler ব্যবহারযোগ্য নয়।
