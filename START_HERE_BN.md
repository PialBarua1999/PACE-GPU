# PACE-GPU v0.5.0 — বাংলা দ্রুত ব্যবহার নির্দেশিকা

**অবস্থা:** গবেষণা-ভিত্তিক একটি চলমান Simulation Prototype প্রস্তুত। এখানে ১১টি Scheduling Policy ও ১৮টি গবেষণা-গ্রাফ আছে। **এগুলো প্রকৃত ছয়টি GPU-তে পরীক্ষিত ফল নয়।** PRISMA-এর ৪৬/২১ সংখ্যাও মূল Search Log ছাড়া প্রমাণিত নয়।

## VS Code + Git Bash + Python 3.15.2

ZIP Extract করে ফোল্ডার VS Code-এ খুলুন। Terminal → Select Default Profile → Git Bash করুন। Terminal-এ নিচের কমান্ডগুলো একে একে চালান।

```bash
py -3.15 --version
py -3.15 -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pytest -q
python -m pacegpu run
```

**ফলাফলের প্রধান ফাইল:** `results/pilot/research_dashboard.html`। v0.5.0-এ default main comparison 2,000 request ব্যবহার করে; আরও শক্তিশালী p99 tail characterization-এর জন্য `python -m pacegpu run --requests 10000` চালান। Sensitivity/ablation run-গুলো desktop runtime-এর জন্য প্রতি seed-এ সর্বোচ্চ 150 request ব্যবহার করে—এটি রিপোর্টে আলাদাভাবে উল্লেখ থাকে। VS Code-এর File Explorer থেকে ফাইলটি browser-এ খুলুন। `results/pilot/figures/` ফোল্ডারে ১৮টি PNG এবং ১৮টি SVG আছে। `results/pilot/policy_comparison.csv`-এ সব Policy-এর সংখ্যাগত তুলনা আছে। সব গ্রাফে Synthetic Label রয়েছে। Throughput এখন সফল Request/Token ÷ actual completion window; GPU utilization হলো provisioned device-time-এর মধ্যে busy-time fraction। p99 successful interactive request থেকে গণনা হয় এবং sample count আলাদাভাবে সংরক্ষিত হয়।

## কী সম্পন্ন এবং কী বাকি

**সম্পন্ন (গাণিতিক Model):** Workload Generator, Queue/Batch/Prefill/Decode/KV Proxy, Carbon Forecast, Adaptive Margin, ১১টি Policy, Offline Relaxed MILP, Load/Burst/Forecast/Ablation পরীক্ষা, ১৮ গ্রাফ, Dashboard, Automated Tests এবং Evidence Templates।

**এখনো প্রমাণযোগ্য নয়:** মূল IEEE/Database Search Export ছাড়া PRISMA ৪৬/২১ দাবি; এক মডেল/Precision/Batch দিয়ে বাস্তবে T4/L4/A100/H100/B200/MI300X-এর শক্তি ও Latency; Physical Request-Level p99 SLO Guarantee; নির্ভরযোগ্য বাস্তব ডেটা সেন্টারের Carbon Saving।

## বিনামূল্যের বাস্তব ডেটা সংগ্রহের কমান্ড

```bash
python -m pacegpu.public_data open_telco
python -m pacegpu.public_data leadgreen
python -m pacegpu.public_data azure_2023
python -m pacegpu.public_data uk_carbon
```

এগুলো **নেটওয়ার্ক-সংযুক্ত আপনার কম্পিউটারে** ফাইল ডাউনলোডের চেষ্টা করবে। ব্যর্থ হলে কোনো মিথ্যা ডেটা বানাবে না। প্রতিটি সফল ফাইলের পাশে `.provenance.json` ও SHA256 থাকবে। ML.ENERGY v3 একটি আলাদা Gated Hugging Face Dataset—নিজের Account/Access লাগবে।

## সুপারভাইজারের জন্য সবচেয়ে জরুরি তিনটি ফাইল

- `results/pilot/RESEARCH_RESULTS_PRELIMINARY.md` — সংখ্যাগত Modelled Results
- `literature/audit/PRISMA_AUDIT_GATE.json` — কোন Evidence এখনো যাচাই হয়নি
- `docs/SUPERVISOR_QA_BN.md` — ২০টি প্রশ্ন ও উত্তরের প্রস্তুতি

**দয়া করে Synthetic Figure-এর Carbon Reduction-কে বাস্তব GPU Carbon Reduction হিসেবে প্রকাশ করবেন না।** আপনার Proposal-এ যদি বাস্তব GPU পরীক্ষা আবশ্যক থাকে, অন্তত একটি GPU-তে বাস্তব Inference Driver চালিয়ে Power ও Latency মেপে Calibration Validate করতে হবে।

## ঐচ্ছিক: বাস্তব Azure Request Pattern দিয়ে Replay

```bash
python -m pacegpu run --azure-trace data/observed_excerpts/azure_2023_first20.csv
```

এই মোডে Azure-এর Input/Output Token এবং Relative Arrival Pattern নেওয়া হয়, কিন্তু পরীক্ষার সময়সীমায় পুনর্বিন্যাস (rescale) করা হয়। প্রকৃত Azure সাইটের কার্বন বা Power মাপা হয় না। যুক্তরাজ্যের National Carbon JSON ব্যবহার করলেও দুটি Virtual Region-এ একই National Signal লাগানো হয়; প্রকৃত Geographic Carbon Routing প্রমাণ করা হয় না।

## v0.5.0-এ সংশোধিত বিষয়

- Throughput nominal horizon নয়, actual workload completion window দিয়ে গণনা।
- GPU utilization active-device fraction নয়; aggregate GPU busy-seconds / provisioned device-seconds।
- Failure outcome request ID ও seed দিয়ে নির্ধারিত; সব Policy-তে paired failure outcomes।
- Temporal deferral current forecast slot-এর সঙ্গে next forecast slot তুলনা করে।
- UK carbon forecast অনুপস্থিত থাকলে actual CI-কে forecast হিসেবে কপি করা হয় না; parser fail-closed।
- প্রতিটি run-এ external input provenance overwrite হয়; stale metadata থাকে না।
- MILP solver status, gap এবং aggregate capacity feasibility যাচাই হয়; এটি এখনও offline relaxed assignment, hard p99 scheduler নয়।
- `gpu_resource_summary.csv` per-policy/per-GPU busy time, utilization এবং energy boundary দেখায়।
- `SHA256SUMS.txt` প্রতিটি run শেষে পুনর্নির্মিত হয়।

## GitHub Release ZIP তৈরি ও Integrity যাচাই

আপনি নতুন `run` সম্পন্ন করার পর Root Folder-এ নিচের কমান্ডগুলো চালাবেন:

```bash
python scripts/verify_release.py
python scripts/verify_sha256_manifest.py
python scripts/package_verified_release.py
```

`run` কমান্ড বর্তমান File Hash অনুযায়ী Manifest পুনর্নির্মাণ করে। `README.md` বা Documentation পরে পরিবর্তন করলে `package_verified_release.py` আবার চালাতে হবে; এটি ZIP বানানোর আগে Manifest আপডেট করে এবং ZIP-এর ভেতরের সব SHA-256 যাচাই করে। ZIP **Project Root-এর বাইরে** তৈরি হয় এবং `*.zip.sha256` সংরক্ষিত হয়। এটি Python/Windows 3.15.2 Compatibility বা বাস্তব GPU Validation প্রমাণ করে না।
