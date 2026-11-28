# PACE-GPU — Supervisor Viva & Research Defence (বাংলা)

**সতর্কতা:** এখানে PACE-GPU-এর ফলাফল *Synthetic Modelled Experiment* হিসেবে ব্যাখ্যা করা হয়েছে; বাস্তব ডেটা সেন্টারের পরিমাপ বা পূর্ণ PRISMA পর্যালোচনার ফল নয়।

### Q1. গবেষণার মূল সমস্যা কী?
সার্ভারে চলমান AI inference-কে কম Carbon-Intensity ও উপযুক্ত GPU-তে রাউটিং করলে কার্বন কমতে পারে; কিন্তু Routing, Deferral, Queue ও Batching-এর কারণে latency এবং availability ঝুঁকি বাড়তে পারে। Latency বজায় রেখে carbon reduction-এর সীমা শনাক্ত করাই মূল উদ্দেশ্য।

### Q2. Training নয়, Inference কেন?
Inference প্রোডাকশনে ঘন ঘন আসে এবং ব্যবহারকারীর প্রতিক্রিয়াকে সরাসরি প্রভাবিত করে। Training ও Inference দুটিই শক্তি খরচ করে; শুধুমাত্র Training ব্যয়বহুল বলা বৈজ্ঞানিকভাবে ভুল।

### Q3. কেন Systematic Literature Review?
বিভিন্ন গবেষণায় Carbon, Energy, GPU Type ও Latency ভিন্নভাবে মাপা হয়। পূর্বনির্ধারিত Search/Screening/Extraction নিয়ম ছাড়া কার্যকারিতা তুলনা পক্ষপাতপূর্ণ হতে পারে।

### Q4. ৪৬ Record ও ২১ Study যাচাই হয়েছে?
না। প্রকৃত Search Export, DOI-level Dedup Log, Screening Reason ও Full Text নেই। ৪৬টি slot শুধুই দাবিকৃত সংখ্যা ও ৩৬টি Reference শুধুই Draft Candidate Register। `PRISMA_AUDIT_GATE.json`-এ publication BLOCKED।

### Q5. GPU নাম উল্লেখ করেছেন—সব কটির বাস্তব মাপ আছে?
না। T4/L4/A100/H100/B200/MI300X ছয়টি *device category* নিয়ে কৃত্রিম কর্মদক্ষতা/Power Profile বানানো হয়েছে। এগুলোকে Vendor Specification বা Live Benchmark বলা যাবে না।

### Q6. বাস্তব ওপেন-সোর্স উৎস কী কী?
Azure LLM Request Trace—Arrival ও Token Count; UK Carbon Intensity—Grid average/forecast; Open-Telco—H100-এর মাপা Energy Summary; ML.ENERGY v3—গেটেড H100/B200 Run; Lead Green—Secondary Energy Index। একটিও স্বয়ংক্রিয়ভাবে সব ছয় GPU-এর Matched Inference Energy/Latency দেয় না।

### Q7. বাস্তব ও কৃত্রিম ডেটা আলাদা করবেন কীভাবে?
মূল Simulation-এ `SYNTHETIC_MODEL_OUTPUT` লেবেল আছে। `data/observed_excerpts`-এ আলাদা Azure ২০-row Sample, `data/real_downloads`-এ Downloaded Real Files ও SHA256 sidecar থাকবে। কোনো ফাইলে মিশ্র উৎস লুকানো নয়।

### Q8. Carbon Emission কীভাবে হিসাব করেছেন?
বিদ্যুৎ ব্যবহার (kWh) × ঐ সময়/অঞ্চলের Carbon Intensity (gCO₂e/kWh) × অনুমিত PUE। Fixed Observation Horizon-এর Idle Power এবং Busy-Idle Delta আলাদাভাবে যোগ করা হয়েছে। Network ও Embodied Carbon-এর হিসাব এই প্রোটোটাইপে নেই।

### Q9. Average বনাম Marginal Carbon Intensity কেন?
Average CI বিদ্যুৎমিশ্রণের গড় নির্গমন দেখায়; Marginal CI অতিরিক্ত বিদ্যুৎচাহিদা মেটাতে কোন উৎপাদন সাড়া দেয়, তার আনুমানিক প্রভাব দেখায়। দুটিকে একই মাপক হিসেবে ব্যবহার করা উচিত নয়। এই Prototype-এ দুটিই Synthetic Signal।

### Q10. p99-এর গুরুত্ব কী?
p99 হলো সবচেয়ে ধীর প্রায় ১% Request-এর সময়ের ৯৯তম Percentile। এটি ব্যবহারকারীর অভিজ্ঞতার Tail-Latency বোঝাতে সহায়ক, তবে শুধু Mean/Median Token Time দিয়ে Request-Level p99 পাওয়া যায় না।

### Q11. TTFT, ITL, E2E-এর পার্থক্য?
TTFT=প্রথম Token আসতে মোট সময়; ITL=Token-to-Token Interval; E2E=Request আসা থেকে সম্পূর্ণ Response শেষ হওয়া। E2E-তে Queue, Network, Prefill, Decode ও Deferral ধরা হয়।

### Q12. Prefill/Decode/Batching/KV বাস্তবে মডেল হয়েছে?
হ্যাঁ, একটি Analytical Queue/Event Proxy হিসেবে। GPU hardware বা vLLM-এর প্রকৃত Kernel/Cache Manager পুনর্গঠন নয়; যাচাইকৃত GPU Timings যুক্ত না করলে Physical p99 দাবি করা যাবে না।

### Q13. কীভাবে Adaptive Margin কাজ করে?
আগের প্রকাশিত Carbon Forecast-এর Error এবং ইতোমধ্যে সম্পন্ন Request-এর SLO Violation Feedback অনুযায়ী Margin বাড়ে/কমে। কোনো Request-এর ভবিষ্যৎ Completion আগে থেকে দেখে Feedback দেওয়া হয়নি।

### Q14. Adaptive Policy কেন সব সময় সেরা নয়?
Margin বেশি থাকলে কম-কার্বন GPU বাদ পড়তে পারে; Predictive Signal ভুল হলে Risk বাড়তে পারে। তাই Carbon Saving ও SLO Violation-কে একসঙ্গে তুলনা করতে হবে; নেতিবাচক ফল লুকানো যাবে না।

### Q15. Offline MILP-কে Optimal বলা যাবে?
শুধু তার **relaxed proxy objective**-এর জন্য, তাও Solver-এর Gap অনুযায়ী। Queue, KV ও প্রতি-Request Deadline সমন্বিত Full System Optimum নয়। Oracle ভবিষ্যৎ জানে; Predictive MILP-ও সব ভবিষ্যৎ Arrival জানে, তাই Online Policy নয়।

### Q16. পাঁচটি Primary Baseline কী কী?
B0 Static, B1 Latency-Aware, B2 Reactive Carbon, B3 Forecast with Fixed Margin, B4 PACE Adaptive Margin। Round-Robin, Performance First, Energy First, Carbon Greedy, Oracle ও Predictive MILP অতিরিক্ত তুলনায় আছে।

### Q17. কী কী গ্রাফ নিশ্চিত করা হয়েছে?
আপনার নির্দেশিত প্রথম ১৬টি (Carbon, Forecast, Power, Utilization, Carbon/ Energy/Latency/ SLO/Margin/Throughput, Forecast Noise, Burstiness, Average/Marginal, Routing, Ablation, Pareto) এবং আরও GPU Assumption + Workload Arrival—মোট ১৮টি PNG ও SVG।

### Q18. ৩০%/৬০% Carbon Saving প্রমাণ করেছেন?
না। কারও প্রকাশিত ফল অন্য Workload ও Baseline-এ প্রাপ্ত; PACE Prototype-এর নিজস্ব Modelled Results দেখুন। কতটা Carbon Saving হয়, তা Simulation Script সত্যিই যা গণনা করেছে, সেটিই রিপোর্ট করুন।

### Q19. Simulation থেকে Confidence Interval কীভাবে দেখালেন?
একই Load-এ একাধিক Seed-এ PACE vs Static Paired Saving বের করে Seed-Level Bootstrap 95% Interval দেওয়া হয়েছে। এটি Synthetic Scenario Variability; বাস্তব জগতের জনসংখ্যাভিত্তিক Confidence Interval নয়।

### Q20. প্রকাশনার আগে কী কী বাকি?
মূল PRISMA Export এবং Full Text Audit; সত্যিকারের Matching AI Model/Precision/Batch-এ GPU Power/Latency Benchmarks; অন্তত একটি বাস্তব GPU Inference Experiment; Physical Telemetry-ভিত্তিক Simulator Calibration; একই Workload-এ SLO-Reliability পুনঃপরীক্ষা; পূর্ণ Data Licensing এবং Bias/Uncertainty Reporting।

## গবেষণা-প্রস্তুতি যাচাই

Supervisor-এর সামনে সর্বপ্রথম `results/pilot/research_dashboard.html` ও `results/pilot/RESEARCH_RESULTS_PRELIMINARY.md` খুলবেন। তারপর `literature/audit/PRISMA_AUDIT_GATE.json`, `results/pilot/run_manifest.json` এবং `data/DATASET_PROVENANCE_CATALOG.csv` দেখাবেন। বৈজ্ঞানিকভাবে অসম্পূর্ণ ধাপ স্পষ্টভাবে স্বীকার করুন।
