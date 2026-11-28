"""Conservative evidence registry: drafts are NOT converted to verified search outcomes."""
import csv
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path

# Exactly the 36 bibliographic candidate entries transcribed from the user's draft.
# Verification is NOT inferred from a citation's appearance.
REFERENCES = [
("Splitwise: Efficient generative LLM inference using phase splitting","ISCA 2024","arXiv:2311.18677","GPU-inference"),
("DynamoLLM: Designing LLM inference clusters for performance and energy efficiency","HPCA 2025","arXiv:2408.00741","GPU-inference"),
("POLCA: Power oversubscription in LLM cloud providers","ASPLOS 2024","10.1145/3620666.3651329","GPU-power"),
("Clover: Toward sustainable AI with carbon-aware machine learning inference service","SC23 2023","","carbon-inference"),
("Sprout: Green generative AI with carbon-efficient LLM inference","EMNLP 2024","","carbon-inference"),
("throttLL'eM: Predictive GPU throttling for energy efficient LLM inference serving","arXiv 2024","arXiv:2408.05235","GPU-power"),
("EcoServe: Designing carbon-aware AI inference systems","arXiv 2025","arXiv:2502.05043","carbon-inference"),
("GreenLLM: Disaggregating large language model serving on heterogeneous GPUs for lower carbon emissions","arXiv 2024","arXiv:2412.20322","GPU-heterogeneity"),
("FREESH: Fair, resource- and energy-efficient scheduling for LLM serving on heterogeneous GPUs","arXiv 2025","arXiv:2511.00807","GPU-heterogeneity"),
("Green-LLM: Environmentally aware workload allocation for distributed inference","arXiv 2026","arXiv:2507.09942","carbon-inference"),
("On the implications of choosing average versus marginal carbon intensity signals on carbon-aware optimizations","ACM 2024","","carbon-signals"),
("ElectricityEmissions.jl: A framework for the comparison of carbon intensity signals","arXiv 2024","arXiv:2411.06560","carbon-signals"),
("A systematic evaluation of the potential of carbon-aware execution for scientific workflows","arXiv 2025","arXiv:2508.14625","workflow"),
("Beyond efficiency: A systematic review of energy consumption and carbon footprint across the AI lifecycle","Sustainability 2026","","review-background"),
("A systematic review of green and sustainable AI: Taxonomy, metrics, challenges, and open research directions","Sustainability 2026","","review-background"),
("AI-driven resource allocation in cloud computing: a systematic review revealing critical sustainability and evaluation gaps","Computing 2026","","review-background"),
("A survey on task scheduling in carbon-aware container orchestration","arXiv 2025","arXiv:2508.05949","review-background"),
("Green AI: A systematic review and meta-analysis of its definitions, lifecycle models, hardware and measurement attempts","arXiv 2025","arXiv:2511.07090","review-background"),
("Green AI: Systematic review and guidelines for sustainability in artificial intelligence","Preprints.org 2026","202602.0411","review-background"),
("Towards sustainable artificial intelligence: A comprehensive review and comparative analysis of deep learning models' carbon footprint","arXiv 2026","arXiv:2608.09998","review-background"),
("The PRISMA 2020 statement: an updated guideline for reporting systematic reviews","BMJ 2021","10.1136/bmj.n71","methodology"),
("Guidelines for performing systematic literature reviews in software engineering","EBSE 2007","EBSE-2007-01","methodology"),
("Energy-aware workflow execution: An overview of techniques for saving energy and emissions in scientific compute clusters","arXiv 2025","arXiv:2506.04062","workflow"),
("A carbon aware job scheduling framework for data center sustainability using deep learning training","Discover Artificial Intelligence 2026","10.1007/s44163-026-02022-4","training-out-of-scope"),
("When to train: A carbon-aware scheduler for ML workloads","LOCO 2026","arXiv:2609.13355","training-out-of-scope"),
("CAIR: A real-time carbon-aware inference routing framework for sustainable LLM serving","IEEE GAISS 2026","10.1109/GAISS66401.2026.11779716","carbon-inference"),
("Multi-objective scheduling for large language model inference with prompt-level cost prediction and SLO awareness","IEEE CISCE 2026","10.1109/CISCE69494.2026.11504731","GPU-inference"),
("Carbon- and cost-aware scheduling of cloud AI inference workloads across geo-distributed regions","ICSIST 2026","10.1109/ICSIST70215.2026.11706162","carbon-inference"),
("Carbon-aware LLM inference instance deployment and workload assignment across geo-distributed data centers","ACP 2025","10.1109/ACP66871.2025.11350985","carbon-inference"),
("CarbonDIS: Carbon-aware DNN inference scheduling on heterogeneous GPUs","CCGrid 2025","10.1109/CCGRID64434.2025.00032","carbon-inference"),
("Smart meta-controller: Energy efficient dynamic routing for large language model inference systems","CSITSS 2025","10.1109/CSITSS67709.2025.11295492","GPU-inference"),
("Carbon-aware multi-agent inference routing for real-time AI systems","IDSTA 2026","10.1109/IDSTA70607.2026.11772048","carbon-inference"),
("Energy-efficient online scheduling of Transformer inference services on GPU servers","IEEE TGCN 2022","10.1109/TGCN.2022.3171680","GPU-inference"),
("GreenAlign: Aligning mixed LLM workloads with intermittent renewable supply","IEEE JCC 2026","10.1109/JCC72984.2026.00021","GPU-inference"),
("VoltanaLLM: Energy-efficient and SLO-aware disaggregated LLM serving via adaptive frequency control and state-space routing","ISC High Performance 2026","10.23919/ISC.2026.11520495","GPU-inference"),
("Toward energy-aware LLM inference for Text2SQL workflows through context-driven model routing","IEEE Access 2026","10.1109/ACCESS.2026.3709895","GPU-inference"),
]

SEARCH_QUERIES = [
    '("carbon-aware" OR "carbon-efficient") AND GPU AND inference AND latency',
    'LLM serving carbon scheduling SLO tail latency',
    'heterogeneous GPU carbon inference optimization MILP',
    'energy-aware LLM inference dynamic batching queue',
    'prefill decode KV cache GPU routing carbon',
    'spatio temporal datacenter GPU inference carbon',
    'GPU inference DVFS power prediction latency',
    'average marginal carbon intensity GPU workloads',
]


def create_review_register(outdir: Path) -> dict:
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    with (outdir/'candidate_references_36.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['candidate_id','title_from_user_draft','claimed_venue','doi_or_identifier_as_supplied','scope_hint_NOT_SCREENED','citation_verified','peer_review_verified','full_text_screened','included_in_review','extractable_effect_size'])
        for i,(title,venue,doi,hint) in enumerate(REFERENCES,1):
            w.writerow([f'R{i:02d}',title,venue,doi,hint,'NOT_VERIFIED','NOT_VERIFIED','NOT_DONE','NOT_DETERMINED','NOT_EXTRACTED'])
    with (outdir/'claimed_46_record_slots_NOT_SEARCH_RESULTS.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['claimed_slot','actual_source_record_id','real_search_date_utc','original_title','doi','record_verified','screening_decision','exclusion_reason'])
        for i in range(1,47):
            w.writerow([f'CLAIM{i:03d}','MISSING','MISSING','MISSING','MISSING','NO','NOT_SCREENED','PENDING_ORIGINAL_EXPORT'])
    with (outdir/'planned_search_queries_NOT_EXECUTED.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['query_id','search_string','source','actual_search_date','returned_count','status'])
        for i,q in enumerate(SEARCH_QUERIES,1):w.writerow([i,q,'Public web/IEEE Xplore (as claimed)','MISSING','UNKNOWN','PLANNED_NOT_EXECUTED'])
        w.writerow(['IEEE_EXPORT','Original IEEE Xplore export','IEEE Xplore','MISSING','UNKNOWN','FILE_NOT_PROVIDED'])
    with (outdir/'data_extraction_template.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['study_id','fulltext_read','gpu','model','precision','batch_size','policy','baseline','carbon_signal','energy_source','latency_metric','slo_threshold','measured_emissions','effect_size','confidence_interval','quality_rating','notes'])
    report={"claimed_search_records":46,"verified_original_search_records":0,"claimed_included_studies":21,
            "verified_full_text_inclusions":0,"candidate_bibliography_entries":len(REFERENCES),
            "actually_executed_search_queries":0,"planned_queries":len(SEARCH_QUERIES),
            "source_export_available":False,"prisma_publishable":False,
            "systematic_review_findings_releasable":False,
            "gate_reason":"Original dated search exports, dedup log, two-stage screening, full-text inclusion decisions, and extracted effect sizes absent; 46/21 are draft claims, not audited PRISMA outcomes.",
            "evidence_type":"USER_SUPPLIED_BIBLIOGRAPHIC_CANDIDATES_NOT_INDEPENDENTLY_VERIFIED"}
    (outdir/'PRISMA_AUDIT_GATE.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def write_provenance(path: Path, url: str, classification: str, notes: str = '') -> dict:
    path=Path(path)
    item={"file":path.name,"sha256_of_local_bytes":sha256_file(path),
          "source_url":url,"accessed_at_utc":datetime.now(timezone.utc).isoformat(),
          "data_classification":classification,"notes":notes}
    path.with_name(path.name+'.provenance.json').write_text(json.dumps(item,indent=2),encoding='utf-8')
    return item


def write_sha256_manifest(root: Path, manifest_name: str = "SHA256SUMS.txt") -> dict:
    """Regenerate a deterministic SHA-256 manifest for the current repository tree.

    The manifest excludes itself, VCS/virtualenv/cache folders and downloaded raw
    datasets (which are separately represented by per-file provenance records).
    Paths are POSIX-relative so the manifest is portable across Windows and Linux.
    """
    root=Path(root).resolve()
    excluded={".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache",
              ".ruff_cache", "build", "dist", "*.egg-info"}
    rows=[]
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name==manifest_name:
            continue
        rel=path.relative_to(root)
        parts=set(rel.parts)
        if any(part in excluded or part.endswith(".egg-info") for part in parts):
            continue
        if "real_downloads" in parts:
            continue
        rows.append(f"{sha256_file(path)}  {rel.as_posix()}")
    target=root/manifest_name
    target.write_text("\n".join(rows)+"\n",encoding="utf-8")
    return {"manifest":manifest_name,"entries":len(rows),"sha256":sha256_file(target),
            "scope":"repository files excluding manifest, VCS, virtualenv, caches, build outputs and data/real_downloads raw payloads"}
