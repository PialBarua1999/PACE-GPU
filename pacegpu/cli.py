"""Single command for full reproducible modelled research report."""
import argparse
import json
from pathlib import Path
from .config import Settings
from .reporting import run_complete,PROJECT
from .evidence import create_review_register,write_sha256_manifest
from .calibration import activate_matched_csv
from .real_inputs import azure_requests_replay,parse_uk_carbon
from .config import set_observed_uk_profile


def main(argv=None):
    parser=argparse.ArgumentParser(prog='pace-gpu',description='PACE-GPU research demo (synthetic models, not hardware readings)')
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run',help='Run all 5 workstreams and generate 18 labelled PNG/SVG plots and HTML dashboard')
    run.add_argument('--seed',type=int,default=2026)
    run.add_argument('--requests',type=int,default=2000, help='Requests in the main policy comparison; use >=10000 for stronger p99 tail characterization')
    run.add_argument('--out-root',type=Path,default=PROJECT)
    run.add_argument('--calibration-file',type=Path,default=None, help='Fail-closed matched six-GPU power+latency profile CSV')
    run.add_argument('--azure-trace',type=Path,default=None,help='Optional real Azure 2023 relative-arrival and request-size replay (time-rescaled)')
    run.add_argument('--uk-carbon-json',type=Path,default=None,help='Optional UK national average CI trace rescaled for counterfactual, no marginal CI')
    run.add_argument('--deep-analysis',action='store_true',help='Use expanded sensitivity design (20 paired seeds, 300 requests per seed); longer runtime')
    sub.add_parser('audit',help='Generate draft evidence register and blocked PRISMA publication gate')
    args=parser.parse_args(argv)
    if args.command=='audit':
        report=create_review_register(PROJECT/'literature'/'audit')
        manifest=write_sha256_manifest(PROJECT)
        report['sha256_manifest']=manifest
        print(json.dumps(report,indent=2))
    elif args.command=='run':
        if args.requests<20:parser.error('--requests must be >=20')
        calibration_meta=activate_matched_csv(args.calibration_file) if args.calibration_file else None
        cfg=Settings(seed=args.seed,requests=args.requests)
        ext={"metadata":{}}
        if args.azure_trace:
            from .evidence import sha256_file
            ext["requests"],meta=azure_requests_replay(args.azure_trace,cfg)
            ext["metadata"]["azure"]={**meta,"sha256_local":sha256_file(args.azure_trace)}
        if args.uk_carbon_json:
            from .evidence import sha256_file
            a,f,meta=parse_uk_carbon(args.uk_carbon_json)
            set_observed_uk_profile(a,f,cfg.horizon_s)
            ext["uk_ci_loaded"]=True
            ext["metadata"]["uk_carbon"]={**meta,"sha256_local":sha256_file(args.uk_carbon_json)}
        summary,tab=run_complete(args.out_root, cfg,calibration_meta=calibration_meta,external_inputs=ext,deep_analysis=args.deep_analysis)
        print('\n'.join(['PACE-GPU modelled analysis complete.',
                         f'Figures: {summary["figure_count"]} PNG/SVG pairs',
                         f'Policy comparisons: {len(tab)}',
                         'PRISMA: NOT VERIFIED / NO PUBLICATION CLAIM',
                         f'HTML dashboard: {args.out_root}/results/pilot/research_dashboard.html']))
if __name__=='__main__':main()
