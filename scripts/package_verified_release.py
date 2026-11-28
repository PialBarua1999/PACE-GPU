"""Build a flat-root GitHub-ready release with verified SHA-256 manifest.

Usage from project root:
    python scripts/package_verified_release.py
    python scripts/package_verified_release.py --output ../my_release.zip

Never packages raw/gated downloads, virtual environments, caches or credentials.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_FOLDERS = {'.git', '.venv', '__pycache__', '.pytest_cache', '.mypy_cache',
                    '.ruff_cache', 'build', 'dist', 'real_downloads'}
REQUIRED = ('pyproject.toml', 'README.md', 'START_HERE_BN.md',
            'pacegpu/__main__.py', 'pacegpu/simulator.py',
            'scripts/verify_release.py', 'results/pilot/research_dashboard.html',
            'results/pilot/policy_comparison.csv', 'SHA256SUMS.txt')


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def release_members() -> list[Path]:
    paths=[]
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file():
            continue
        rel=path.relative_to(ROOT)
        if any(p in EXCLUDED_FOLDERS or p.endswith('.egg-info') for p in rel.parts):
            continue
        if path.name in ('.env',) or path.suffix in ('.log', '.token', '.pyc'):
            continue
        paths.append(rel)
    return paths


def build(output: Path) -> dict:
    sys.path.insert(0, str(ROOT))
    from pacegpu.evidence import write_sha256_manifest
    write_sha256_manifest(ROOT)
    members=release_members()
    missing=[name for name in REQUIRED if Path(name) not in members]
    if missing:
        raise ValueError(f'Required files missing: {missing}')
    source_manifest={}
    for line in (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        expected, relative=line.split('  ',1)
        if relative in source_manifest:
            raise ValueError('Duplicate SHA256 entry: '+relative)
        source_manifest[relative]=expected
    missing_manifest=[x.as_posix() for x in members if x.name!='SHA256SUMS.txt' and x.as_posix() not in source_manifest]
    if missing_manifest:
        raise ValueError('Unhashed release files: '+repr(missing_manifest[:10]))
    for name, expected in source_manifest.items():
        source=ROOT/name
        if not source.is_file() or file_hash(source)!=expected:
            raise ValueError(f'Local checksum mismatch: {name}')
    output=output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError('Output ZIP must be OUTSIDE repository root')
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
        for rel in members:
            archive.write(ROOT/rel,arcname=rel.as_posix())
    # Validate compressed archive bytes and all included manifest entries again.
    with zipfile.ZipFile(output) as archive:
        bad=archive.testzip()
        if bad is not None:
            raise ValueError('Corrupt ZIP member: '+bad)
        names=set(archive.namelist())
        if any(str(x).replace('\\','/') not in names for x in REQUIRED):
            raise ValueError('Flat-root release missing a required path')
        for name,expected in source_manifest.items():
            if name not in names or hashlib.sha256(archive.read(name)).hexdigest()!=expected:
                raise ValueError('ZIP manifest checksum mismatch: '+name)
        if names != {x.as_posix() for x in members}:
            raise ValueError('ZIP member inventory mismatch')
    zip_hash=file_hash(output)
    sidecar=output.with_suffix(output.suffix+'.sha256')
    sidecar.write_text(f'{zip_hash}  {output.name}\n',encoding='utf-8')
    return {'status':'PASS','archive':str(output),'archive_size_bytes':output.stat().st_size,
            'zip_sha256':zip_hash,'members':len(members),'manifest_entries':len(source_manifest),
            'flat_root':True,'archive_integrity':'PASS','internal_hash_verification':'PASS',
            'note':'The release is a synthetic research prototype, not real-GPU or PRISMA validation.'}


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT.parent/'PACE_GPU_v0.5.0_SCIENTIFIC_VALIDATION_VERIFIED_GITHUB_READY.zip')
    args=parser.parse_args()
    print(json.dumps(build(args.output),indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
