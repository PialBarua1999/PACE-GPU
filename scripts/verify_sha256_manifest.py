"""Verify SHA256SUMS.txt from the repository root; exits nonzero on mismatch."""
from pathlib import Path
import hashlib
import sys


def main() -> int:
    root=Path(__file__).resolve().parents[1]
    manifest=root/'SHA256SUMS.txt'
    if not manifest.is_file():
        print('ERROR: SHA256SUMS.txt is missing')
        return 2
    checked=0
    failures=[]
    for line_no,line in enumerate(manifest.read_text(encoding='utf-8').splitlines(),1):
        if not line.strip():
            continue
        try:
            expected,relative=line.split('  ',1)
        except ValueError:
            failures.append((line_no,'MALFORMED_LINE'))
            continue
        path=root/relative
        if not path.is_file():
            failures.append((line_no,f'MISSING:{relative}'))
            continue
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        checked+=1
        if actual.lower()!=expected.lower():
            failures.append((line_no,f'HASH_MISMATCH:{relative}'))
    if failures:
        print(f'FAILED: {len(failures)} issue(s), {checked} file(s) checked')
        for _,message in failures:
            print(message)
        return 1
    print(f'OK: {checked} file(s) verified against SHA256SUMS.txt')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
