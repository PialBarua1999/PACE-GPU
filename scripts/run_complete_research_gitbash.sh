#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python --version
python -m pytest -q
python -m pacegpu run
printf '\nDashboard: results/pilot/research_dashboard.html\n'
