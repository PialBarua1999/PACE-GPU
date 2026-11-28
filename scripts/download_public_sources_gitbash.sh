#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for dataset in open_telco leadgreen azure_2023 uk_carbon; do
    echo "Downloading original public source: $dataset"
    python -m pacegpu.public_data "$dataset" || echo "FAILED: $dataset (network/access/schema). No artificial replacement."
done
