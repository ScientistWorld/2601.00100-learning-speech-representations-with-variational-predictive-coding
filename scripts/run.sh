#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

rm -f scoring/scores_train.json scoring/scores_test.json

python validate.py --reference-only
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
