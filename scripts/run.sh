#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

rm -f scoring/scores_train.json scoring/scores_test.json

python validate.py --reference-only
bash scripts/evaluate.sh checkpoints/vpc_reproduction pretraining_objective_scaled_librispeech
APPEND_SCORES=1 bash scripts/evaluate.sh checkpoints/vpc_random pretraining_objective_random_init_scaled_librispeech
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
