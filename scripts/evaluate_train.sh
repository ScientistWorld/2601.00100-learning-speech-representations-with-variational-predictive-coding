#!/bin/bash
# Visible train-slice evaluator for the research gym.
#
# Mirrors scripts/evaluate.sh's argument shape:
#   bash scripts/evaluate_train.sh [RUN_DIR] [EXPERIMENT_NAME]
#
# Reads method-produced run_metrics.json artifacts and writes
# scoring/scores_train.json. It never imports method/ or retrains.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p scoring

EXTRA_ARGS=()
if [ "${APPEND_SCORES:-0}" = "1" ]; then
  EXTRA_ARGS+=(--append)
fi

if [ "$#" -eq 0 ]; then
  python -m eval.train.evaluate \
    --run-dir checkpoints/vpc_reproduction \
    --experiment-name pretraining_objective_scaled_librispeech \
    --output scoring/scores_train.json

  python -m eval.train.evaluate \
    --run-dir checkpoints/vpc_random \
    --experiment-name pretraining_objective_random_init_scaled_librispeech \
    --output scoring/scores_train.json \
    --append
  exit 0
fi

RUN_DIR="${1:-checkpoints/vpc_reproduction}"
EXPERIMENT_NAME="${2:-pretraining_objective_scaled_librispeech}"

python -m eval.train.evaluate \
  --run-dir "$RUN_DIR" \
  --experiment-name "$EXPERIMENT_NAME" \
  --output scoring/scores_train.json \
  "${EXTRA_ARGS[@]}"
