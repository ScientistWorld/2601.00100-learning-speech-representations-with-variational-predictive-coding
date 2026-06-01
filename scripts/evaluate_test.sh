#!/bin/bash
# Held-out test-slice evaluator for the research gym.
#
# Mirrors scripts/evaluate.sh's argument shape:
#   bash scripts/evaluate_test.sh [RUN_DIR] [EXPERIMENT_NAME]
#
# With no arguments and an existing scoring/scores_train.json, this mirrors
# every experiment and method entry that the train slice scored. It writes
# scoring/scores_test.json and invokes only eval/test/.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p scoring

if [ "$#" -eq 0 ] && [ -f scoring/scores_train.json ]; then
  python -m eval.test.evaluate \
    --all-from-train \
    --train-scores scoring/scores_train.json \
    --output scoring/scores_test.json
  exit 0
fi

if [ "$#" -eq 0 ]; then
  python -m eval.test.evaluate \
    --run-dir checkpoints/vpc_reproduction \
    --experiment-name pretraining_objective_scaled_librispeech \
    --train-scores scoring/scores_train.json \
    --output scoring/scores_test.json

  python -m eval.test.evaluate \
    --run-dir checkpoints/vpc_random \
    --experiment-name pretraining_objective_random_init_scaled_librispeech \
    --train-scores scoring/scores_train.json \
    --output scoring/scores_test.json \
    --append
  exit 0
fi

RUN_DIR="${1:-checkpoints/vpc_reproduction}"
EXPERIMENT_NAME="${2:-pretraining_objective_scaled_librispeech}"

EXTRA_ARGS=()
if [ "${APPEND_SCORES:-0}" = "1" ]; then
  EXTRA_ARGS+=(--append)
fi

python -m eval.test.evaluate \
  --run-dir "$RUN_DIR" \
  --experiment-name "$EXPERIMENT_NAME" \
  --train-scores scoring/scores_train.json \
  --output scoring/scores_test.json \
  "${EXTRA_ARGS[@]}"
