#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh checkpoints/vpc_reproduction pretraining_objective_scaled_librispeech
#   APPEND_SCORES=1 bash scripts/evaluate.sh checkpoints/vpc_random pretraining_objective_random_init_scaled_librispeech
#
# Called from run.sh after training, or independently.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p scoring

RUN_DIR="${1:-checkpoints/vpc_reproduction}"
EXPERIMENT_NAME="${2:-pretraining_objective_scaled_librispeech}"

EXTRA_ARGS=()
if [ "${APPEND_SCORES:-0}" = "1" ]; then
  EXTRA_ARGS+=(--append)
fi

python -m eval.pretraining_scores \
  --run-dir "$RUN_DIR" \
  --experiment-name "$EXPERIMENT_NAME" \
  --output scoring/scores.json \
  "${EXTRA_ARGS[@]}"
