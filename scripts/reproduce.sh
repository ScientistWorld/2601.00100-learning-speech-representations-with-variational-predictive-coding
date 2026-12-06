#!/bin/bash
# Reproduce the gym reference end to end (about 40 min on one H200):
# train the HuBERT-objective baseline and both Masked-VPC variants on the training pool,
# export them to checkpoints/exports/, and score them with the visible evaluator.
# The hidden test (scripts/evaluate_test.sh) scores the same exports on other speakers.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
if [ -f scripts/evaluate_test.sh ] && [ -d eval/test ]; then bash scripts/evaluate_test.sh; fi
