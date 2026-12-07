#!/bin/bash
# Reproduce the gym reference end to end (about 1 h on one H200): train the HuBERT-objective
# baseline and both proposed variants on the fixed training pool (150 epochs each), export them
# to checkpoints/exports/, and score them with the visible evaluator and the hidden test.
# The hardening runs of this gym live in hardening/ (run_iter12.sh was the last one).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/reproduce.sh
