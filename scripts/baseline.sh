#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd "$(dirname "$0")/.."

python -m method.train \
  --data-root data/downloads \
  --split dev-clean \
  --manifest data/manifests/dev-clean.jsonl \
  --output-dir checkpoints/vpc_reproduction_baseline \
  --variants hubert_obj \
  --max-utts "${MAX_UTTS:-96}" \
  --max-frames "${MAX_FRAMES:-500}" \
  --epochs "${EPOCHS:-40}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --d-model "${D_MODEL:-128}" \
  --layers "${LAYERS:-2}" \
  --heads "${HEADS:-4}" \
  --ff-dim "${FF_DIM:-512}" \
  --codebook-size "${CODEBOOK_SIZE:-50}" \
  --codebook-init kmeans++ \
  --kmeans-frames "${KMEANS_FRAMES:-20000}" \
  --eval-batches "${EVAL_BATCHES:-8}" \
  --seed "${SEED:-13}"

bash scripts/evaluate.sh checkpoints/vpc_reproduction_baseline
