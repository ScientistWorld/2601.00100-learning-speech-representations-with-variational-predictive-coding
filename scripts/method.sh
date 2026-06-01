#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd "$(dirname "$0")/.."

python -m method.train \
  --data-root data/downloads \
  --split dev-clean \
  --manifest data/manifests/dev-clean.jsonl \
  --output-dir "${OUTPUT_DIR:-checkpoints/vpc_reproduction}" \
  --variants ${VARIANTS:-hubert_obj masked_vpc_gumbel masked_vpc_marginal} \
  --max-utts "${MAX_UTTS:-96}" \
  --max-frames "${MAX_FRAMES:-500}" \
  --epochs "${EPOCHS:-40}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --d-model "${D_MODEL:-128}" \
  --layers "${LAYERS:-2}" \
  --heads "${HEADS:-4}" \
  --ff-dim "${FF_DIM:-512}" \
  --codebook-size "${CODEBOOK_SIZE:-50}" \
  --codebook-init "${CODEBOOK_INIT:-kmeans++}" \
  --kmeans-frames "${KMEANS_FRAMES:-20000}" \
  --eval-batches "${EVAL_BATCHES:-8}" \
  --seed "${SEED:-13}"

bash scripts/evaluate.sh "${OUTPUT_DIR:-checkpoints/vpc_reproduction}" "${EXPERIMENT_NAME:-pretraining_objective_scaled_librispeech}"
