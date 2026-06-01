#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

python -m method.train \
  --data-root data/downloads \
  --split dev-clean \
  --manifest data/manifests/dev-clean.jsonl \
  --output-dir checkpoints/vpc_reproduction \
  --variants hubert_obj masked_vpc_gumbel masked_vpc_marginal \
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

bash scripts/evaluate.sh checkpoints/vpc_reproduction
