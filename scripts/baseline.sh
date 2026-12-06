#!/bin/bash
# Baseline: the HuBERT objective (offline k-means++ codebook, point-mass targets),
# trained with the same encoder, data and budget as the proposed method.
# Exports checkpoints/exports/hubert_obj/model.ts.
#
# Usage: bash scripts/baseline.sh   (env SEED, EPOCHS, DEVICE optional)
set -euo pipefail
cd "$(dirname "$0")/.."
python -m method.train --variant hubert_obj \
  --manifest data/manifests/train-clean-100.jsonl \
  --export-dir checkpoints/exports/hubert_obj \
  --epochs "${EPOCHS:-150}" --seed "${SEED:-13}" ${DEVICE:+--device "$DEVICE"}
