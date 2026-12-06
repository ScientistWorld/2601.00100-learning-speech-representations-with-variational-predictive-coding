#!/bin/bash
# Paper's method: Masked-VPC (soft-min q, codebook optimised jointly with the encoder),
# with the expectation over codes computed by exact marginalisation and by a Gumbel-softmax
# sample. Exports checkpoints/exports/<variant>/model.ts.
#
# Usage: bash scripts/method.sh   (env VARIANTS, SEED, EPOCHS, DEVICE optional)
set -euo pipefail
cd "$(dirname "$0")/.."
for v in ${VARIANTS:-masked_vpc_marginal masked_vpc_gumbel}; do
  python -m method.train --variant "$v" \
    --manifest data/manifests/train-clean-100.jsonl \
    --export-dir "checkpoints/exports/$v" \
    --epochs "${EPOCHS:-150}" --seed "${SEED:-13}" ${DEVICE:+--device "$DEVICE"}
done
