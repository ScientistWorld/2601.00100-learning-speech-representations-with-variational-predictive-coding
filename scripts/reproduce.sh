#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and calls scripts/method.sh,
# which trains the HuBERT-style baseline variant and the Masked-VPC variants,
# then calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is the repository root
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd "$(dirname "$0")/.."

EPOCHS="${EPOCHS:-60}" \
OUTPUT_DIR=checkpoints/vpc_reproduction \
EXPERIMENT_NAME=pretraining_objective_scaled_librispeech \
CODEBOOK_INIT=kmeans++ \
VARIANTS="${VARIANTS:-hubert_obj masked_vpc_gumbel masked_vpc_marginal}" \
bash scripts/method.sh

EPOCHS="${EPOCHS:-60}" \
OUTPUT_DIR=checkpoints/vpc_random \
EXPERIMENT_NAME=pretraining_objective_random_init_scaled_librispeech \
CODEBOOK_INIT=random \
VARIANTS="${RANDOM_VARIANTS:-masked_vpc_gumbel masked_vpc_marginal}" \
APPEND_SCORES=1 \
bash scripts/method.sh
