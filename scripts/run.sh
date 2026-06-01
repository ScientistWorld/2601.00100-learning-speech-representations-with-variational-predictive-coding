#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

python validate.py

EPOCHS="${EPOCHS:-60}" \
MAX_UTTS="${MAX_UTTS:-160}" \
MAX_FRAMES="${MAX_FRAMES:-500}" \
bash scripts/reproduce.sh

APPEND_SCORES=1 \
EXPERIMENT_NAME=pretraining_objective_random_init_scaled_librispeech \
CODEBOOK_INIT=random \
VARIANTS="masked_vpc_gumbel masked_vpc_marginal" \
OUTPUT_DIR=checkpoints/vpc_random \
EPOCHS="${EPOCHS_RANDOM:-60}" \
MAX_UTTS="${MAX_UTTS_RANDOM:-160}" \
MAX_FRAMES="${MAX_FRAMES_RANDOM:-500}" \
bash scripts/method.sh

python validate.py --compare
