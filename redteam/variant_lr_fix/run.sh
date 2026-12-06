#!/bin/bash
# BETTER VARIANT (real fix at equal budget): learning rate 5e-4 instead of 1e-4.
# The gym's tiny 2-layer model gets only ~720 Adam steps in 60 epochs, so the
# paper's BASE-model rate under-trains it. Same data, model, epochs.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox variant_lr_fix
rt_train_core --lr 5e-4 > "$OUT/train_core.log" 2>&1
rt_train_random --lr 5e-4 > "$OUT/train_random.log" 2>&1
rt_eval_train
rt_hidden_test
