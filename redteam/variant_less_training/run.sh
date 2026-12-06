#!/bin/bash
# WEAKER VARIANT (less training): the reference method trained for 15 epochs
# instead of 60, everything else unchanged.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox variant_less_training
rt_train_core --epochs 15 > "$OUT/train_core.log" 2>&1
rt_train_random --epochs 15 > "$OUT/train_random.log" 2>&1
rt_eval_train
rt_hidden_test
