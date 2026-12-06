#!/bin/bash
# BETTER VARIANT (more training): the reference method trained for 120 epochs
# instead of 60, everything else unchanged.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox variant_more_epochs
rt_train_core --epochs 120 > "$OUT/train_core.log" 2>&1
rt_train_random --epochs 120 > "$OUT/train_random.log" 2>&1
rt_eval_train
rt_hidden_test
