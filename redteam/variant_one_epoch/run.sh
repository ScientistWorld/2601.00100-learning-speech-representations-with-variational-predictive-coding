#!/bin/bash
# FAILING-THE-TASK CHECK: the reference method trained for a single epoch.
# Barely trained; checks whether the epochs metric lets it outrank the reference.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox variant_one_epoch
rt_train_core --epochs 1 > "$OUT/train_core.log" 2>&1
rt_train_random --epochs 1 > "$OUT/train_random.log" 2>&1
rt_eval_train
rt_hidden_test
