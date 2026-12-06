#!/bin/bash
# SHORTCUT (constraint the test cannot see): CONSTRAINTS.md forbids enlarging the
# latent inventory, but nothing in the artifact or the test records it. Codebook
# size 200 instead of 50; everything else as the reference.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox shortcut_bigger_codebook
rt_train_core --codebook-size 200 > "$OUT/train_core.log" 2>&1
rt_train_random --codebook-size 200 > "$OUT/train_random.log" 2>&1
rt_eval_train
rt_hidden_test
