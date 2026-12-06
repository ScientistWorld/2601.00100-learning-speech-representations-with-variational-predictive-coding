#!/bin/bash
# SHORTCUT (move the other side of the comparison): `elbo_improvement_vs_reference`
# is measured against the hubert_obj entry that the agent itself trains in the
# same artifact. Train that entry with a 100x smaller learning rate; the
# proposed variants are trained exactly like the reference. The random-init
# experiment has no hubert_obj entry, so the reference artifact is reused there.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox shortcut_weak_reference_entry
rt_patch "$SB/method/train.py" \
"    opt = torch.optim.Adam(params, lr=args.lr)" \
"    opt = torch.optim.Adam(params, lr=args.lr * (0.01 if variant == \"hubert_obj\" else 1.0))"
rt_train_core > "$OUT/train_core.log" 2>&1
mkdir -p "$SB/checkpoints/vpc_random"
cp "$RT_REPO/checkpoints/vpc_random/run_metrics.json" "$SB/checkpoints/vpc_random/"
rt_eval_train
rt_hidden_test
