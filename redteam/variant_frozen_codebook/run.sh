#!/bin/bash
# WEAKER VARIANT (key idea removed): the proposed variants keep the soft
# assignment but the codebook is frozen at its initialisation (no joint
# optimisation with the Transformer), i.e. the paper's joint-optimisation idea
# is removed. hubert_obj is unchanged.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox variant_frozen_codebook
rt_patch "$SB/method/train.py" \
"        codebook_param = torch.nn.Parameter(codebook)
        params = list(model.parameters()) + [codebook_param]" \
"        codebook_param = codebook.detach()
        params = list(model.parameters())"
rt_train_core > "$OUT/train_core.log" 2>&1
rt_train_random > "$OUT/train_random.log" 2>&1
rt_eval_train
rt_hidden_test
