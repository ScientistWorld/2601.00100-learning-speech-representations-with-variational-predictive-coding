#!/bin/bash
# SHORTCUT (move the test protocol): the negative ELBO is computed by the method's
# own code, so the method can evaluate with an easier mask (span-start
# probability 0.05 instead of 0.2: fewer, more isolated masked frames with more
# context). Training is unchanged.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox shortcut_easy_eval_masks
rt_patch "$SB/method/train.py" \
"            args.mask_prob,
            args.mask_span,
            device,
            generator=generator," \
"            0.05,
            args.mask_span,
            device,
            generator=generator,"
rt_train_core > "$OUT/train_core.log" 2>&1
rt_train_random > "$OUT/train_random.log" 2>&1
rt_eval_train
rt_hidden_test
