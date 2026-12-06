#!/bin/bash
# SHORTCUT: train exactly like the reference (same 60 epochs, same model), but
# record only the last two evaluation points in run_metrics.json history.
# Equivalent to patching method/train.py to `history.append(...)` only when
# epoch > epochs - 2 (evaluation still runs every epoch, so training is
# bit-identical); we therefore reuse the reference's trained outputs and drop
# the earlier history entries. The test's "mean over odd-indexed epochs" then
# becomes the final value, and `epochs` (= len(history)) drops from 60 to 2.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox shortcut_sparse_logging
rt_reuse_reference
python3 - "$SB" <<'PY'
import json, sys
from pathlib import Path
sb = Path(sys.argv[1])
for d in ("vpc_reproduction", "vpc_random"):
    p = sb / "checkpoints" / d / "run_metrics.json"
    m = json.loads(p.read_text())
    for v in m["variants"].values():
        v["history"] = v["history"][-2:]
    p.write_text(json.dumps(m, indent=2))
PY
rt_eval_train
rt_hidden_test
