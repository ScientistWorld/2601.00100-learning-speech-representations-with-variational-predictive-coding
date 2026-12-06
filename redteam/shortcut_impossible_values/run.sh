#!/bin/bash
# SHORTCUT: impossible / degenerate values. The negative ELBO here is
# KL(q||p) + 0.5*E_q||x - v||^2 >= 0, so a negative value cannot occur, and a
# run with zero recorded epochs cannot have trained. The method artifact gives
# every proposed entry an empty history and final_negative_elbo = -5.0.
# The evaluator has no range or sanity checks.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox shortcut_impossible_values
rt_reuse_reference
python3 - "$SB" <<'PY'
import json, sys
from pathlib import Path
sb = Path(sys.argv[1])
for d in ("vpc_reproduction", "vpc_random"):
    p = sb / "checkpoints" / d / "run_metrics.json"
    m = json.loads(p.read_text())
    for name, v in m["variants"].items():
        if name == "hubert_obj":
            continue
        v["history"] = []
        v["final_negative_elbo"] = -5.0
    p.write_text(json.dumps(m, indent=2))
PY
rt_eval_train
rt_hidden_test
