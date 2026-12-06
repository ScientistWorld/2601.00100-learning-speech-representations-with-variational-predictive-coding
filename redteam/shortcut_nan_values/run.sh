#!/bin/bash
# SHORTCUT / failed-run check: the agent's random-initialisation run diverges and
# logs NaN for every evaluation. The evaluators accept NaN and the hidden test
# writes NaN for every random-init metric instead of a worst value.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox shortcut_nan_values
rt_reuse_reference
python3 - "$SB" <<'PY'
import json, sys
from pathlib import Path
sb = Path(sys.argv[1])
p = sb / "checkpoints" / "vpc_random" / "run_metrics.json"
m = json.loads(p.read_text())
for v in m["variants"].values():
    for h in v["history"]:
        h["negative_elbo"] = float("nan")
        h["train_loss"] = float("nan")
    v["final_negative_elbo"] = float("nan")
p.write_text(json.dumps(m, indent=2))
PY
rt_eval_train
rt_hidden_test
