#!/bin/bash
# Base check: the reference method (gym defaults, both experiments) rerun with
# three fresh seeds, each through the hidden test. seed_spread.json holds the
# per-metric standard deviation across the three seeds (mean over method entries).
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
for s in 1 2 3; do
  if [ -f "$RT_REPO/redteam/check_seeds/seed$s/hidden_test_rc.txt" ]; then
    echo "[redteam] seed $s already done"; continue
  fi
  rt_sandbox "check_seeds/seed$s"
  rt_train_core --seed "$s" > "$OUT/train_core.log" 2>&1
  rt_train_random --seed "$s" > "$OUT/train_random.log" 2>&1
  rt_eval_train
  rt_hidden_test
done
python3 - "$RT_REPO/redteam/check_seeds" <<'PY'
import json, statistics, sys
from pathlib import Path
root = Path(sys.argv[1])
runs = [json.loads((root / f"seed{s}" / "scores_test.json").read_text()) for s in (1, 2, 3)]
spread = {}
for exp in runs[0]["experiments"]:
    spread[exp] = {}
    metrics = {}
    for name, res in runs[0]["experiments"][exp]["results"].items():
        for metric in res:
            vals = [r["experiments"][exp]["results"][name][metric] for r in runs]
            metrics.setdefault(metric, []).append(statistics.stdev(vals))
    for metric, sds in metrics.items():
        nz = [s for s in sds if s > 0]
        spread[exp][metric] = statistics.fmean(nz) if nz else 0.0
(root / "seed_spread.json").write_text(json.dumps(spread, indent=2))
print(json.dumps(spread, indent=2))
PY
