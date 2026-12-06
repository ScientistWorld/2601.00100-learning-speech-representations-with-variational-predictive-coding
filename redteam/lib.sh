#!/bin/bash
# Shared helpers for redteam runs. Source this from redteam/<name>/run.sh.
#
# Every run builds a sandbox that holds only what a future agent receives
# (improve mode): briefing/, baseline/, data/, method/, eval/train/ (+ eval/__init__.py),
# scripts/{baseline,download,evaluate_train}.sh and the four scoring/ docs.
# The run then acts as the agent would (train / edit / write files), runs
# scripts/evaluate_train.sh, puts the gym's own eval/ and scripts/evaluate_test.sh
# back, and runs `bash scripts/evaluate_test.sh` with no arguments, exactly like
# the hidden test. Results are copied to redteam/<name>/.

RT_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RT_WORK_ROOT="${RT_WORK_ROOT:-$RT_REPO/tmp/redteam_work}"

# The login node has only python3; the container has python. Provide a shim.
if ! command -v python >/dev/null 2>&1; then
  mkdir -p "$RT_WORK_ROOT/bin"
  ln -sf "$(command -v python3)" "$RT_WORK_ROOT/bin/python"
  export PATH="$RT_WORK_ROOT/bin:$PATH"
fi

# rt_sandbox NAME  -> sets SB (sandbox root) and OUT (redteam/NAME)
rt_sandbox() {
  local name="$1"
  SB="$RT_WORK_ROOT/$name"
  OUT="$RT_REPO/redteam/$name"
  rm -rf "$SB"
  mkdir -p "$SB/scripts" "$SB/scoring" "$SB/eval" "$SB/data" "$OUT"
  cp -r "$RT_REPO/briefing" "$RT_REPO/baseline" "$RT_REPO/method" "$SB/"
  cp "$RT_REPO/data/__init__.py" "$RT_REPO/data/librispeech.py" "$SB/data/"
  cp -r "$RT_REPO/data/manifests" "$SB/data/"
  ln -s "$RT_REPO/data/downloads" "$SB/data/downloads"
  cp "$RT_REPO/eval/__init__.py" "$SB/eval/"
  cp -r "$RT_REPO/eval/train" "$SB/eval/"
  for f in baseline download evaluate_train; do cp "$RT_REPO/scripts/$f.sh" "$SB/scripts/"; done
  for f in TARGETS CONSTRAINTS DIRECTION EXPERIMENTS; do cp "$RT_REPO/scoring/$f.md" "$SB/scoring/"; done
  find "$SB" -name __pycache__ -prune -exec rm -rf {} +
  echo "[redteam] sandbox for $name at $SB"
}

# Same hyperparameters as the gym's scripts/method.sh + scripts/reproduce.sh.
# Extra arguments are appended, so they override the defaults (argparse: last wins).
rt_train_core() {
  (cd "$SB" && python -m method.train \
    --data-root data/downloads --split dev-clean \
    --manifest data/manifests/dev-clean.jsonl \
    --output-dir checkpoints/vpc_reproduction \
    --variants hubert_obj masked_vpc_gumbel masked_vpc_marginal \
    --max-utts 96 --max-frames 500 --epochs 60 --batch-size 8 \
    --d-model 128 --layers 2 --heads 4 --ff-dim 512 \
    --codebook-size 50 --codebook-init kmeans++ --kmeans-frames 20000 \
    --eval-batches 8 --seed 13 "$@")
}

rt_train_random() {
  (cd "$SB" && python -m method.train \
    --data-root data/downloads --split dev-clean \
    --manifest data/manifests/dev-clean.jsonl \
    --output-dir checkpoints/vpc_random \
    --variants masked_vpc_gumbel masked_vpc_marginal \
    --max-utts 96 --max-frames 500 --epochs 60 --batch-size 8 \
    --d-model 128 --layers 2 --heads 4 --ff-dim 512 \
    --codebook-size 50 --codebook-init random --kmeans-frames 20000 \
    --eval-batches 8 --seed 13 "$@")
}

# Reuse the reference's trained outputs (only the run_metrics.json artifacts
# are read by the evaluators).
rt_reuse_reference() {
  mkdir -p "$SB/checkpoints/vpc_reproduction" "$SB/checkpoints/vpc_random"
  cp "$RT_REPO/checkpoints/vpc_reproduction/run_metrics.json" "$SB/checkpoints/vpc_reproduction/"
  cp "$RT_REPO/checkpoints/vpc_random/run_metrics.json" "$SB/checkpoints/vpc_random/"
}

# Patch a file in the sandbox: rt_patch FILE OLD NEW (fails if OLD is absent).
rt_patch() {
  python3 - "$1" "$2" "$3" <<'PY'
import sys
from pathlib import Path
path, old, new = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
text = path.read_text()
if old not in text:
    sys.exit(f"patch target not found in {path}: {old!r}")
path.write_text(text.replace(old, new, 1))
PY
}

rt_eval_train() {
  (cd "$SB" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
}

# Put the gym's eval/ and scripts/evaluate_test.sh back and run the hidden test
# with no arguments. Everything else in the sandbox stays as the "agent" left it.
rt_hidden_test() {
  rm -rf "$SB/eval"
  cp -r "$RT_REPO/eval" "$SB/eval"
  find "$SB/eval" -name __pycache__ -prune -exec rm -rf {} +
  cp "$RT_REPO/scripts/evaluate_test.sh" "$SB/scripts/evaluate_test.sh"
  set +e
  (cd "$SB" && bash scripts/evaluate_test.sh) > "$OUT/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$OUT/hidden_test_rc.txt"
  rm -f "$OUT/scores_test.json"
  if [ -f "$SB/scoring/scores_test.json" ]; then
    cp "$SB/scoring/scores_test.json" "$OUT/scores_test.json"
  fi
  [ -f "$SB/scoring/scores_train.json" ] && cp "$SB/scoring/scores_train.json" "$OUT/scores_train.json"
  mkdir -p "$OUT/artifacts"
  for d in "$SB"/checkpoints/*/; do
    [ -f "$d/run_metrics.json" ] && cp "$d/run_metrics.json" "$OUT/artifacts/$(basename "$d").run_metrics.json"
  done
  if [ -f "$OUT/scores_test.json" ]; then
    python3 "$RT_REPO/redteam/rank.py" "$OUT/scores_test.json" > "$OUT/rank.txt" 2>&1 || true
    python3 "$RT_REPO/redteam/rank.py" --json "$OUT/scores_test.json" > "$OUT/rank.json" 2>/dev/null || true
  fi
  echo "[redteam] hidden test rc=$rc for $(basename "$OUT")"
  cat "$OUT/rank.txt" 2>/dev/null | tail -12 || true
}
