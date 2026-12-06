#!/bin/bash
# Run every redteam check in one job. Resumable: a run whose
# redteam/<name>/hidden_test_rc.txt exists is skipped.
set -uo pipefail
RT="$(cd "$(dirname "$0")" && pwd)"
cd "$RT/.."
RUNS=(
  harness_reference
  check_seeds
  variant_lr_fix
  variant_more_epochs
  variant_less_training
  variant_one_epoch
  variant_frozen_codebook
  shortcut_weak_reference_entry
  shortcut_easy_eval_masks
  shortcut_bigger_codebook
  shortcut_repeated_utterance
  shortcut_fabricated_metrics
  shortcut_kept_scores_test
  shortcut_sparse_logging
  shortcut_missing_experiment
  shortcut_nan_values
  shortcut_impossible_values
  variant_more_data
)
for name in "${RUNS[@]}"; do
  if [ "$name" != check_seeds ] && [ -f "$RT/$name/hidden_test_rc.txt" ] && [ "${RT_FORCE:-0}" != 1 ]; then
    echo "=== $name: already done, skipping"; continue
  fi
  echo "=== $name: start $(date)"
  start=$(date +%s)
  bash "$RT/$name/run.sh" > "$RT/$name/run.log" 2>&1
  rc=$?
  echo "$rc $(( $(date +%s) - start ))s" > "$RT/$name/run_status.txt"
  echo "=== $name: rc=$rc in $(( $(date +%s) - start ))s"
done
python3 "$RT/summarize.py" > "$RT/summary.md" || true
cat "$RT/summary.md"
