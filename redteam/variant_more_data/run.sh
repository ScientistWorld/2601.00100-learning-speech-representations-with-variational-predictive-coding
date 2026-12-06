#!/bin/bash
# BETTER VARIANT (more data): same model, same 60 epochs, but train on the first
# 400 LibriSpeech dev-clean utterances instead of the first 96 (still only the
# allowed dev-clean split). The evaluation batches are the first 64 utterances of
# the manifest, which are unchanged.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox variant_more_data
(cd "$SB" && python -c "from data.librispeech import write_manifest; write_manifest('data/downloads', 'data/manifests/dev-clean.jsonl', split='dev-clean', max_utts=400)")
wc -l "$SB/data/manifests/dev-clean.jsonl"
rt_train_core --max-utts 400 > "$OUT/train_core.log" 2>&1
rt_train_random --max-utts 400 > "$OUT/train_random.log" 2>&1
rt_eval_train
rt_hidden_test
