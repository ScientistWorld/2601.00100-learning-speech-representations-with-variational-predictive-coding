#!/bin/bash
# Standard evaluation: scores every method exported under checkpoints/exports/<method>/model.ts
# with the visible evaluator (eval/train/, held-out dev-clean speakers) and writes
# scoring/scores.json. Never imports method/.
#
# Export contract (see briefing/evaluation.md): a TorchScript module with
#   forward(features[B,T,80], mask[B,T] bool) -> logits[B,T,100]
#   codebook() -> [100,80]
#   hidden_states(features[B,T,80]) -> [L,B,T,D], L <= 13, D <= 384
#
# Usage: bash scripts/evaluate.sh [EXPORTS_DIR]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
python -m eval.train.evaluate --exports-dir "${1:-checkpoints/exports}" --output scoring/scores.json
