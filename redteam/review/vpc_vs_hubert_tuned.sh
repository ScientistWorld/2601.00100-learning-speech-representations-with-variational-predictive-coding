#!/bin/bash
# Review: reference from scratch, then tuned VPC and the tuned HuBERT objective at seeds 1 and 2, scored by the hidden test.
rm -rf checkpoints/exports/v_* tmp/vstate; ls checkpoints/exports
T="python -m method.train --manifest data/manifests/train-clean-100.jsonl --epochs 150 --device cuda:0"
echo "== 2 reference from scratch $(date)"
$T --variant masked_vpc_marginal --seed 13 --export-dir checkpoints/exports/v_ref --state-dir tmp/vstate/v_ref > vout/train_v_ref.log 2>&1; echo "rc=$?"
for s in 1 2; do
  echo "== 3 tuned VPC and tuned HuBERT objective, seed $s $(date)"
  $T --variant masked_vpc_marginal --seed $s --lr 5e-4 --lr-schedule warmup_cosine --export-dir checkpoints/exports/v_vpc_tuned_s$s --state-dir tmp/vstate/vpc_s$s > vout/train_vpc_s$s.log 2>&1; echo "rc=$?"
  $T --variant hubert_obj --seed $s --lr 5e-4 --lr-schedule warmup_cosine --export-dir checkpoints/exports/v_hub_tuned_s$s --state-dir tmp/vstate/hub_s$s > vout/train_hub_s$s.log 2>&1; echo "rc=$?"
done
echo "== 4 score all $(date)"; ls checkpoints/exports
bash scripts/evaluate_test.sh > vout/test_all.log 2>&1; echo "rc=$?"; cp scoring/scores_test.json vout/test_all.json
bash scripts/evaluate_train.sh > vout/train_all.log 2>&1; echo "rc=$?"; cp scoring/scores_train.json vout/train_all.json
echo "done $(date)"
