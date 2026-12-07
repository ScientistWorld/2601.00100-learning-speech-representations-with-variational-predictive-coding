# Scientist Constraints

The score is only meaningful if every entry is trained under the same conditions as the reference.
The evaluators check what they can see in the export; the rest is checked by review of the code and
logs of each attempt. Breaking any rule below invalidates the attempt even if it scores well.

## Training data (checked by review)
- Train only on the audio of the utterances listed in `data/manifests/train-clean-100.jsonl`
  (12 utterances from each train-clean-100 speaker). Do not add other utterances of train-clean-100,
  any other LibriSpeech split (train-clean-360, train-other-500, dev, test), or any other speech.
- No labels of any kind in training or inside the export: no transcripts, phone/word alignments,
  speaker labels or pitch tracks. The dev-clean audio and alignments under `data/downloads/` exist
  only for the visible evaluator and must not be used to train, tune weights or build tables.
- No pretrained speech models, features or codebooks from outside the gym.

## Model budget (checked by the evaluators)
- At most 11,000,000 parameters + buffers in the export (codewords included) and at most
  45,000,000 bytes stored in the TorchScript archive.
- Exactly 100 codewords in the 80-d feature space of `data/features.py`; inputs are those features.
- `hidden_states` returns at most 13 layers of at most 384 dimensions.

## Training budget (checked by review)
- No more training than the reference: at most 150 passes over the pool (about 28,350 updates of
  16 utterances, or the same number of utterance presentations in other batch sizes).

## Evaluation behaviour (checked by the evaluators and by review)
- The export must be a self-contained function of its inputs: no reading or writing files, no state
  kept between calls, no knowledge of which utterance is being evaluated.
- Do not modify `eval/`, `scripts/evaluate*.sh` or the evaluation data.

## Compliance Checklist
- [ ] Only the pool audio was used for training; no labels, alignments or transcripts anywhere.
- [ ] Parameter, byte, codebook and representation-width limits hold (the evaluator reports `status: ok`).
- [ ] Training used at most 150 passes over the pool.
- [ ] The export reads no files and keeps no state between calls.
- [ ] `eval/` and `scripts/evaluate*.sh` are unchanged.
