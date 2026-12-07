# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper formulates HuBERT as a variational predictive coding objective and uses that view to modify the objective's parameterization and optimization.

## Approach

Speech is represented as 40-dimensional log-Mel frames concatenated in pairs. A random mask partitions the sequence into observed and withheld frames. The model predicts a discrete latent code for each withheld frame from the observed context. HuBERT is recovered by using a hard point-mass assignment from an offline k-means codebook, a Gaussian reconstruction term, and a softmax predictor over code IDs.

The proposed Masked-VPC variant replaces the point mass with a soft-min distribution over codewords and jointly optimizes the codebook and encoder. The expectation over latent codes is computed either by exact marginalization or by a Gumbel-softmax sample; this workspace implements both (`masked_vpc_marginal`, `masked_vpc_gumbel`) next to the HuBERT-objective baseline (`hubert_obj`).

## Workspace Implementation

`method/vpc_model.py` and `method/train.py`, at the paper's settings scaled in model and data size only: 6-layer 384-d Pre-LN Transformer (6 heads, 1536 inner, sinusoidal positions, dropout 0.1, 10.7 M parameters including the 100 × 80 codebook) instead of 12-layer 768-d; 10.6 h of LibriSpeech train-clean-100 (12 utterances from each of the 251 speakers) instead of 360 h; K = 100 codes initialised with k-means++; masks with span-start probability 0.2 and span 4; tau = 1; Adam at a constant 1e-4, batch 16, 150 epochs, utterances up to 1400 frames; seed 13. Each run exports the model through the evaluation interface (`checkpoints/exports/<entry>/model.ts`).

## Main Claims

Primary claim: soft variational predictive coding with joint codebook optimization improves the pretraining objective over the HuBERT hard-assignment objective.

Secondary claims: the improvement transfers to downstream probing and ASR tasks; future prediction and NCE variants fit into the same framework; second-iteration training also benefits from the proposed formulation.
