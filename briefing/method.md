# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper formulates HuBERT as a variational predictive coding objective and uses that view to modify the objective's parameterization and optimization.

## Approach

Speech is represented as 40-dimensional log-Mel frames concatenated in pairs. A random mask partitions the sequence into observed and withheld frames. The model predicts a discrete latent code for each withheld frame from the observed context. HuBERT is recovered by using a hard point-mass assignment from an offline k-means codebook, a Gaussian reconstruction term, and a softmax predictor over code IDs.

The proposed Masked-VPC variant replaces the point mass with a soft-min distribution over codewords and jointly optimizes the codebook and encoder. The expectation over latent codes is computed either by exact marginalization or by a Gumbel-softmax sample; this workspace implements the Gumbel variant for the core claim.

## Main Claims

Primary claim: soft variational predictive coding with joint codebook optimization improves the pretraining objective over the HuBERT hard-assignment objective.

Secondary claims: the improvement transfers to downstream probing and ASR tasks; future prediction and NCE variants fit into the same framework; second-iteration training also benefits from the proposed formulation.
