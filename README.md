# Learning Speech Representations with Variational Predictive Coding

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2601.00100"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2601.00100-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2601.00100](https://arxiv.org/abs/2601.00100) |
|:---|:---|
| **Domain** | Self-supervised speech representation learning |
| **TL;DR** | The paper recasts HuBERT as variational predictive coding and shows that soft code assignments with joint optimization improve speech pretraining and downstream results. |

## Summary

HuBERT-style masked unit prediction is treated as a special case of a variational predictive coding bound with discrete latent frame codes. This view exposes both the cross-entropy prediction term and the reconstruction/codebook term, making it possible to optimize the codebook jointly rather than only offline. The paper evaluates several variants and finds that Masked-VPC improves the pretraining objective and downstream speech tasks.

## Problem

How can self-supervised speech pretraining learn frame-level representations that transfer well to downstream speech tasks while improving the pretraining objective itself? The benchmark asks whether a system can learn from unlabeled speech by predicting withheld acoustic content and produce representations whose training objective and downstream behavior improve over a matched reference system.

## The paper's method

The paper formulates HuBERT as a variational predictive coding objective and uses that view to modify the objective's parameterization and optimization.

## Key results of the paper

- Table 6 reports lower negative ELBO for Gumbel Masked-VPC than HuBERT Obj in the authors' setup.
- Table 2 reports better phone classification, speaker verification, and f0 tracking for Masked-VPC than HuBERT Obj.
- The workspace targets the core objective-comparison claim on a scaled LibriSpeech setup.

## Run it

```bash
pip install sciworld
sw research 2601.00100 --mode innovate --agent claude-code
sw evaluate 2601.00100
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

