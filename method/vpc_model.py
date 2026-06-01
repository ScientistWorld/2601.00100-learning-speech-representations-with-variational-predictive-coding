from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 4096):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1]]


class VPCEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 80,
        d_model: int = 128,
        layers: int = 2,
        heads: int = 4,
        ff_dim: int = 512,
        codebook_size: int = 50,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.pos = PositionalEncoding(d_model)
        self.encoder = nn.TransformerEncoder(enc_layer, layers)
        self.output = nn.Linear(d_model, codebook_size)
        self.mask_embedding = nn.Parameter(torch.zeros(input_dim))
        nn.init.normal_(self.mask_embedding, std=0.02)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked = features.clone()
        masked[mask] = self.mask_embedding.to(masked.dtype)
        hidden = self.input_proj(masked)
        hidden = self.pos(hidden)
        hidden = self.encoder(hidden)
        return self.output(hidden)


def masked_spans(
    batch: int,
    length: int,
    start_prob: float,
    span: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    starts = torch.rand(batch, length, device=device, generator=generator) < start_prob
    mask = torch.zeros_like(starts)
    for offset in range(span):
        if offset == 0:
            mask |= starts
        else:
            mask[:, offset:] |= starts[:, :-offset]
    # Every sequence needs at least one target frame for a stable loss.
    empty = ~mask.any(dim=1)
    if empty.any():
        idx = torch.randint(0, length, (int(empty.sum()),), device=device, generator=generator)
        mask[empty, idx] = True
    return mask


def hard_assign(features: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    distances = torch.cdist(features, codebook).pow(2)
    return distances.argmin(dim=-1)


def hubert_loss(logits: torch.Tensor, features: torch.Tensor, codebook: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    labels = hard_assign(features.detach(), codebook.detach())
    return F.cross_entropy(logits[mask], labels[mask])


def vpc_marginal_loss(
    logits: torch.Tensor,
    features: torch.Tensor,
    codebook: torch.Tensor,
    mask: torch.Tensor,
    tau: float = 1.0,
) -> torch.Tensor:
    distances = torch.cdist(features, codebook).pow(2)
    q = F.softmax(-distances / tau, dim=-1)
    log_q = (q.clamp_min(1e-8)).log()
    log_p = F.log_softmax(logits, dim=-1)
    reconstruction = 0.5 * distances
    terms = q * (log_q - log_p + reconstruction)
    return terms[mask].sum(dim=-1).mean()


def vpc_gumbel_loss(
    logits: torch.Tensor,
    features: torch.Tensor,
    codebook: torch.Tensor,
    mask: torch.Tensor,
    tau: float = 1.0,
) -> torch.Tensor:
    distances = torch.cdist(features, codebook).pow(2)
    q_logits = -distances / tau
    y = F.gumbel_softmax(q_logits, tau=tau, hard=False, dim=-1)
    log_q = F.log_softmax(q_logits, dim=-1)
    log_p = F.log_softmax(logits, dim=-1)
    reconstruction = 0.5 * distances
    terms = y * (log_q - log_p + reconstruction)
    return terms[mask].sum(dim=-1).mean()


@torch.no_grad()
def negative_elbo(logits: torch.Tensor, features: torch.Tensor, codebook: torch.Tensor, mask: torch.Tensor, tau: float = 1.0) -> float:
    return float(vpc_marginal_loss(logits, features, codebook, mask, tau=tau).detach().cpu())
