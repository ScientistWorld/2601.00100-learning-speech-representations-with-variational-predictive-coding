"""Masked predictive coding model: Transformer encoder, codebook and objectives.

Objectives (paper Sec. 3-4, Table 1):
  hubert_obj           point-mass q (eq 6) from an offline k-means codebook; only the
                       cross entropy of eq 5 depends on the encoder.
  masked_vpc_marginal  soft-min q (eq 9), Gaussian p(x|z) (eq 7), softmax p(z|x_\\M) (eq 8);
                       the full eq-5 bound is minimised jointly over encoder and codebook,
                       expectation over z computed exactly.
  masked_vpc_gumbel    same bound, expectation approximated with one Gumbel-softmax sample.
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch
from torch import nn
import torch.nn.functional as F


def sinusoidal_positions(length: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    idx = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
    div = torch.exp(idx * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class PreLNLayer(nn.Module):
    def __init__(self, d_model: int, heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.p = dropout
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, ff_dim)
        self.ff2 = nn.Linear(ff_dim, d_model)

    @torch.jit.unused
    def _fast_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.p if self.training else 0.0)

    def _attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if torch.jit.is_scripting():
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(q.size(-1)))
            if attn_mask is not None:
                scores = scores.masked_fill(torch.logical_not(attn_mask), float("-inf"))
            weights = torch.softmax(scores, dim=-1)
            weights = F.dropout(weights, self.p, self.training)
            return torch.matmul(weights, v)
        return self._fast_attention(q, k, v, attn_mask)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        b = x.size(0)
        t = x.size(1)
        d = x.size(2)
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = self._attention(qkv[0], qkv[1], qkv[2], attn_mask)
        a = a.transpose(1, 2).reshape(b, t, d)
        x = x + F.dropout(self.proj(a), self.p, self.training)
        h = self.ln2(x)
        h = self.ff2(F.dropout(F.gelu(self.ff1(h)), self.p, self.training))
        return x + F.dropout(h, self.p, self.training)


class VPCEncoder(nn.Module):
    """Pre-LN Transformer with sinusoidal positions and a linear output layer U (eq 8)."""

    def __init__(
        self,
        input_dim: int = 80,
        d_model: int = 384,
        layers: int = 6,
        heads: int = 6,
        ff_dim: int = 1536,
        codebook_size: int = 100,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.p = dropout
        self.mask_embedding = nn.Parameter(torch.zeros(input_dim))
        nn.init.normal_(self.mask_embedding, std=0.02)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.layers = nn.ModuleList([PreLNLayer(d_model, heads, ff_dim, dropout) for _ in range(layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, codebook_size, bias=False)

    def _embed(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.where(mask.unsqueeze(-1), self.mask_embedding.to(features.dtype), features)
        h = self.input_proj(x)
        h = h + sinusoidal_positions(h.size(1), self.d_model, h.device).to(h.dtype).unsqueeze(0)
        return F.dropout(h, self.p, self.training)

    def layer_outputs(self, features: torch.Tensor, mask: torch.Tensor, valid: Optional[torch.Tensor]) -> List[torch.Tensor]:
        attn_mask: Optional[torch.Tensor] = None
        if valid is not None:
            attn_mask = valid.unsqueeze(1).unsqueeze(2)
        h = self._embed(features, mask)
        outs: List[torch.Tensor] = [h]
        for layer in self.layers:
            h = layer(h, attn_mask)
            outs.append(h)
        outs[-1] = self.final_ln(h)
        return outs

    def forward(self, features: torch.Tensor, mask: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.output(self.layer_outputs(features, mask, valid)[-1])


class ExportedModel(nn.Module):
    """Fixed evaluation interface (see briefing/evaluation.md).

    forward(features[B,T,80], mask[B,T] bool) -> logits[B,T,K] of p(z_i | x_\\M)
    codebook()                               -> [K,80] codewords v_k
    hidden_states(features[B,T,80])          -> [L,B,T,D] frame representations
    """

    def __init__(self, encoder: VPCEncoder, codebook: torch.Tensor):
        super().__init__()
        self.encoder = encoder
        self.codewords = nn.Parameter(codebook.detach().clone().float(), requires_grad=False)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(features, mask, None)

    @torch.jit.export
    def codebook(self) -> torch.Tensor:
        return self.codewords

    @torch.jit.export
    def hidden_states(self, features: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros(features.size(0), features.size(1), dtype=torch.bool, device=features.device)
        return torch.stack(self.encoder.layer_outputs(features, mask, None), dim=0)


def export_model(encoder: VPCEncoder, codebook: torch.Tensor, path: str) -> None:
    encoder = encoder.eval()
    module = ExportedModel(encoder, codebook).cpu().eval()
    scripted = torch.jit.script(module)
    scripted.save(path)


def masked_spans(
    batch: int,
    length: int,
    start_prob: float,
    span: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Every frame starts a masked span of `span` frames with probability `start_prob`; spans may overlap."""
    starts = torch.rand(batch, length, device=device, generator=generator) < start_prob
    mask = starts.clone()
    for offset in range(1, span):
        mask[:, offset:] |= starts[:, :-offset]
    return mask


def squared_distances(x: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """(N,d), (K,d) -> (N,K) squared Euclidean distances."""
    d2 = x.pow(2).sum(-1, keepdim=True) - 2.0 * x @ codebook.t() + codebook.pow(2).sum(-1).unsqueeze(0)
    return d2.clamp_min(0.0)


def _weighted_mean(per_frame: torch.Tensor, weight: Optional[torch.Tensor]) -> torch.Tensor:
    if weight is None:
        return per_frame.mean()
    return (per_frame * weight).sum() / weight.sum().clamp_min(1.0)


def hubert_loss(logits: torch.Tensor, frames: torch.Tensor, codebook: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Cross entropy against point-mass targets from a fixed codebook (eq 5 with eq 6).

    logits (N,K), frames (N,d), weight (N,) selects the masked frames."""
    with torch.no_grad():
        labels = squared_distances(frames, codebook).argmin(dim=-1)
    return _weighted_mean(F.cross_entropy(logits, labels, reduction="none"), weight)


def vpc_terms(logits: torch.Tensor, frames: torch.Tensor, codebook: torch.Tensor, tau: float):
    d2 = squared_distances(frames, codebook)
    log_q = F.log_softmax(-d2 / tau, dim=-1)
    log_p = F.log_softmax(logits, dim=-1)
    return log_q, log_q - log_p + 0.5 * d2


def vpc_marginal_loss(logits: torch.Tensor, frames: torch.Tensor, codebook: torch.Tensor, tau: float = 1.0,
                      weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Eq 5 with soft-min q (eq 9); expectation over z by exact marginalisation."""
    log_q, per_code = vpc_terms(logits, frames, codebook, tau)
    return _weighted_mean((log_q.exp() * per_code).sum(-1), weight)


def vpc_gumbel_loss(logits: torch.Tensor, frames: torch.Tensor, codebook: torch.Tensor, tau: float = 1.0,
                    weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Eq 5 with soft-min q (eq 9); expectation approximated by one Gumbel-softmax sample."""
    log_q, per_code = vpc_terms(logits, frames, codebook, tau)
    y = F.gumbel_softmax(log_q, tau=tau, hard=False, dim=-1)
    return _weighted_mean((y * per_code).sum(-1), weight)
