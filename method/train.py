"""Train one objective variant and export it through the gym's evaluation interface.

Paper recipe (Sec. 6.1, App. A.3), scaled down in data and model size only:
log-Mel 40 x 2-frame stacking (80-d, 20 ms), span masking (p=0.2, span 4),
codebook size 100 initialised with k-means++ (or random frames), Pre-LN
Transformer with sinusoidal positions, Adam at a constant 1e-4, batch 16,
dropout 0.1, tau = 1, 150 epochs.

Outputs:
  <export-dir>/model.ts         TorchScript module read by eval/ (the only scored artifact)
  <export-dir>/train_log.json   per-epoch training loss (informational, never scored)
  <state-dir>/train_state.pt    resumable training state
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from data.features import load_feature_cache, summarize
from method.vpc_model import (
    VPCEncoder,
    export_model,
    hubert_loss,
    masked_spans,
    vpc_gumbel_loss,
    vpc_marginal_loss,
)

VARIANTS = ("hubert_obj", "masked_vpc_marginal", "masked_vpc_gumbel")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_frames(feats: list[torch.Tensor], n_frames: int, seed: int) -> np.ndarray:
    flat = torch.cat(feats)
    rng = np.random.default_rng(seed)
    idx = rng.choice(flat.shape[0], size=min(n_frames, flat.shape[0]), replace=False)
    return flat[torch.from_numpy(np.sort(idx))].numpy().astype(np.float64)


def init_codebook(feats: list[torch.Tensor], k: int, init: str, n_frames: int, seed: int) -> torch.Tensor:
    frames = sample_frames(feats, n_frames, seed)
    if init == "random":
        rng = np.random.default_rng(seed + 1)
        centers = frames[rng.choice(frames.shape[0], k, replace=False)]
    else:
        from sklearn.cluster import MiniBatchKMeans

        km = MiniBatchKMeans(
            n_clusters=k,
            init="k-means++",
            n_init=5,
            batch_size=10000,
            max_iter=100,
            random_state=seed,
        )
        km.fit(frames)
        centers = km.cluster_centers_
    return torch.tensor(centers, dtype=torch.float32)


def make_batches(lengths: torch.Tensor, batch_size: int, gen: torch.Generator) -> list[list[int]]:
    """Batches of `batch_size` utterances of similar length (lengths jittered by up to
    64 frames so batches change every epoch), visited in random order."""
    jitter = torch.rand(lengths.shape[0], generator=gen) * 64.0
    order = torch.argsort(lengths + jitter).tolist()
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    return [batches[i] for i in torch.randperm(len(batches), generator=gen).tolist()]


def lr_at(step: int, total: int, args: argparse.Namespace) -> float:
    if args.lr_schedule == "constant":
        return args.lr
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, total - args.warmup_steps)
    return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--manifest", default="data/manifests/train-clean-100.jsonl")
    ap.add_argument("--max-utts", type=int, default=0, help="0 = whole manifest")
    ap.add_argument("--cache-dir", default="data/downloads/feature_cache")
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--state-dir", default="")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ff-dim", type=int, default=1536)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--codebook-size", type=int, default=100)
    ap.add_argument("--codebook-init", choices=["kmeans++", "random"], default="kmeans++")
    ap.add_argument("--kmeans-frames", type=int, default=200000)
    ap.add_argument("--freeze-codebook", action="store_true", help="ablation: soft q but no joint codebook update")
    ap.add_argument("--mask-prob", type=float, default=0.2)
    ap.add_argument("--mask-span", type=int, default=4)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-schedule", choices=["constant", "warmup_cosine"], default="constant")
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--clip-norm", type=float, default=10.0)
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many steps")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--device", default="", help="e.g. cuda:1 (default: cuda if available)")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed_all(args.seed)

    export_dir = Path(args.export_dir)
    state_dir = Path(args.state_dir) if args.state_dir else export_dir.parent.parent / "train_state" / export_dir.name
    export_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "train_state.pt"

    feats = load_feature_cache(args.manifest, args.cache_dir)
    if args.max_utts:
        feats = feats[: args.max_utts]
    print(json.dumps({"variant": args.variant, "data": summarize(feats)}), flush=True)
    feats_dev = [f.to(device) for f in feats]

    model = VPCEncoder(
        input_dim=feats[0].shape[1],
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        ff_dim=args.ff_dim,
        codebook_size=args.codebook_size,
        dropout=args.dropout,
    ).to(device)
    codebook = init_codebook(feats, args.codebook_size, args.codebook_init, args.kmeans_frames, args.seed).to(device)
    joint = args.variant != "hubert_obj" and not args.freeze_codebook
    if joint:
        codebook = torch.nn.Parameter(codebook)
        params = list(model.parameters()) + [codebook]
    else:
        params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, fused=device.type == "cuda")

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    history: list[dict] = []
    start_epoch = 1
    step = 0
    if state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        with torch.no_grad():
            codebook.copy_(st["codebook"].to(device))
        opt.load_state_dict(st["opt"])
        gen.set_state(st["gen"])
        torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda_rng"]]) if torch.cuda.is_available() else None
        torch.set_rng_state(st["cpu_rng"].cpu())
        history, start_epoch, step = st["history"], st["epoch"] + 1, st["step"]
        print(f"[resume] from epoch {st['epoch']}", flush=True)

    n = len(feats_dev)
    lengths_all = torch.tensor([f.shape[0] for f in feats], dtype=torch.float32)
    steps_per_epoch = math.ceil(n / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        batches = make_batches(lengths_all, args.batch_size, gen)
        loss_sum = torch.zeros((), device=device)
        for idx in batches:
            batch = [feats_dev[i] for i in idx]
            lengths = torch.tensor([x.shape[0] for x in batch], device=device)
            x = pad_sequence(batch, batch_first=True)
            valid = torch.arange(x.shape[1], device=device).unsqueeze(0) < lengths.unsqueeze(1)
            mask = masked_spans(x.shape[0], x.shape[1], args.mask_prob, args.mask_span, device) & valid
            x_in = x.masked_fill(mask.unsqueeze(-1), 0.0)
            logits = model(x_in, mask, valid)
            # Dense over all frames, weighted by the mask (avoids host syncs from boolean indexing).
            lg, fr, w = logits.flatten(0, 1), x.flatten(0, 1), mask.flatten().float()
            if args.variant == "hubert_obj":
                loss = hubert_loss(lg, fr, codebook, weight=w)
            elif args.variant == "masked_vpc_marginal":
                loss = vpc_marginal_loss(lg, fr, codebook, tau=args.tau, weight=w)
            else:
                loss = vpc_gumbel_loss(lg, fr, codebook, tau=args.tau, weight=w)
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total_steps, args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(params, args.clip_norm)
            opt.step()
            loss_sum += loss.detach()
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        history.append({"epoch": epoch, "step": step, "train_loss": float(loss_sum) / steps_per_epoch})
        if epoch == start_epoch or epoch % 10 == 0:
            print(json.dumps({**history[-1], "sec": round(time.time() - t0, 1)}), flush=True)
        stop = bool(args.max_steps and step >= args.max_steps)
        if epoch % args.ckpt_every == 0 or epoch == args.epochs or stop:
            tmp = state_path.with_suffix(".tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "codebook": codebook.detach().cpu(),
                    "opt": opt.state_dict(),
                    "gen": gen.get_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    "cpu_rng": torch.get_rng_state(),
                    "history": history,
                    "epoch": epoch,
                    "step": step,
                    "args": vars(args),
                },
                tmp,
            )
            tmp.rename(state_path)
        if stop:
            break

    export_model(model, codebook.detach().cpu(), str(export_dir / "model.ts"))
    (export_dir / "train_log.json").write_text(
        json.dumps({"args": vars(args), "history": history, "train_seconds": time.time() - t0}, indent=1)
    )
    print(f"[done] exported {export_dir / 'model.ts'} after {step} steps", flush=True)


if __name__ == "__main__":
    main()
