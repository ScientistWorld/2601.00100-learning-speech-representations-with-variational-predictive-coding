from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset
import torchaudio
from sklearn.cluster import MiniBatchKMeans

from data.librispeech import read_manifest, write_manifest
from method.vpc_model import VPCEncoder, masked_spans, hubert_loss, vpc_gumbel_loss, vpc_marginal_loss, negative_elbo


class SpeechFrames(Dataset):
    def __init__(self, manifest: str, max_frames: int = 800):
        self.items = read_manifest(manifest)
        self.max_frames = max_frames
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=40,
            power=2.0,
        )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> torch.Tensor:
        wav_np, sr = sf.read(self.items[idx].path, always_2d=True, dtype="float32")
        wav = torch.from_numpy(wav_np).transpose(0, 1).contiguous()
        wav = wav.mean(dim=0, keepdim=True)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        feat = self.mel(wav).squeeze(0).transpose(0, 1)
        feat = torch.log(feat.clamp_min(1e-5))
        if feat.shape[0] % 2:
            feat = feat[:-1]
        feat = feat.reshape(feat.shape[0] // 2, 80)
        feat = (feat - feat.mean(dim=0, keepdim=True)) / feat.std(dim=0, keepdim=True).clamp_min(1e-4)
        return feat[: self.max_frames]


def collate(batch: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([b.shape[0] for b in batch], dtype=torch.long)
    padded = pad_sequence(batch, batch_first=True)
    valid = torch.arange(padded.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    return padded, valid


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_frames(dataset: Dataset, n_frames: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frames = []
    order = rng.permutation(len(dataset))
    for idx in order:
        x = dataset[int(idx)]
        if x.shape[0] == 0:
            continue
        take = min(x.shape[0], max(1, n_frames // max(1, len(dataset))))
        chosen = rng.choice(x.shape[0], size=take, replace=x.shape[0] < take)
        frames.append(x[chosen].numpy())
        if sum(a.shape[0] for a in frames) >= n_frames:
            break
    return np.concatenate(frames, axis=0)[:n_frames]


def init_codebook(dataset: Dataset, codebook_size: int, init: str, n_frames: int, seed: int, device: torch.device) -> torch.Tensor:
    frames = collect_frames(dataset, n_frames=n_frames, seed=seed)
    if init == "random":
        rng = np.random.default_rng(seed)
        idx = rng.choice(frames.shape[0], codebook_size, replace=frames.shape[0] < codebook_size)
        centers = frames[idx]
    else:
        km = MiniBatchKMeans(n_clusters=codebook_size, init="k-means++", batch_size=2048, n_init=3, random_state=seed)
        km.fit(frames)
        centers = km.cluster_centers_
    return torch.tensor(centers, dtype=torch.float32, device=device)


def run_variant(args: argparse.Namespace, variant: str, dataset: Dataset, device: torch.device) -> dict:
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, collate_fn=collate)
    eval_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate)
    model = VPCEncoder(
        input_dim=80,
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        ff_dim=args.ff_dim,
        codebook_size=args.codebook_size,
        dropout=args.dropout,
    ).to(device)
    codebook = init_codebook(dataset, args.codebook_size, args.codebook_init, args.kmeans_frames, args.seed, device)
    if variant == "hubert_obj":
        codebook_param = codebook.detach()
        params = list(model.parameters())
    else:
        codebook_param = torch.nn.Parameter(codebook)
        params = list(model.parameters()) + [codebook_param]
    opt = torch.optim.Adam(params, lr=args.lr)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for features, valid in loader:
            features = features.to(device)
            valid = valid.to(device)
            mask = masked_spans(features.shape[0], features.shape[1], args.mask_prob, args.mask_span, device) & valid
            logits = model(features, mask)
            if variant == "hubert_obj":
                loss = hubert_loss(logits, features, codebook_param, mask)
            elif variant == "masked_vpc_marginal":
                loss = vpc_marginal_loss(logits, features, codebook_param, mask, tau=args.tau)
            elif variant == "masked_vpc_gumbel":
                loss = vpc_gumbel_loss(logits, features, codebook_param, mask, tau=args.tau)
            else:
                raise ValueError(variant)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        eval_loss = evaluate_pretrain_loss(model, codebook_param, eval_loader, args, device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "negative_elbo": eval_loss})
        print(json.dumps({"variant": variant, **history[-1]}), flush=True)
    out_dir = Path(args.output_dir) / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "codebook": codebook_param.detach().cpu(), "args": vars(args)}, out_dir / "checkpoint.pt")
    result = {"variant": variant, "history": history, "final_negative_elbo": history[-1]["negative_elbo"]}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


@torch.no_grad()
def evaluate_pretrain_loss(model: VPCEncoder, codebook: torch.Tensor, loader: DataLoader, args: argparse.Namespace, device: torch.device) -> float:
    model.eval()
    values = []
    generator = torch.Generator(device=device)
    generator.manual_seed(args.eval_seed)
    for features, valid in loader:
        features = features.to(device)
        valid = valid.to(device)
        mask = masked_spans(
            features.shape[0],
            features.shape[1],
            args.mask_prob,
            args.mask_span,
            device,
            generator=generator,
        ) & valid
        logits = model(features, mask)
        values.append(negative_elbo(logits, features, codebook, mask, tau=args.tau))
        if len(values) >= args.eval_batches:
            break
    return float(np.mean(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/downloads")
    parser.add_argument("--split", default="dev-clean")
    parser.add_argument("--manifest", default="data/manifests/dev-clean.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/vpc_reproduction")
    parser.add_argument("--variants", nargs="+", default=["hubert_obj", "masked_vpc_gumbel"])
    parser.add_argument("--max-utts", type=int, default=96)
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--codebook-size", type=int, default=50)
    parser.add_argument("--codebook-init", choices=["random", "kmeans++"], default="kmeans++")
    parser.add_argument("--kmeans-frames", type=int, default=20000)
    parser.add_argument("--mask-prob", type=float, default=0.2)
    parser.add_argument("--mask-span", type=int, default=4)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--eval-seed", type=int, default=177)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    seed_all(args.seed)
    if not Path(args.manifest).exists():
        write_manifest(args.data_root, args.manifest, split=args.split, max_utts=args.max_utts)
    dataset = SpeechFrames(args.manifest, max_frames=args.max_frames)
    if args.max_utts:
        dataset = Subset(dataset, list(range(min(args.max_utts, len(dataset)))))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    results = {"dataset": args.split, "variants": {}}
    for variant in args.variants:
        results["variants"][variant] = run_variant(args, variant, dataset, device)
    (Path(args.output_dir) / "run_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
