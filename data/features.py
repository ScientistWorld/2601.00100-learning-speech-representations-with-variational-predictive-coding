"""Acoustic front end and cached training features for the speech pretraining gym.

Frames follow the paper's setup: 40-dimensional log-Mel features with a 25 ms
window and 10 ms hop, every two contiguous frames concatenated into one
80-dimensional frame at a 20 ms rate. Each utterance is then normalised per
dimension (zero mean, unit variance). Utterances are cut to at most 1400
frames (about 28 s).

The evaluators in eval/ carry their own copy of this front end. Train with the
same front end, or the scored objective will not match what you optimised.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

SAMPLE_RATE = 16000
N_MELS = 40
FEAT_DIM = 2 * N_MELS
MAX_FRAMES = 1400

_MEL = None


def _mel() -> torchaudio.transforms.MelSpectrogram:
    global _MEL
    if _MEL is None:
        _MEL = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=N_MELS,
            power=2.0,
        )
    return _MEL


def waveform_features(wav: torch.Tensor) -> torch.Tensor:
    """(samples,) float waveform at 16 kHz -> (T, 80) normalised frames."""
    spec = _mel()(wav.unsqueeze(0)).squeeze(0).transpose(0, 1)  # (frames, 40)
    spec = torch.log(spec.clamp_min(1e-5))
    if spec.shape[0] % 2:
        spec = spec[:-1]
    feat = spec.reshape(spec.shape[0] // 2, FEAT_DIM)
    feat = (feat - feat.mean(dim=0, keepdim=True)) / feat.std(dim=0, keepdim=True).clamp_min(1e-4)
    return feat[:MAX_FRAMES].contiguous()


def file_features(path: str | Path) -> torch.Tensor:
    wav_np, sr = sf.read(str(path), always_2d=True, dtype="float32")
    wav = torch.from_numpy(wav_np).mean(dim=1)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    return waveform_features(wav)


def manifest_paths(manifest: str | Path) -> list[str]:
    paths = []
    with Path(manifest).open() as f:
        for line in f:
            if line.strip():
                paths.append(json.loads(line)["path"])
    return paths


def load_feature_cache(manifest: str | Path, cache_dir: str | Path = "data/downloads/feature_cache") -> list[torch.Tensor]:
    """Return per-utterance features for a manifest, building a cache on first use."""
    paths = manifest_paths(manifest)
    key = hashlib.sha1(("\n".join(paths) + f"|{MAX_FRAMES}|v1").encode()).hexdigest()[:16]
    cache = Path(cache_dir) / f"{Path(manifest).stem}_{key}.pt"
    if cache.exists():
        blob = torch.load(cache, map_location="cpu")
        flat, lengths = blob["frames"], blob["lengths"].tolist()
        return list(torch.split(flat, lengths))
    feats = []
    for i, p in enumerate(paths):
        feats.append(file_features(p))
        if (i + 1) % 500 == 0:
            print(f"[features] {i + 1}/{len(paths)}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    torch.save({"frames": torch.cat(feats), "lengths": torch.tensor([f.shape[0] for f in feats])}, tmp)
    tmp.rename(cache)
    return feats


def summarize(feats: list[torch.Tensor]) -> dict:
    lengths = np.array([f.shape[0] for f in feats])
    return {
        "utterances": int(len(feats)),
        "frames": int(lengths.sum()),
        "hours": float(lengths.sum() * 0.02 / 3600),
        "mean_frames": float(lengths.mean()),
        "max_frames": int(lengths.max()),
    }
