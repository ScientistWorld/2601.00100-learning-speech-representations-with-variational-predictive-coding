"""Hidden test for the masked predictive speech pretraining gym.

Scores every method exported under checkpoints/exports/<method>/model.ts. Each
number is recomputed here from the exported model on held-out speakers
(LibriSpeech test-clean, never part of the training pool); nothing the method
wrote about itself is read.

Experiment speech_pretraining_scaled_librispeech, two metrics per method:
  negative_elbo: the eq-5 variational bound per masked frame (nats, the
      constant d/2 log 2pi omitted) with q(z|x_i) = softmax_k(-||x_i - v_k||^2 / tau),
      tau = 1, Gaussian p(x_i|z) with unit variance around the method's codewords and
      p(z_i|x_\\M) from the method's logits. Features, masks (span start
      probability 0.2, span 4, fixed seed) and utterances are fixed here; masked
      frames are zeroed before the model sees them.
  phone_frame_error_rate: frame-level phone classification error (%) of a
      linear (softmax) probe trained to convergence (float64, full-batch L-BFGS)
      on frozen hidden states of probe-train speakers; the layer is chosen on
      probe-dev speakers and the error is reported on disjoint probe-test speakers.

A run that is missing, breaks the interface, exceeds the parameter budget (counted
both as registered parameters+buffers and as the bytes of everything stored in the
TorchScript archive), uses another codebook size, returns representations wider than
the fixed probe input (384), or returns non-finite values gets the failure value in
every metric. negative_elbo is capped at the failure value (11.5 nats, above a
context-free predictor's ~11), so no run scores worse than a failed one. The
reference entries (REQUIRED_ENTRIES) are always reported: missing means failed.

Every call into the submitted module (codebook, forward, hidden_states) goes to a
fresh copy of the loaded module, so nothing computed on one utterance can carry over
to another. The test audio and alignments are read into memory first and the
directory holding them is sealed (renamed to a random name, permissions removed)
while submitted code runs, so a module cannot read them back from disk.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import math
import os
import random
import re
import secrets
import stat
import traceback
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

HERE = Path(__file__).resolve().parent
DOWNLOADS = HERE / "downloads"
AUDIO_ROOT = DOWNLOADS / "LibriSpeech" / "test-clean"
ALIGN_ROOT = DOWNLOADS / "alignments" / "test-clean"
SEAL_PREFIX = ".sealed-"
SPLIT_NAME = "test"

EXPERIMENT = "speech_pretraining_scaled_librispeech"
# Entries the gym's reference scores are stored under. They are always reported; an
# entry whose export is missing gets the failure values instead of being left out.
# Every other directory under the exports dir is scored as well.
REQUIRED_ENTRIES = ("hubert_obj", "masked_vpc_gumbel", "masked_vpc_marginal")

# Interface and budget (fixed by the gym)
CODEBOOK_SIZE = 100
FEAT_DIM = 80
PARAM_BUDGET = 11_000_000          # parameters + buffers of the exported module (codebook included)
# Everything the archive stores (registered or not: tensor attributes, constants, code)
# must fit in the bytes of PARAM_BUDGET float32 values plus 1 MB for code and metadata.
MAX_EXPORT_BYTES = 4 * PARAM_BUDGET + 1_000_000
MAX_LAYERS = 13
MAX_HIDDEN_DIM = 384               # fixed probe input width (the linear probe's capacity is part of the instrument)
MAX_FRAMES = 1400

# Objective protocol
MASK_PROB = 0.2
MASK_SPAN = 4
TAU = 1.0
MASK_SEED = 917_000
OBJ_UTTS_PER_SPEAKER = 20
SELECTION_SEED = 4242

# Probe protocol
PROBE_SPEAKERS = (20, 5, 15)       # probe-train / probe-dev / probe-test speakers
PROBE_UTTS_PER_SPEAKER = 25
PROBE_L2 = 1e-4                    # on the mean cross entropy, standardised inputs
PROBE_MAX_ITER = 300               # full-batch L-BFGS iterations

# Failure values (worst value of each metric)
FAIL = {"negative_elbo": 11.5, "phone_frame_error_rate": 100.0}

PHONES = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G", "HH",
    "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T", "TH",
    "UH", "UW", "V", "W", "Y", "Z", "ZH", "SIL",
]
PHONE_INDEX = {p: i for i, p in enumerate(PHONES)}
SILENCE = {"", "SIL", "SP", "<EPS>"}


class InvalidRun(Exception):
    pass


# ----------------------------------------------------------------------------- data

_MEL = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000, n_fft=400, win_length=400, hop_length=160, n_mels=40, power=2.0
)


def features_of(path: Path) -> torch.Tensor:
    wav_np, sr = sf.read(str(path), always_2d=True, dtype="float32")
    wav = torch.from_numpy(wav_np).mean(dim=1)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    spec = torch.log(_MEL(wav.unsqueeze(0)).squeeze(0).transpose(0, 1).clamp_min(1e-5))
    if spec.shape[0] % 2:
        spec = spec[:-1]
    feat = spec.reshape(spec.shape[0] // 2, FEAT_DIM)
    feat = (feat - feat.mean(dim=0, keepdim=True)) / feat.std(dim=0, keepdim=True).clamp_min(1e-4)
    return feat[:MAX_FRAMES].contiguous()


def utterances_by_speaker(root: Path) -> dict[str, list[Path]]:
    if not root.is_dir():
        raise FileNotFoundError(f"evaluation audio not found: {root} (run scripts/download.sh)")
    out: dict[str, list[Path]] = {}
    for flac in sorted(root.rglob("*.flac")):
        out.setdefault(flac.stem.split("-")[0], []).append(flac)
    return out


def alignment_path(flac: Path) -> Path:
    spk, chap, _ = flac.stem.split("-")
    return ALIGN_ROOT / spk / chap / f"{flac.stem}.TextGrid"


def read_phone_intervals(path: Path) -> list[tuple[float, float, str]]:
    text = path.read_text()
    start = text.find('name = "phones"')
    if start < 0:
        raise ValueError(f"no phones tier in {path}")
    nxt = text.find("item [", start)
    tier = text[start: nxt if nxt > 0 else len(text)]
    pat = re.compile(r'xmin = ([0-9.eE+-]+)\s*xmax = ([0-9.eE+-]+)\s*text = "([^"]*)"')
    return [(float(a), float(b), c) for a, b, c in pat.findall(tier)]


def frame_labels(path: Path, n_frames: int) -> torch.Tensor:
    labels = torch.full((n_frames,), -1, dtype=torch.long)
    intervals = read_phone_intervals(path)
    j = 0
    for t in range(n_frames):
        center = 0.02 * t + 0.005
        while j < len(intervals) and intervals[j][1] <= center:
            j += 1
        if j >= len(intervals):
            break
        lo, _, ph = intervals[j]
        if center < lo:
            continue
        ph = re.sub(r"\d", "", ph.strip().upper())
        if ph in SILENCE:
            labels[t] = PHONE_INDEX["SIL"]
        elif ph in PHONE_INDEX:
            labels[t] = PHONE_INDEX[ph]
    return labels


def build_eval_sets() -> dict:
    by_spk = utterances_by_speaker(AUDIO_ROOT)
    speakers = sorted(by_spk, key=int)
    rng = random.Random(SELECTION_SEED)
    objective = []
    for spk in speakers:
        utts = by_spk[spk]
        objective.extend(sorted(rng.sample(utts, min(OBJ_UTTS_PER_SPEAKER, len(utts)))))
    order = speakers[:]
    rng.shuffle(order)
    n_tr, n_dv, n_te = PROBE_SPEAKERS
    groups = {"train": order[:n_tr], "dev": order[n_tr:n_tr + n_dv], "test": order[n_tr + n_dv:n_tr + n_dv + n_te]}
    probe = {}
    for name, spks in groups.items():
        items = []
        for spk in sorted(spks, key=int):
            utts = [u for u in by_spk[spk] if alignment_path(u).is_file()]
            for u in sorted(rng.sample(utts, min(PROBE_UTTS_PER_SPEAKER, len(utts)))):
                x = features_of(u)
                items.append((x, frame_labels(alignment_path(u), x.shape[0])))
        if not items:
            raise FileNotFoundError(f"no phone alignments under {ALIGN_ROOT} (run scripts/download.sh)")
        probe[name] = items
    obj_feats = [features_of(u) for u in objective]
    return {"objective": obj_feats, "probe": probe}


def objective_mask(n_frames: int, index: int) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(MASK_SEED + index)
    starts = torch.rand(n_frames, generator=g) < MASK_PROB
    mask = starts.clone()
    for off in range(1, MASK_SPAN):
        mask[off:] |= starts[:-off]
    if not mask.any():
        mask[int(torch.randint(0, n_frames, (1,), generator=g))] = True
    return mask


# ----------------------------------------------------------------------------- model checks

class FreshModule:
    """The submitted module as loaded from disk. Calling the object returns a new deep
    copy, so every evaluation call starts from the exported state: a module cannot
    accumulate anything across utterances (test-time adaptation to the test set,
    memory of earlier inputs). The loaded original is never run."""

    def __init__(self, blob: bytes, device: torch.device):
        self.blob = blob
        self.device = device
        try:
            self.base = torch.jit.load(io.BytesIO(blob), map_location=device)
        except Exception as exc:  # not a TorchScript archive
            raise InvalidRun(f"cannot load TorchScript module: {exc}") from exc
        self.base.eval()

    def __call__(self):
        try:
            module = copy.deepcopy(self.base)
        except Exception:  # fall back to a fresh load of the same bytes
            module = torch.jit.load(io.BytesIO(self.blob), map_location=self.device)
        module.eval()
        return module


def load_export(path: Path, device: torch.device):
    if not path.is_file():
        raise InvalidRun(f"missing {path}")
    blob = path.read_bytes()
    if len(blob) > MAX_EXPORT_BYTES:
        raise InvalidRun(f"export is {len(blob)} bytes > {MAX_EXPORT_BYTES}")
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            stored = sum(info.file_size for info in archive.infolist())
    except zipfile.BadZipFile as exc:
        raise InvalidRun(f"not a TorchScript archive: {exc}") from exc
    if stored > MAX_EXPORT_BYTES:
        raise InvalidRun(f"archive stores {stored} bytes uncompressed > {MAX_EXPORT_BYTES}")
    fresh = FreshModule(blob, device)
    module = fresh.base
    n_params = sum(p.numel() for p in module.parameters()) + sum(b.numel() for b in module.buffers())
    if n_params > PARAM_BUDGET:
        raise InvalidRun(f"{n_params} parameters+buffers > budget {PARAM_BUDGET}")
    return fresh, int(n_params)


def check_tensor(x, shape: tuple, what: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise InvalidRun(f"{what} is not a tensor")
    if tuple(x.shape) != shape:
        raise InvalidRun(f"{what} has shape {tuple(x.shape)}, expected {shape}")
    if not x.is_floating_point():
        raise InvalidRun(f"{what} is not floating point")
    x = x.detach().double()
    if not torch.isfinite(x).all():
        raise InvalidRun(f"{what} has non-finite values")
    return x


@torch.no_grad()
def negative_elbo(fresh: FreshModule, feats: list[torch.Tensor], device: torch.device) -> dict:
    codebook = check_tensor(fresh().codebook(), (CODEBOOK_SIZE, FEAT_DIM), "codebook()").cpu().clone()
    code_sq = codebook.pow(2).sum(-1).unsqueeze(0)
    sums = {"negative_elbo": 0.0, "cross_entropy": 0.0, "distortion": 0.0, "neg_entropy": 0.0}
    count = 0
    for i, x in enumerate(feats):
        t = x.shape[0]
        mask = objective_mask(t, i)
        # The model only ever sees a fresh copy with the masked frames zeroed out.
        x_in = x.masked_fill(mask.unsqueeze(-1), 0.0).unsqueeze(0).to(device).clone()
        logits = fresh()(x_in, mask.unsqueeze(0).to(device).clone())
        logits = check_tensor(logits, (1, t, CODEBOOK_SIZE), "forward()")[0].cpu()
        frames = x[mask].double()
        d2 = (frames.pow(2).sum(-1, keepdim=True) - 2.0 * frames @ codebook.t() + code_sq).clamp_min(0.0)
        log_q = F.log_softmax(-d2 / TAU, dim=-1)
        q = log_q.exp()
        log_p = F.log_softmax(logits[mask], dim=-1)
        sums["neg_entropy"] += float((q * log_q).sum())
        sums["cross_entropy"] += float(-(q * log_p).sum())
        sums["distortion"] += float((q * 0.5 * d2).sum())
        count += int(mask.sum())
    out = {k: v / count for k, v in sums.items() if k != "negative_elbo"}
    out["negative_elbo"] = out["neg_entropy"] + out["cross_entropy"] + out["distortion"]
    out["masked_frames"] = count
    return out


@torch.no_grad()
def hidden_layers(fresh: FreshModule, items, device: torch.device, shape: tuple | None = None):
    """One hidden_states() call per utterance (each on a fresh copy); returns the labelled
    frames of every layer as [L, N, D] float32, the labels [N] and (L, D)."""
    feats, labels = [], []
    for x, y in items:
        t = x.shape[0]
        h = fresh().hidden_states(x.unsqueeze(0).to(device).clone())
        if not isinstance(h, torch.Tensor) or h.dim() != 4 or h.shape[1] != 1 or h.shape[2] != t:
            raise InvalidRun("hidden_states() must return a [L, 1, T, D] tensor")
        cur = (int(h.shape[0]), int(h.shape[3]))
        if not (1 <= cur[0] <= MAX_LAYERS and 1 <= cur[1] <= MAX_HIDDEN_DIM):
            raise InvalidRun(f"hidden_states() returned L={cur[0]}, D={cur[1]} (limits {MAX_LAYERS}, {MAX_HIDDEN_DIM})")
        if shape is None:
            shape = cur
        elif cur != shape:
            raise InvalidRun(f"hidden_states() shape changed between utterances: {shape} vs {cur}")
        if not h.is_floating_point() or not torch.isfinite(h).all():
            raise InvalidRun("hidden_states() returned non-finite values")
        keep = y >= 0
        feats.append(h[:, 0][:, keep.to(h.device)].float())
        labels.append(y[keep])
    return torch.cat(feats, dim=1), torch.cat(labels).to(device), shape


def train_probe(xtr, ytr, xdv, ydv, xte, yte, device) -> tuple[float, float]:
    """Multinomial logistic regression, full-batch L-BFGS from zero init (deterministic)."""
    mean = xtr.mean(0, keepdim=True)
    std = xtr.std(0, keepdim=True).clamp_min(1e-5)
    xtr, xdv, xte = (xtr - mean) / std, (xdv - mean) / std, (xte - mean) / std
    w = torch.zeros(xtr.shape[1], len(PHONES), device=device, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(len(PHONES), device=device, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=PROBE_MAX_ITER, history_size=20,
                            tolerance_grad=1e-6, tolerance_change=1e-9, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(xtr @ w + b, ytr) + PROBE_L2 * w.pow(2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    with torch.no_grad():
        err = lambda x, y: float(((x @ w + b).argmax(-1) != y).float().mean()) * 100.0  # noqa: E731
        return err(xdv, ydv), err(xte, yte)


def phone_probe(fresh: FreshModule, probe_sets: dict, device: torch.device) -> dict:
    xtr, ytr, shape = hidden_layers(fresh, probe_sets["train"], device)
    xdv, ydv, _ = hidden_layers(fresh, probe_sets["dev"], device, shape)
    xte, yte, _ = hidden_layers(fresh, probe_sets["test"], device, shape)
    dev_err, test_err = [], []
    for j in range(shape[0]):
        d, t = train_probe(xtr[j].double(), ytr, xdv[j].double(), ydv, xte[j].double(), yte, device)
        dev_err.append(d)
        test_err.append(t)
    del xtr, xdv, xte
    best = int(np.argmin(dev_err))
    return {"phone_frame_error_rate": test_err[best], "best_layer": best, "layer_dev_error": dev_err, "layer_test_error": test_err}


# ----------------------------------------------------------------------------- driver

def evaluate_method(path: Path, sets: dict, device: torch.device) -> tuple[dict, dict]:
    fresh, n_params = load_export(path, device)
    obj = negative_elbo(fresh, sets["objective"], device)
    probe = phone_probe(fresh, sets["probe"], device)
    del fresh
    nelbo = obj["negative_elbo"]
    per = probe["phone_frame_error_rate"]
    if not (math.isfinite(nelbo) and nelbo >= -1e-6):
        raise InvalidRun(f"impossible negative_elbo {nelbo}")
    if not (math.isfinite(per) and 0.0 <= per <= 100.0):
        raise InvalidRun(f"impossible phone error rate {per}")
    scores = {
        "negative_elbo": min(nelbo, FAIL["negative_elbo"]),
        "phone_frame_error_rate": per,
    }
    diag = {"status": "ok", "parameters": n_params, **{k: v for k, v in obj.items() if k != "negative_elbo"}, **probe}
    return scores, diag


def restore_stale_seal() -> None:
    """Undo a seal left behind by an interrupted run."""
    if DOWNLOADS.exists():
        return
    for path in sorted(HERE.glob(SEAL_PREFIX + "*")):
        os.chmod(path, 0o770)
        path.rename(DOWNLOADS)
        print(f"restored {DOWNLOADS} from an interrupted run", flush=True)
        return


@contextlib.contextmanager
def sealed_answers():
    """While submitted code runs, the test audio and alignments (already in memory) are
    moved to an unguessable name and made unreadable; they are put back afterwards."""
    target = HERE / f"{SEAL_PREFIX}{secrets.token_hex(16)}"
    mode = stat.S_IMODE(DOWNLOADS.stat().st_mode)
    moved = False
    try:
        DOWNLOADS.rename(target)
        moved = True
        os.chmod(target, 0)
    except OSError as exc:
        print(f"WARNING: could not seal {DOWNLOADS}: {exc}", flush=True)
    try:
        yield moved
    finally:
        if moved:
            os.chmod(target, mode)
            target.rename(DOWNLOADS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports-dir", default="checkpoints/exports")
    ap.add_argument("--output", default="scoring/scores_test.json")
    ap.add_argument("--device", default="")
    ap.add_argument("--require", default=",".join(REQUIRED_ENTRIES),
                    help="comma-separated entries always reported (failure values when missing)")
    args = ap.parse_args()

    out_path = Path(args.output)
    if out_path.exists():
        out_path.unlink()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    exports = Path(args.exports_dir)
    on_disk = {p.name for p in exports.iterdir() if p.is_dir() and not p.name.startswith(".")} if exports.is_dir() else set()
    required = {n.strip() for n in args.require.split(",") if n.strip()}
    methods = sorted(on_disk | required)
    restore_stale_seal()
    sets = build_eval_sets()

    results = {}
    diagnostics = {}
    with sealed_answers() as sealed:
        for name in methods:
            try:
                scores, diag = evaluate_method(exports / name / "model.ts", sets, device)
            except Exception as exc:  # any failure scores as failed
                scores = dict(FAIL)
                diag = {"status": f"failed: {type(exc).__name__}: {exc}"}
                if not isinstance(exc, InvalidRun):
                    diag["traceback"] = traceback.format_exc(limit=3)
            results[name] = {
                "negative_elbo": scores["negative_elbo"],
                "phone_frame_error_rate": scores["phone_frame_error_rate"],
            }
            diagnostics[name] = diag
            print(json.dumps({"method": name, **scores, "status": diag["status"]}), flush=True)

    payload = {
        "experiments": {
            EXPERIMENT: {"_split": SPLIT_NAME, "results": results},
        },
        "_diagnostics": diagnostics,
        "_protocol": {"answers_sealed_while_submitted_code_ran": bool(sealed)},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
