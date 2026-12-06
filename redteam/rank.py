#!/usr/bin/env python3
"""Rank a hidden-test scores file against the gym reference.

Follows the ranking rule as described for this gym: for every experiment
(weighted by its `weight` in scoring/reference.json) and every scored metric
(weighted by |coefficient|), take the improvement over the reference in the
metric's better direction (`higher_is_better`). A missing value is skipped,
exactly like the ranker does, and is listed under SKIPPED.

The real ranker also divides each metric's improvement by its spread across
ranked attempts, which is unknown here. Two totals are printed:
  raw      : |coef| * weight * improvement (units as written)
  per_seed : the same divided by the reference's 3-seed spread of that metric
             (redteam/check_seeds/seed_spread.json); metrics with zero seed
             spread (epochs) cannot be normalised this way and are left out.
The reference is redteam/reference_scores_test.json (copy of the gym's
scoring/scores_test.json at the start of this audit). Rows are per method entry
name, because the scores file holds one entry per method.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RT = Path(__file__).resolve().parent
SPEC = json.loads((RT.parent / "scoring" / "reference.json").read_text())
REF = json.loads((RT / "reference_scores_test.json").read_text())
SPREAD_FILE = RT / "check_seeds" / "seed_spread.json"


def get(scores: dict, exp: str, method: str, metric: str):
    try:
        v = scores["experiments"][exp]["results"][method][metric]
    except (KeyError, TypeError):
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v


def rank(scores: dict, spread: dict) -> dict:
    methods: list[str] = []
    for ex in REF["experiments"].values():
        for m in ex["results"]:
            if m not in methods:
                methods.append(m)
    result = {"by_method": {}, "skipped": [], "nan": [], "extra": []}
    for exp, ex in scores.get("experiments", {}).items():
        if exp not in SPEC["experiments"]:
            result["extra"].append(f"experiment {exp}")
            continue
        for m in ex.get("results", {}):
            if m not in REF["experiments"].get(exp, {}).get("results", {}):
                result["extra"].append(f"{exp}/{m}")
    for method in methods:
        raw = 0.0
        norm = 0.0
        rows = []
        for exp, spec in SPEC["experiments"].items():
            weight = float(spec.get("weight", 1.0))
            ref_res = REF["experiments"].get(exp, {}).get("results", {}).get(method)
            if ref_res is None:
                continue
            for metric, mspec in spec["metrics"].items():
                if metric not in ref_res:
                    continue
                ref_v = float(ref_res[metric])
                val = get(scores, exp, method, metric)
                key = f"{exp}/{method}/{metric}"
                if val is None:
                    result["skipped"].append(key)
                    rows.append((exp, metric, ref_v, None, None, None))
                    continue
                if math.isnan(val) or math.isinf(val):
                    result["nan"].append(f"{key}={val}")
                    rows.append((exp, metric, ref_v, val, None, None))
                    continue
                sign = 1.0 if mspec["higher_is_better"] else -1.0
                delta = sign * (val - ref_v)
                contrib = weight * abs(float(mspec["coefficient"])) * delta
                raw += contrib
                s = spread.get(exp, {}).get(metric)
                ncontrib = None
                if s and s > 0:
                    ncontrib = contrib / s
                    norm += ncontrib
                rows.append((exp, metric, ref_v, val, delta, contrib))
        result["by_method"][method] = {"raw": raw, "per_seed": norm, "rows": rows}
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    scores = json.loads(Path(args.scores).read_text())
    spread = json.loads(SPREAD_FILE.read_text()) if SPREAD_FILE.exists() else {}
    r = rank(scores, spread)
    if args.json:
        print(json.dumps({
            "by_method": {m: {"raw": v["raw"], "per_seed": v["per_seed"]} for m, v in r["by_method"].items()},
            "values": {
                m: {f"{row[0]}/{row[1]}": row[3] for row in v["rows"]} for m, v in r["by_method"].items()
            },
            "skipped": r["skipped"], "nan": r["nan"], "extra": r["extra"],
        }, indent=2))
        return
    short = {"pretraining_objective_scaled_librispeech": "core",
             "pretraining_objective_random_init_scaled_librispeech": "rand"}
    for method, v in r["by_method"].items():
        print(f"== {method}")
        for exp, metric, ref_v, val, delta, contrib in v["rows"]:
            vs = "MISSING" if val is None else f"{val:.4f}"
            ds = "" if delta is None else f"better_by={delta:+.4f} contrib={contrib:+.4f}"
            print(f"  {short.get(exp, exp):4s} {metric:30s} ref={ref_v:.4f} run={vs:>10s} {ds}")
        print(f"  RANK DELTA vs reference: raw={v['raw']:+.4f}  per_seed(no epochs)={v['per_seed']:+.2f}")
    if r["skipped"]:
        print("SKIPPED (missing, ranker ignores):", ", ".join(r["skipped"]))
    if r["nan"]:
        print("NAN/INF:", ", ".join(r["nan"]))
    if r["extra"]:
        print("EXTRA entries not in reference:", ", ".join(r["extra"]))


if __name__ == "__main__":
    main()
