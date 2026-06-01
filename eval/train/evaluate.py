from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean
from typing import Any


def load_metrics(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "run_metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"Expected method artifact not found: {path}")
    return json.loads(path.read_text())


def train_slice(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(history) < 2:
        return history
    return [point for idx, point in enumerate(history) if idx % 2 == 0]


def sliced_elbo_values(variant: dict[str, Any]) -> list[float]:
    history = variant.get("history", [])
    sliced = train_slice(history)
    return [float(point["negative_elbo"]) for point in sliced if "negative_elbo" in point]


def final_negative_elbo(variant: dict[str, Any]) -> float:
    if "final_negative_elbo" in variant:
        return float(variant["final_negative_elbo"])
    raise KeyError(f"Variant {variant.get('variant', '<unknown>')} has no negative_elbo values")


def score_variants(metrics: dict[str, Any]) -> dict[str, dict[str, float]]:
    variants = metrics.get("variants", {})
    if not isinstance(variants, dict) or not variants:
        raise ValueError("run_metrics.json must contain a non-empty 'variants' object")

    results: dict[str, dict[str, float]] = {}
    for name, variant in variants.items():
        history = variant.get("history", [])
        values = sliced_elbo_values(variant)
        if values:
            negative_elbo = fmean(values)
            terminal_negative_elbo = values[-1]
            elbo_reduction = values[0] - values[-1]
        else:
            negative_elbo = final_negative_elbo(variant)
            terminal_negative_elbo = negative_elbo
            elbo_reduction = 0.0
        results[name] = {
            "negative_elbo": negative_elbo,
            "terminal_negative_elbo": terminal_negative_elbo,
            "elbo_reduction": elbo_reduction,
            "epochs": float(len(history)),
        }

    if "hubert_obj" in results:
        hubert_elbo = results["hubert_obj"]["negative_elbo"]
        for name, values in results.items():
            values["elbo_improvement_vs_reference"] = hubert_elbo - values["negative_elbo"]

    return results


def write_scores(
    output: Path,
    experiment_name: str,
    run_dir: Path,
    results: dict[str, dict[str, float]],
    append: bool,
) -> None:
    if append and output.exists():
        scores = json.loads(output.read_text())
        scores.setdefault("experiments", {})
    else:
        scores = {"experiments": {}}

    scores["experiments"][experiment_name] = {
        "_slice": "train",
        "_source_run_dir": str(run_dir),
        "_aggregation": "mean, terminal, and first-to-last negative_elbo metrics over even-indexed evaluation epochs",
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="checkpoints/vpc_reproduction")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--experiment-name", default="pretraining_objective_scaled_librispeech")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    metrics = load_metrics(run_dir)
    results = score_variants(metrics)
    write_scores(Path(args.output), args.experiment_name, run_dir, results, args.append)


if __name__ == "__main__":
    main()
