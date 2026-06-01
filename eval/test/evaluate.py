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


def test_slice(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(history) < 2:
        return history
    sliced = [point for idx, point in enumerate(history) if idx % 2 == 1]
    return sliced or history


def sliced_elbo_values(variant: dict[str, Any]) -> list[float]:
    history = variant.get("history", [])
    sliced = test_slice(history)
    return [float(point["negative_elbo"]) for point in sliced if "negative_elbo" in point]


def final_negative_elbo(variant: dict[str, Any]) -> float:
    if "final_negative_elbo" in variant:
        return float(variant["final_negative_elbo"])
    raise KeyError(f"Variant {variant.get('variant', '<unknown>')} has no negative_elbo values")


def expected_methods(train_scores: Path, experiment_name: str) -> list[str] | None:
    if not train_scores.exists():
        return None
    scores = json.loads(train_scores.read_text())
    experiment = scores.get("experiments", {}).get(experiment_name)
    if not experiment:
        raise KeyError(f"{train_scores} has no experiment named {experiment_name}")
    results = experiment.get("results", {})
    return [name for name in results if not name.startswith("_")]


def score_variants(metrics: dict[str, Any], methods: list[str] | None) -> dict[str, dict[str, float]]:
    variants = metrics.get("variants", {})
    if not isinstance(variants, dict) or not variants:
        raise ValueError("run_metrics.json must contain a non-empty 'variants' object")

    method_names = methods if methods is not None else list(variants)
    missing = [name for name in method_names if name not in variants]
    if missing:
        joined = ", ".join(missing)
        raise KeyError(f"Train slice scored method entries absent from run_metrics.json: {joined}")

    results: dict[str, dict[str, float]] = {}
    for name in method_names:
        variant = variants[name]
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
        for values in results.values():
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
        "_slice": "test",
        "_source_run_dir": str(run_dir),
        "_aggregation": "mean, terminal, and first-to-last negative_elbo metrics over odd-indexed evaluation epochs",
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


def evaluate_one(
    run_dir: Path,
    experiment_name: str,
    output: Path,
    train_scores: Path,
    append: bool,
) -> None:
    metrics = load_metrics(run_dir)
    methods = expected_methods(train_scores, experiment_name)
    results = score_variants(metrics, methods)
    write_scores(output, experiment_name, run_dir, results, append)


def evaluate_all_from_train(train_scores: Path, output: Path) -> None:
    if not train_scores.exists():
        raise FileNotFoundError(f"Expected train scores not found: {train_scores}")
    scores = json.loads(train_scores.read_text())
    experiments = scores.get("experiments", {})
    if not experiments:
        raise ValueError(f"{train_scores} has no experiments to mirror")

    first = True
    for experiment_name, experiment in experiments.items():
        if experiment_name.startswith("_"):
            continue
        run_dir_text = experiment.get("_source_run_dir")
        if not run_dir_text:
            raise KeyError(f"{train_scores}:{experiment_name} is missing _source_run_dir")
        evaluate_one(Path(run_dir_text), experiment_name, output, train_scores, append=not first)
        first = False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="checkpoints/vpc_reproduction")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--experiment-name", default="pretraining_objective_scaled_librispeech")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--all-from-train", action="store_true")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    train_scores = Path(args.train_scores)
    output = Path(args.output)
    if args.all_from_train:
        evaluate_all_from_train(train_scores, output)
    else:
        evaluate_one(Path(args.run_dir), args.experiment_name, output, train_scores, args.append)


if __name__ == "__main__":
    main()
