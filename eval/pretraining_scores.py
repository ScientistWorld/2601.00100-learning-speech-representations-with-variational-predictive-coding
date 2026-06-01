from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_metrics(run_dir: Path) -> dict:
    path = run_dir / "run_metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"Expected method artifact not found: {path}")
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="checkpoints/vpc_reproduction")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    metrics = load_metrics(Path(args.run_dir))
    variants = metrics["variants"]
    results = {}
    for name in ["hubert_obj", "masked_vpc_gumbel", "masked_vpc_marginal"]:
        if name in variants:
            results[name] = {
                "negative_elbo": variants[name]["final_negative_elbo"],
                "epochs": len(variants[name]["history"]),
            }
    if "hubert_obj" in results and "masked_vpc_gumbel" in results:
        results["masked_vpc_gumbel"]["elbo_improvement_vs_hubert"] = (
            results["hubert_obj"]["negative_elbo"] - results["masked_vpc_gumbel"]["negative_elbo"]
        )
        results["hubert_obj"]["elbo_improvement_vs_hubert"] = 0.0
    if "hubert_obj" in results and "masked_vpc_marginal" in results:
        results["masked_vpc_marginal"]["elbo_improvement_vs_hubert"] = (
            results["hubert_obj"]["negative_elbo"] - results["masked_vpc_marginal"]["negative_elbo"]
        )

    scores = {
        "experiments": {
            "pretraining_objective_scaled_librispeech": {
                "results": results,
            }
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
