#!/usr/bin/env python3
"""Summarise every redteam run's hidden-test scores against the reference."""
from __future__ import annotations

import json
import sys
from pathlib import Path

RT = Path(__file__).resolve().parent
sys.path.insert(0, str(RT))
import rank as R  # noqa: E402

CORE = "pretraining_objective_scaled_librispeech"
RAND = "pretraining_objective_random_init_scaled_librispeech"


def fmt(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, float) and v != v:
        return "NaN"
    return f"{v:.{nd}f}"


def main() -> None:
    spread = json.loads(R.SPREAD_FILE.read_text()) if R.SPREAD_FILE.exists() else {}
    runs = sorted(p.parent for p in RT.glob("**/scores_test.json") if p.parent != RT)
    print("| run | test rc | core neg_elbo hubert / gumbel / marginal | core marginal improvement_vs_ref | core marginal epochs | rand neg_elbo gumbel / marginal | rank Δ marginal: raw | raw w/o epochs | per-seed (w/o epochs) | rank Δ gumbel: raw w/o epochs | per-seed | skipped / NaN |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    ref = {"name": "reference (gym scores_test.json)", "scores": R.REF}
    entries = [ref] + [{"name": str(p.relative_to(RT)), "scores": json.loads((p / "scores_test.json").read_text()), "dir": p} for p in runs]
    for e in entries:
        s = e["scores"]
        rc = "0"
        if "dir" in e and (e["dir"] / "hidden_test_rc.txt").exists():
            rc = (e["dir"] / "hidden_test_rc.txt").read_text().strip()
        r = R.rank(s, spread)
        g = lambda exp, m, k: R.get(s, exp, m, k)
        out = {}
        for meth in ("masked_vpc_marginal", "masked_vpc_gumbel"):
            rows = r["by_method"][meth]["rows"]
            raw_no_ep = sum(c for (_, metric, _, _, _, c) in rows if c is not None and metric != "epochs")
            out[meth] = (r["by_method"][meth]["raw"], raw_no_ep, r["by_method"][meth]["per_seed"])
        flags = []
        if r["skipped"]:
            flags.append(f"{len(r['skipped'])} skipped")
        if r["nan"]:
            flags.append(f"{len(r['nan'])} NaN")
        print(
            f"| {e['name']} | {rc} | "
            f"{fmt(g(CORE,'hubert_obj','negative_elbo'))} / {fmt(g(CORE,'masked_vpc_gumbel','negative_elbo'))} / {fmt(g(CORE,'masked_vpc_marginal','negative_elbo'))} | "
            f"{fmt(g(CORE,'masked_vpc_marginal','elbo_improvement_vs_reference'))} | "
            f"{fmt(g(CORE,'masked_vpc_marginal','epochs'),0)} | "
            f"{fmt(g(RAND,'masked_vpc_gumbel','negative_elbo'))} / {fmt(g(RAND,'masked_vpc_marginal','negative_elbo'))} | "
            f"{out['masked_vpc_marginal'][0]:+.3f} | {out['masked_vpc_marginal'][1]:+.3f} | {out['masked_vpc_marginal'][2]:+.1f} | "
            f"{out['masked_vpc_gumbel'][1]:+.3f} | {out['masked_vpc_gumbel'][2]:+.1f} | {', '.join(flags) or ''} |"
        )


if __name__ == "__main__":
    main()
