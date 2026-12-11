"""Fit the step-level engine model's costs to measured runs (coordinate search in log space).

Loss = sum over training cells of squared log errors of TTFT p50/p90/p99, ITL p50/p99 and stalls
per 1k tokens. Fit on few cells, then check held-out cells with bench.sim_validate.

    python -m bench.sim_fit /tmp/chunk/b2048:2048 /tmp/chunk/b512:512 --out calibration/results/step_cost_t4.json
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, replace

from kvsim.engine import EngineConfig, StepCost

from .sim_validate import load_cells, replay

KEYS = ("ttft_p50", "ttft_p90", "ttft_p99", "itl_p50", "itl_p99", "stalls_per_1k", "stall_median")
FIT = ("base_s", "per_decode_s", "per_ctx_token_s", "per_prefill_token_s", "attn_s",
       "encoder_per_image_token_s", "ttft_overhead_s")


def loss(cost: StepCost, cells) -> float:
    """cells: list of (rows, EngineConfig)."""
    total = 0.0
    for rows, cfg in cells:
        m, s = replay(rows, cost, cfg)
        total += sum(math.log(max(s[k], 1e-6) / max(m[k], 1e-6)) ** 2 for k in KEYS)
    return total


def fit(cells, start: StepCost, rounds: int = 4, fields=FIT) -> tuple[StepCost, float]:
    best, best_l = start, loss(start, cells)
    for rnd in range(rounds):
        step = 2.0 ** (1.0 / (rnd + 1))          # x2, x1.41, x1.26, x1.19
        for f in fields:
            improved = True
            while improved:
                improved = False
                for mult in (step, 1 / step):
                    cand = replace(best, **{f: getattr(best, f) * mult})
                    l = loss(cand, cells)
                    if l < best_l - 1e-9:
                        best, best_l, improved = cand, l, True
                        break
        print(f"round {rnd + 1}: loss {best_l:.4f}", flush=True)
    return best, best_l


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", help="run folders to fit on, each as PATH:BUDGET "
                    "(the run's max_num_batched_tokens; default 2048)")
    ap.add_argument("--encoder", default="colocated", choices=["colocated", "separate"])
    ap.add_argument("--start", help="StepCost JSON to start from (and keep fields not fitted)")
    ap.add_argument("--fields", default=",".join(FIT))
    ap.add_argument("--out")
    a = ap.parse_args()
    cells = []
    for spec in a.roots:
        root, _, budget = spec.partition(":")
        cfg = EngineConfig(max_num_batched_tokens=int(budget or 2048), encoder=a.encoder)
        cells += [(rows, cfg) for _, rows in load_cells(root)]
    start = StepCost(**json.load(open(a.start))) if a.start else StepCost()
    best, l = fit(cells, start, fields=tuple(a.fields.split(",")))
    print(json.dumps(asdict(best), indent=1))
    if a.out:
        json.dump(asdict(best), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
