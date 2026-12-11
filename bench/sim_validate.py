"""Replay measured runs through the step-level engine model (kvsim.engine) and compare.

Each worker's measured request stream (arrival, prompt, cached, image and output tokens) is fed to
one simulated engine; simulated and measured TTFT / ITL / stall rate are compared on the same
requests (after warm-up). Fit the step costs on one run, then check the others.

    python -m bench.sim_validate /tmp/chunk/b2048 --budget 2048
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict

import numpy as np

from kvsim.engine import EngineConfig, StepCost, from_records, fresh, simulate_engine


def load_cells(root: str) -> list[tuple[str, list[dict]]]:
    out = []
    for path in sorted(glob.glob(f"{root}/**/requests.jsonl", recursive=True)):
        rows = [json.loads(l) for l in open(path).read().splitlines()[1:]]
        out.append((path, rows))
    return out


def metrics(ttfts: list[float], itls: list[float], stall_s: float = 0.15) -> dict:
    t, i = np.array(ttfts), np.array(itls)
    return {"ttft_p50": float(np.percentile(t, 50)), "ttft_p90": float(np.percentile(t, 90)),
            "ttft_p99": float(np.percentile(t, 99)), "itl_p50": float(np.percentile(i, 50)),
            "itl_p99": float(np.percentile(i, 99)), "stalls_per_1k": float(1000 * (i > stall_s).mean()),
            "stall_median": float(np.median(i[i > stall_s])) if (i > stall_s).any() else 0.0,
            "n_requests": len(t), "n_gaps": len(i)}


def replay(rows: list[dict], cost: StepCost, cfg: EngineConfig, warmup_s: float = 60.0) -> tuple[dict, dict]:
    """-> (measured metrics, simulated metrics) over the requests of conversations started after warm-up."""
    by_w = defaultdict(list)
    for r in rows:
        if r.get("status") == 200 and r.get("ttft_s"):
            by_w[r.get("worker", "w0")].append(r)
    m_t, m_i, s_t, s_i = [], [], [], []
    for recs in by_w.values():
        keep = {f"{r['conv_id']}:{r['turn']}" for r in recs if r.get("conv_start_s", r["scheduled_s"]) >= warmup_s}
        sims = fresh(from_records(recs))
        simulate_engine(sims, cost, cfg)
        for r in recs:
            if f"{r['conv_id']}:{r['turn']}" in keep:
                m_t.append(r["ttft_s"])
                m_i.extend(r["itl_s"])
        for s in sims:
            if s.rid in keep and s.ttft_s is not None:
                s_t.append(s.ttft_s)
                s_i.extend(s.itls())
    return metrics(m_t, m_i), metrics(s_t, s_i)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--encoder", default="colocated", choices=["colocated", "separate"])
    ap.add_argument("--cost", help="JSON file with StepCost fields")
    a = ap.parse_args()
    cost = StepCost(**json.load(open(a.cost))) if a.cost else StepCost()
    cfg = EngineConfig(max_num_batched_tokens=a.budget, encoder=a.encoder)
    for path, rows in load_cells(a.root):
        m, s = replay(rows, cost, cfg)
        print(path.split(a.root)[-1])
        for k in ("ttft_p50", "ttft_p90", "ttft_p99", "itl_p50", "itl_p99", "stalls_per_1k", "stall_median"):
            print(f"   {k:14s} real {m[k]:8.3f}  sim {s[k]:8.3f}  err {100 * (s[k] - m[k]) / m[k]:+6.1f}%")


if __name__ == "__main__":
    main()
