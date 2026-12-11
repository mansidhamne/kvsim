"""Predict the SLO-attainment curve (and so goodput) of a setup from ONE measured cell, using the
step-level engine model, so GPU sweeps can be spent around the knee instead of guessing loads.

How: take the measured per-worker request streams at load L0 (same routing, same cache hits, same
prompts and reply lengths), compress or stretch every arrival time by L0 / L to get load L, replay
through kvsim.engine, and score each request against TTFT and TPOT SLOs.

Assumptions: cache hits and routing stay as measured (true for round-robin
and session-affinity; cache pressure at higher load is not modelled), and follow-up turns scale
with the arrival rate (the loadgen scales think time the same way).

    python -m bench.sim_sweep CELL_DIR --load0 1.2 --loads 0.6 0.9 1.2 1.5 1.8 2.4
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from bench.analyze import load_jsonl
from bench.goodput import goodput
from kvsim.engine import EngineConfig, StepCost, from_records, fresh, simulate_engine


def sim_attainment(records: list[dict], load0: float, load: float, cost: StepCost,
                   cfg: EngineConfig, slo_ttft_s: float, slo_tpot_s: float,
                   warmup_s: float = 60.0) -> dict:
    k = load0 / load
    by_w = defaultdict(list)
    for r in records:
        if r.get("status") == 200 and r.get("ttft_s"):
            by_w[r.get("worker", "w0")].append(r)
    good = n = 0
    ttfts, gaps = [], []
    for recs in by_w.values():
        keep = {f"{r['conv_id']}:{r['turn']}" for r in recs
                if r.get("conv_start_s", r["scheduled_s"]) * k >= warmup_s * min(1.0, k)}
        sims = [replace(s, arrival_s=s.arrival_s * k) for s in fresh(from_records(recs))]
        simulate_engine(sims, cost, cfg)
        for s in sims:
            if s.rid not in keep:
                continue
            n += 1
            if s.ttft_s is None:
                continue
            ttfts.append(s.ttft_s)
            it = s.itls()
            gaps.extend(it)
            tpot = (s.token_times[-1] - s.token_times[0]) / (len(s.token_times) - 1) if len(s.token_times) > 1 else 0
            good += s.ttft_s <= slo_ttft_s and tpot <= slo_tpot_s
    g = np.array(gaps) if gaps else np.zeros(1)
    return {"load": load, "n": n, "attain": good / n if n else None,
            "ttft_p90": float(np.percentile(ttfts, 90)) if ttfts else None,
            "itl_p99": float(np.percentile(g, 99))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+", help="policy folders holding requests.jsonl[.gz]")
    ap.add_argument("--load0", type=float, required=True, help="load the cells were measured at")
    ap.add_argument("--loads", type=float, nargs="+", default=[0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4])
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--encoder", default="colocated", choices=["colocated", "separate"])
    ap.add_argument("--offload-min", type=int, default=0,
                    help="separate encoder: only images with at least this many tokens go to it")
    ap.add_argument("--cost", default="calibration/results/step_cost_t4.json")
    ap.add_argument("--slo-ttft", type=float, default=2.0)
    ap.add_argument("--slo-tpot", type=float, default=0.1)
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--warmup", type=float, default=60.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cost = StepCost(**json.loads(Path(a.cost).read_text()))
    cfg = EngineConfig(max_num_batched_tokens=a.budget, encoder=a.encoder, offload_min_tokens=a.offload_min)
    recs = []
    for c in a.cells:
        _, rows = load_jsonl(Path(c) / "requests.jsonl")
        recs.append(rows)
    curve = []
    for L in a.loads:
        pts = [sim_attainment(r, a.load0, L, cost, cfg, a.slo_ttft, a.slo_tpot, a.warmup) for r in recs]
        att = [p["attain"] for p in pts if p["attain"] is not None]
        curve.append({"load": L, "attain": float(np.mean(att)) if att else None,
                      "ttft_p90": float(np.mean([p["ttft_p90"] for p in pts if p["ttft_p90"]])),
                      "itl_p99": float(np.mean([p["itl_p99"] for p in pts]))})
        print(f"load {L:4.2f}  attain {curve[-1]['attain']:.3f}  ttft_p90 {curve[-1]['ttft_p90']:.2f}s  itl_p99 {curve[-1]['itl_p99']:.3f}s")
    gp = goodput([c["load"] for c in curve], [c["attain"] for c in curve], a.target)
    print(f"predicted goodput: {gp['value']} ({gp['bound']})")
    if a.out:
        Path(a.out).write_text(json.dumps({"args": vars(a), "curve": curve, "goodput": gp}, indent=1))


if __name__ == "__main__":
    main()
