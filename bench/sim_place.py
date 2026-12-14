"""Where should a new image go? Replay a measured VisionArena run through N simulated engines with
online routing, so placement policies see each engine's live state.

A conversation's first turn is placed by the policy; later turns stay on that worker (their prefix
and image are cached there). Policies for the first turn:
  least_loaded  smallest backlog of queued prefill + encoder seconds (what session affinity does);
                ties go to the worker with fewer requests in flight
  least_requests fewest requests in flight (decoding + queued)
  stall_aware   backlog + alpha * encoder seconds of this image * requests decoding there
                (the decode stall the new image would cause, summed over the streams it hits)
  round_robin   every request alternates, follow-ups included (lose their cache, re-encode)

    python -m bench.sim_place CELL_DIR --load0 1.5 --loads 1.2 1.5 1.8 2.1 --alpha 0 0.5 1 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.analyze import load_jsonl
from bench.goodput import goodput
from kvsim.engine import Engine, EngineConfig, SimRequest, StepCost, encoder_s


def requests(rows: list[dict], k: float) -> list[tuple[SimRequest, int, int, int]]:
    """-> (request, conv_id, turn, conversation image tokens), arrivals scaled by k."""
    img_of = {}
    for r in rows:
        if r["turn"] == 0:
            img_of[r["conv_id"]] = (r.get("mm_tokens") or {}).get("image", 0)
    out = []
    for r in rows:
        if r.get("status") != 200 or not r.get("ttft_s"):
            continue
        img = img_of.get(r["conv_id"], (r.get("mm_tokens") or {}).get("image", 0))
        out.append((SimRequest(rid=f"{r['conv_id']}:{r['turn']}", arrival_s=r["sent_s"] * k,
                               prompt_tokens=r["prompt_tokens"], cached_tokens=r.get("cached_tokens") or 0,
                               image_tokens=img if r["turn"] == 0 else 0,
                               output_tokens=max(1, r.get("completion_tokens") or 1)),
                    r["conv_id"], r["turn"], img))
    return sorted(out, key=lambda x: x[0].arrival_s)


def cap_image(req: SimRequest, img: int, cap: int) -> int:
    """Downscale this turn's image to at most `cap` tokens (prompt shrinks by the same amount)."""
    cut = max(0, img - cap)
    req.prompt_tokens -= cut
    if req.image_tokens:
        req.image_tokens -= cut
    req.cached_tokens = min(req.cached_tokens, req.prompt_tokens - 1)
    return img - cut


def run(rows, k, policy, alpha, n_workers, cost, cfg, slo_ttft, slo_tpot, warmup_s,
        cap=0, adaptive_s=None, adaptive_dec=None):
    engines = [Engine(cost, cfg) for _ in range(n_workers)]
    home: dict[int, int] = {}
    rr = 0
    reqs = requests(rows, k)
    capped: dict[int, int] = {}                 # conv -> image tokens it was served at
    n_capped = 0
    for req, conv, turn, img in reqs:
        for e in engines:                      # bring every engine up to this arrival
            while e.busy() and e.t < req.arrival_s:
                e.step()
            e.t = max(e.t, req.arrival_s) if not e.busy() else e.t
        if policy == "round_robin":
            w = rr % n_workers
            rr += 1
            if turn > 0 and home.get(conv) != w:   # lost its cache: full prefill, re-encode
                req.cached_tokens, req.image_tokens = 0, img
            home[conv] = w
        elif turn > 0 and conv in home:
            w = home[conv]
        else:
            enc = encoder_s(cost, img)
            a = alpha if policy == "stall_aware" else 0.0
            inflight = [len(e.running) + len(e.waiting) + len(e.pending) for e in engines]
            if policy == "least_requests":
                score = inflight
            else:
                score = [e.backlog_s() + a * enc * e.n_decoding() for e in engines]
            w = min(range(n_workers), key=lambda i: (round(score[i], 6), inflight[i]))
            home[conv] = w
        if cap and img:
            # a conversation keeps the resolution its first turn got (its prefix is cached that way)
            if turn == 0 or conv not in capped:
                if adaptive_dec is not None:
                    tight = engines[w].n_decoding() >= adaptive_dec
                else:
                    tight = adaptive_s is None or engines[w].backlog_s() + encoder_s(cost, img) > adaptive_s
                capped[conv] = cap if tight else img
                n_capped += capped[conv] < img
            cap_image(req, img, capped[conv])
        req.ready_s = req.arrival_s
        engines[w].add(req)
    for e in engines:
        while e.busy():
            e.step()
    good = n = 0
    ttfts, gaps = [], []
    for req, conv, turn, img in reqs:
        if req.arrival_s < warmup_s * min(1.0, k):
            continue
        n += 1
        if req.ttft_s is None:
            continue
        ttfts.append(req.ttft_s)
        gaps.extend(req.itls())
        t = req.token_times
        tpot = (t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else 0.0
        good += req.ttft_s <= slo_ttft and tpot <= slo_tpot
    g = np.array(gaps)
    return {"attain": good / n, "capped_frac": n_capped / max(1, len(capped)), "ttft_p90": float(np.percentile(ttfts, 90)),
            "itl_p99": float(np.percentile(g, 99)), "stalls_per_1k": float(1000 * (g > 0.15).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+", help="folders holding requests.jsonl (one per seed)")
    ap.add_argument("--load0", type=float, required=True)
    ap.add_argument("--loads", type=float, nargs="+", default=[1.2, 1.5, 1.8, 2.1, 2.4])
    ap.add_argument("--alpha", type=float, nargs="*", default=[0.5, 1.0, 2.0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--cost", default="calibration/results/step_cost_t4.json")
    ap.add_argument("--slo-ttft", type=float, default=2.0)
    ap.add_argument("--slo-tpot", type=float, default=0.1)
    ap.add_argument("--warmup", type=float, default=60.0)
    ap.add_argument("--caps", type=int, nargs="*", default=[],
                    help="also run least_loaded with images capped at these token counts")
    ap.add_argument("--adaptive", type=float, nargs="*", default=[],
                    help="with --caps: cap only when the worker's backlog + this encode exceeds these seconds")
    ap.add_argument("--adaptive-dec", type=int, nargs="*", default=[],
                    help="with --caps: cap only when at least this many requests are decoding on the worker")
    ap.add_argument("--policies", nargs="*", help="only these policy names")
    ap.add_argument("--out")
    a = ap.parse_args()
    cost = StepCost(**json.loads(Path(a.cost).read_text()))
    cfg = EngineConfig(max_num_batched_tokens=a.budget)
    rows = [load_jsonl(Path(c) / "requests.jsonl")[1] for c in a.cells]
    settings = [("round_robin", 0.0, 0, None, None), ("least_requests", 0.0, 0, None, None), ("least_loaded", 0.0, 0, None, None)]
    settings += [("stall_aware", x, 0, None, None) for x in a.alpha]
    settings += [("least_loaded", 0.0, c, None, None) for c in a.caps]
    settings += [("least_loaded", 0.0, c, s, None) for c in a.caps for s in a.adaptive]
    settings += [("least_loaded", 0.0, c, None, d) for c in a.caps for d in a.adaptive_dec]
    out = {}
    for pol, alpha, cap, adapt, adec in settings:
        name = pol if pol != "stall_aware" else f"stall_aware_a{alpha:g}"
        if cap:
            name += f"_cap{cap}" + (f"_if>{adapt:g}s" if adapt is not None else "")
            name += f"_if{adec}dec" if adec is not None else ""
        if a.policies and name not in a.policies and pol not in a.policies:
            continue
        curve = []
        for L in a.loads:
            pts = [run(r, a.load0 / L, pol, alpha, a.workers, cost, cfg, a.slo_ttft, a.slo_tpot, a.warmup,
                       cap, adapt, adec) for r in rows]
            curve.append({"load": L, **{m: float(np.mean([p[m] for p in pts])) for m in pts[0]}})
        gp = goodput([c["load"] for c in curve], [c["attain"] for c in curve], 0.9)
        out[name] = {"curve": curve, "goodput": gp}
        pts = "  ".join(f"{c['load']:.1f}:{c['attain']:.3f}/{c['itl_p99']:.2f}s/{c['capped_frac']:.0%}" for c in curve)
        print(f"{name:<28} goodput {gp['value']!s:>6} ({gp['bound']})   load:attain/itl_p99/capped  {pts}")
    if a.out:
        Path(a.out).write_text(json.dumps({"args": vars(a), "policies": out}, indent=1))


if __name__ == "__main__":
    main()
