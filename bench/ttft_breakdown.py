"""Where does time-to-first-token go? Splits the client-measured TTFT of every cell into
  encoder instance (E+PD only: its end-to-end request time = encode + embedding write),
  queue      (waiting in the LLM worker's scheduler),
  prefill    (first scheduled -> first token: in colocated mode this includes the vision encoder),
  other      (client TTFT minus the above: HTTP, proxy hops, image download/preprocessing),
from vLLM's own per-request histograms (deltas of /metrics between the start and end of a cell,
saved by deploy.phase3b as metrics_before.json / metrics_after.json).

Server histograms count every request in the cell, warm-up included, so the client side here
uses every request too (not the warm-up-filtered numbers of bench.analyze).

    python -m bench.ttft_breakdown colocated=/path/run1 split=/path/run2 --out breakdown.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.analyze import LABEL, load_jsonl

HISTS = {
    "ttft": "vllm:time_to_first_token_seconds",
    "queue": "vllm:request_queue_time_seconds",
    "prefill": "vllm:request_prefill_time_seconds",
    "decode": "vllm:request_decode_time_seconds",
    "e2e": "vllm:e2e_request_latency_seconds",
}
_LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)')
_LE = re.compile(r'le="([^"]+)"')


def parse_hist(text: str, name: str) -> dict:
    """{'sum', 'count', 'buckets': [(le, cumulative count)]}, summed over label sets."""
    s = c = 0.0
    buckets: dict[float, float] = defaultdict(float)
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        metric, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        if metric == name + "_sum":
            s += val
        elif metric == name + "_count":
            c += val
        elif metric == name + "_bucket":
            le = _LE.search(labels)
            if le:
                buckets[float(le.group(1))] += val
    return {"sum": s, "count": c, "buckets": sorted(buckets.items())}


def hist_delta(a: dict, b: dict) -> dict:
    bb = dict(b["buckets"])
    return {"sum": a["sum"] - b["sum"], "count": a["count"] - b["count"],
            "buckets": [(le, v - bb.get(le, 0.0)) for le, v in a["buckets"]]}


def hist_quantile(h: dict, q: float) -> float | None:
    """Linear interpolation inside the bucket that holds the q-quantile (Prometheus-style)."""
    n = h["count"]
    if n <= 0 or not h["buckets"]:
        return None
    target, prev_le, prev_c = q * n, 0.0, 0.0
    for le, c in h["buckets"]:
        if c >= target:
            if math.isinf(le):
                return prev_le
            frac = (target - prev_c) / (c - prev_c) if c > prev_c else 0.0
            return prev_le + frac * (le - prev_le)
        prev_le, prev_c = le, c
    return prev_le


def summarize(h: dict) -> dict:
    return {"n": int(h["count"]), "mean": h["sum"] / h["count"] if h["count"] > 0 else None,
            "p50": hist_quantile(h, 0.5), "p90": hist_quantile(h, 0.9)}


def cell_breakdown(cell_dir: Path) -> dict | None:
    b, a = cell_dir / "metrics_before.json", cell_dir / "metrics_after.json"
    if not (a.exists() and b.exists()):
        return None
    before, after = json.loads(b.read_text()), json.loads(a.read_text())
    out = {"llm": {}, "encoder": {}}
    for key, text in after.items():
        side = "encoder" if key.endswith("/metrics_encoder") else "llm"
        # a plain vLLM worker answers /metrics_encoder with its own /metrics (prefix route);
        # an encoder-only instance never decodes, so decode time tells the two apart
        if side == "encoder" and hist_delta(parse_hist(text, HISTS["decode"]),
                                            parse_hist(before.get(key, ""), HISTS["decode"]))["sum"] > 0:
            continue
        for short, name in HISTS.items():
            d = hist_delta(parse_hist(text, name), parse_hist(before.get(key, ""), name))
            acc = out[side].setdefault(short, {"sum": 0.0, "count": 0.0, "buckets": defaultdict(float)})
            acc["sum"] += d["sum"]
            acc["count"] += d["count"]
            for le, v in d["buckets"]:
                acc["buckets"][le] += v
    res = {}
    for side, hs in out.items():
        for short, h in hs.items():
            h = {"sum": h["sum"], "count": h["count"], "buckets": sorted(h["buckets"].items())}
            if h["count"] > 0:
                res[f"{side}_{short}"] = summarize(h)
    _, recs = load_jsonl(cell_dir / "requests.jsonl")
    ttft = [r["ttft_s"] for r in recs if r.get("error") is None and r.get("ttft_s") is not None]
    res["client_ttft"] = {"n": len(ttft), "mean": float(np.mean(ttft)) if ttft else None,
                          "p50": float(np.percentile(ttft, 50)) if ttft else None,
                          "p90": float(np.percentile(ttft, 90)) if ttft else None}
    m = lambda k: (res.get(k) or {}).get("mean") or 0.0
    enc = m("encoder_e2e")
    parts = {"encoder_instance": enc, "queue": m("llm_queue"), "prefill": m("llm_prefill")}
    parts["other"] = res["client_ttft"]["mean"] - sum(parts.values()) if ttft else None
    res["parts_mean_s"] = parts
    return res


def collect(root: Path, label: str) -> list[dict]:
    rows = []
    for req in sorted(root.rglob("requests.jsonl*")):
        d = req.parent
        try:
            load = float(d.parent.parent.name.split("-", 1)[1])
            seed = int(d.parent.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        br = cell_breakdown(d)
        if br:
            rows.append({"setting": f"{label} · {LABEL.get(d.name, d.name)}", "load": load, "seed": seed, **br})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", help="NAME=PATH")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    for spec in a.roots:
        label, _, path = spec.partition("=") if "=" in spec else (Path(spec).name, "", spec)
        rows += collect(Path(path), label)
    print(f"{'setting':<34} {'load':>4} {'seed':>4} | client TTFT | encoder  queue  prefill  other  (mean s)")
    for r in sorted(rows, key=lambda r: (r["setting"], r["load"], r["seed"])):
        p = r["parts_mean_s"]
        f = lambda v: f"{v:6.3f}" if v is not None else "   -  "
        print(f"{r['setting']:<34} {r['load']:4g} {r['seed']:4d} |   {f(r['client_ttft']['mean'])}    | "
              f"{f(p['encoder_instance'])} {f(p['queue'])} {f(p['prefill'])} {f(p['other'])}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
