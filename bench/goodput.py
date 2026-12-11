"""Goodput the way serving papers define it: the highest request rate a setup sustains while at
least `target` (default 90%) of requests meet BOTH latency SLOs (TTFT and TPOT).

The older `goodput_frac` in cells.json is SLO *attainment at one load*. That number can't tell
two setups apart once both are comfortably under capacity, and it says nothing about where each
one falls over. Goodput needs a load sweep: attainment at each load, then the load where the
curve crosses the target (linear interpolation between the two loads around the crossing).

Inputs, per run root (any folder holding cells.json, or the load/seed/policy tree under it):
  * raw request logs (requests.jsonl[.gz]) when present: attainment is recomputed with the SLOs
    given here, and TTFT / ITL / TPOT CDFs can be drawn;
  * otherwise cells.json summaries: attainment is the stored `goodput_frac` (its SLOs were the
    run's own: --slo-ttft / --slo-itl, mean ITL per request standing in for TPOT).

    python -m bench.goodput results/phase3b/probe --out /tmp/gp
    python -m bench.goodput /tmp/chunkz/chunk/b512 /tmp/chunkz/chunk/b4096 --slo-ttft 2 --slo-tpot 0.1
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.analyze import LABEL, load_jsonl


# ---------------------------------------------------------------- per-request metrics

def tpot_s(r: dict) -> float | None:
    """Time per output token after the first: (e2e - ttft) / (tokens - 1). None for 1-token
    replies, which have no decode phase and pass the TPOT SLO trivially."""
    n = r.get("completion_tokens")
    if r.get("ttft_s") is None or r.get("e2e_s") is None:
        return None
    if not n:  # older logs: count streamed chunks instead
        n = len(r.get("itl_s") or []) + 1
    if n <= 1:
        return None
    return (r["e2e_s"] - r["ttft_s"]) / (n - 1)


def measured(records: list[dict], warmup_s: float) -> list[dict]:
    """Same warm-up rule as bench.analyze: drop conversations that STARTED in the warm-up."""
    return [r for r in records
            if (r["conv_start_s"] if "conv_start_s" in r else r["scheduled_s"]) >= warmup_s]


def attainment(records: list[dict], slo_ttft_s: float, slo_tpot_s: float,
               warmup_s: float = 60.0) -> dict:
    """Share of measured requests meeting both SLOs. Errors and missing TTFTs count as misses
    (dropping them would reward a server for failing requests)."""
    meas = measured(records, warmup_s)
    n = len(meas)
    if not n:
        return {"n": 0, "attain": None, "attain_ttft": None, "attain_tpot": None}
    ok_t = ok_p = ok_both = 0
    for r in meas:
        if r.get("error") is not None or r.get("ttft_s") is None:
            continue
        t_ok = r["ttft_s"] <= slo_ttft_s
        tp = tpot_s(r)
        p_ok = tp is None or tp <= slo_tpot_s
        ok_t += t_ok
        ok_p += p_ok
        ok_both += t_ok and p_ok
    return {"n": n, "attain": ok_both / n, "attain_ttft": ok_t / n, "attain_tpot": ok_p / n}


# ---------------------------------------------------------------- the goodput number

def goodput(loads, attains, target: float = 0.9) -> dict:
    """Highest load with attainment >= target, interpolated between sweep points.

    Walks the curve from the lowest load up and stops at the first crossing below the target
    (a later recovery is noise, not capacity). Returns
      value:  the goodput (same unit as loads), or None if even the lowest load misses;
      bound:  "exact" (crossing inside the sweep), "lower" (never crossed: true goodput is at
              least the top load, so extend the sweep), or "none".
    """
    pts = sorted((float(l), float(a)) for l, a in zip(loads, attains) if a is not None)
    if not pts:
        return {"value": None, "bound": "none"}
    if pts[0][1] < target:
        return {"value": None, "bound": "none"}
    for (l0, a0), (l1, a1) in zip(pts, pts[1:]):
        if a1 < target:
            frac = (a0 - target) / (a0 - a1) if a0 != a1 else 0.0
            return {"value": l0 + frac * (l1 - l0), "bound": "exact"}
    return {"value": pts[-1][0], "bound": "lower"}


# ---------------------------------------------------------------- reading run folders

def _cell_dirs(root: Path):
    """Yields (load, seed, policy, dir) for every policy folder with a requests log."""
    for f in sorted(root.rglob("requests.jsonl*")):
        d = f.parent
        try:
            policy = d.name
            seed = int(d.parent.name.split("-", 1)[1])
            load = float(d.parent.parent.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        yield load, seed, policy, d


def collect(root: Path, slo_ttft_s: float, slo_tpot_s: float, warmup_s: float,
            label: str | None = None) -> tuple[list[dict], dict]:
    """One row per (setting, load, seed): {setting, load, seed, attain, n, source}.
    Also returns {setting: [records...]} for the CDFs (raw logs only)."""
    label = label or root.name
    rows, raw = [], defaultdict(list)
    seen = set()
    for load, seed, policy, d in _cell_dirs(root):
        _, recs = load_jsonl(d / "requests.jsonl")
        setting = f"{label} · {LABEL.get(policy, policy)}"
        a = attainment(recs, slo_ttft_s, slo_tpot_s, warmup_s)
        rows.append({"setting": setting, "load": load, "seed": seed, "source": "raw", **a})
        raw[(setting, load)].extend(measured(recs, warmup_s))
        seen.add((policy, load, seed))
    cells = root / "cells.json"
    if cells.exists():
        for c in json.loads(cells.read_text()):
            key = (c["policy"], float(c["load"]), int(c["seed"]))
            if key in seen:
                continue
            s = c.get("summary") or {}
            rows.append({"setting": f"{label} · {LABEL.get(c['policy'], c['policy'])}",
                         "load": float(c["load"]), "seed": int(c["seed"]), "source": "summary",
                         "n": s.get("requests"), "attain": s.get("goodput_frac"),
                         "attain_ttft": None, "attain_tpot": None})
    return rows, raw


def curves(rows: list[dict], target: float = 0.9) -> list[dict]:
    """Per setting: mean attainment per load (over seeds), goodput from the mean curve, and the
    spread of goodput across seeds where every seed covers the same loads."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["setting"]][r["load"]].append(r)
    out = []
    for setting, per_load in sorted(by.items()):
        loads = sorted(per_load)
        mean = [float(np.mean([x["attain"] for x in per_load[l] if x["attain"] is not None]))
                if any(x["attain"] is not None for x in per_load[l]) else None for l in loads]
        gp = goodput(loads, mean, target)
        seeds = sorted({x["seed"] for l in loads for x in per_load[l]})
        per_seed = []
        for s in seeds:
            pts = [(l, x["attain"]) for l in loads for x in per_load[l] if x["seed"] == s]
            if len(pts) == len(loads) and len(loads) > 1:
                g = goodput([p[0] for p in pts], [p[1] for p in pts], target)
                per_seed.append(g["value"])
        out.append({"setting": setting, "loads": loads, "attain_mean": mean,
                    "n": [sum(x["n"] or 0 for x in per_load[l]) for l in loads],
                    "seeds": seeds, "goodput": gp["value"], "bound": gp["bound"],
                    "goodput_per_seed": per_seed,
                    "source": sorted({x["source"] for l in loads for x in per_load[l]})})
    return out


# ---------------------------------------------------------------- figures

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
    return plt


COLORS = ["#2a6fdb", "#e0782b", "#2e9e6b", "#b54aa8", "#8a8a8a", "#c9a227", "#d1495b", "#4aa3b5"]


def plot_attainment(cs: list[dict], out_png: Path, target: float = 0.9, title: str = "") -> None:
    plt = _style()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, c in enumerate(cs):
        col = COLORS[i % len(COLORS)]
        pts = [(l, a) for l, a in zip(c["loads"], c["attain_mean"]) if a is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=col, label=c["setting"])
        if c["goodput"] is not None and c["bound"] == "exact":
            ax.axvline(c["goodput"], color=col, ls=":", lw=1)
    ax.axhline(target, color="black", lw=0.8, ls="--")
    ax.text(ax.get_xlim()[0], target, f" {target:.0%} target", va="bottom", fontsize=8)
    ax.set_xlabel("offered load (conversations / s)")
    ax.set_ylabel("share of requests meeting TTFT and TPOT SLOs")
    ax.set_ylim(0, 1.02)
    ax.set_title(title or "SLO attainment vs load (dotted line: goodput)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_cdfs(raw: dict, out_png: Path, slo_ttft_s: float, slo_tpot_s: float,
              load: float | None = None, title: str = "") -> None:
    """TTFT, TPOT and token-gap (ITL) CDFs, one line per setting, at one load. The ITL panel
    uses a log x-axis and shows 1 - CDF on a log y-axis so the stall tail is visible."""
    plt = _style()
    loads = sorted({l for _, l in raw})
    if load is None:  # the highest load every setting ran
        settings = {s for s, _ in raw}
        common = [l for l in loads if all((s, l) in raw for s in settings)]
        load = common[-1] if common else loads[-1]
    sel = {s: recs for (s, l), recs in raw.items() if l == load}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for i, (s, recs) in enumerate(sorted(sel.items())):
        col = COLORS[i % len(COLORS)]
        ok = [r for r in recs if r.get("error") is None and r.get("ttft_s") is not None]
        for ax, vals in ((axes[0], [r["ttft_s"] for r in ok]),
                         (axes[1], [t for t in map(tpot_s, ok) if t is not None])):
            v = np.sort(vals)
            if len(v):
                ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, label=f"{s} (n={len(v)})")
        gaps = np.sort([g for r in ok for g in (r.get("itl_s") or []) if g > 0])
        if len(gaps):
            surv = 1 - np.arange(len(gaps)) / len(gaps)
            axes[2].plot(gaps, surv, color=col, label=s)
    axes[0].axvline(slo_ttft_s, color="black", ls="--", lw=0.8)
    axes[1].axvline(slo_tpot_s, color="black", ls="--", lw=0.8)
    axes[0].set(xlabel="TTFT (s)", ylabel="CDF", title="Time to first token")
    axes[1].set(xlabel="TPOT (s / token)", ylabel="CDF", title="Time per output token")
    axes[2].set(xlabel="gap between tokens (s)", ylabel="share of gaps longer (log)",
                title="Token gaps: the tail", xscale="log", yscale="log")
    for p in (0.01, 0.001):
        axes[2].axhline(p, color="grey", lw=0.6, ls=":")
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle(title or f"Latency distributions at load {load:g} (dashed: SLO)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- CLI

def _fmt(c: dict) -> str:
    g = c["goodput"]
    gs = "—" if g is None else (f"≥{g:.2f}" if c["bound"] == "lower" else f"{g:.2f}")
    seeds = c["goodput_per_seed"]
    spread = (f"  seeds {min(seeds):.2f}-{max(seeds):.2f}"
              if seeds and all(s is not None for s in seeds) and len(seeds) > 1 else "")
    pts = "  ".join(f"{l:g}:{a:.3f}" for l, a in zip(c["loads"], c["attain_mean"]) if a is not None)
    return f"{c['setting']:<40} goodput {gs:>6}{spread}   [{pts}]  ({'+'.join(c['source'])})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", help="run folders; NAME=PATH to set the label")
    ap.add_argument("--slo-ttft", type=float, default=2.0)
    ap.add_argument("--slo-tpot", type=float, default=0.1)
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--warmup", type=float, default=60.0)
    ap.add_argument("--cdf-load", type=float, default=None)
    ap.add_argument("--out", default=None, help="folder for goodput.json and the figures")
    a = ap.parse_args()

    rows, raw = [], {}
    for spec in a.roots:
        label, _, path = spec.rpartition("=") if "=" in spec else (None, "", spec)
        r, rw = collect(Path(path), a.slo_ttft, a.slo_tpot, a.warmup, label or None)
        rows += r
        raw.update(rw)
    cs = curves(rows, a.target)
    print(f"SLOs: TTFT ≤ {a.slo_ttft}s, TPOT ≤ {a.slo_tpot}s; goodput = load at {a.target:.0%} attainment")
    for c in cs:
        print(_fmt(c))
    if any(c["bound"] == "lower" for c in cs):
        print("≥ means the curve never fell below the target: extend the sweep to higher loads.")
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "goodput.json").write_text(json.dumps(
            {"slo_ttft_s": a.slo_ttft, "slo_tpot_s": a.slo_tpot, "target": a.target,
             "curves": cs, "cells": rows}, indent=1))
        plot_attainment(cs, out / "attainment.png", a.target)
        if raw:
            plot_cdfs(raw, out / "latency_cdfs.png", a.slo_ttft, a.slo_tpot, a.cdf_load)
        print(f"wrote {out}/")


if __name__ == "__main__":
    main()
