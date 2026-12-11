"""Attribute decode stalls (inter-token gaps above a threshold) to what the same GPU was prefilling.

For every streamed token gap > `--threshold` s, look at the other requests on the same worker whose
prefill window (sent -> first token) overlaps the gap, and classify the gap:
  image   at least one overlapping request carries uncached images (its vision encoder must run)
  text    only text-only (or cached-image) prefills overlap
  none    nothing was prefilling on that GPU
A control samples ordinary gaps (< 50 ms) the same way, so the image share of stalls can be compared
with its base rate. Also bins stall length by the largest overlapping image's token count.

    python -m bench.itl_stalls /tmp/chunk --out results/chunk_sweep/itl_stalls.png
Input: phase3b run folders (requests.jsonl per cell), one sub-folder per setting (e.g. b512, b4096).
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

BINS = ((0, 400, "<400"), (400, 800, "400-800"), (800, 1600, "800-1600"), (1600, 10**9, "1600+"))


def _requests(path: str) -> list[dict]:
    rows = [json.loads(l) for l in open(path).read().splitlines()[1:]]
    return [r for r in rows if r.get("status") == 200 and r.get("ttft_s")]


def _prefills(reqs: list[dict]) -> list[tuple[float, float, int, int]]:
    out = []
    for q in reqs:
        cached = q.get("cached_tokens") or 0
        img = (q.get("mm_tokens") or {}).get("image", 0)
        new_img = img if cached == 0 else 0          # follow-ups reuse the cached image prefix
        new_txt = max(0, q["prompt_tokens"] - cached - new_img)
        out.append((q["sent_s"], q["sent_s"] + q["ttft_s"], new_img, new_txt))
    return out


def analyze(setting_dir: str, threshold: float = 0.15, control_frac: float = 0.05, seed: int = 0) -> dict:
    rng = random.Random(seed)
    kinds, ctrl, by_bin = defaultdict(list), defaultdict(int), defaultdict(list)
    n_tokens = 0
    for path in glob.glob(f"{setting_dir}/**/requests.jsonl", recursive=True):
        by_worker = defaultdict(list)
        for r in _requests(path):
            by_worker[r["worker"]].append(r)
        for reqs in by_worker.values():
            pre = _prefills(reqs)
            for r in reqs:
                t = r["sent_s"] + r["ttft_s"]
                for g in r["itl_s"]:
                    n_tokens += 1
                    stall, sample = g > threshold, g < 0.05 and rng.random() < control_frac
                    if stall or sample:
                        ov = [p for p in pre if p[0] < t + g and p[1] > t]
                        k = "image" if any(p[2] for p in ov) else "text" if any(p[3] for p in ov) else "none"
                        if stall:
                            kinds[k].append(g)
                            if k == "image":
                                m = max(p[2] for p in ov if p[2])
                                by_bin[next(lbl for lo, hi, lbl in BINS if lo <= m < hi)].append(g)
                        else:
                            ctrl[k] += 1
                    t += g
    n_stalls = sum(len(v) for v in kinds.values())
    n_ctrl = sum(ctrl.values())
    return {
        "tokens": n_tokens, "stalls": n_stalls, "stalls_per_1k_tokens": 1000 * n_stalls / max(1, n_tokens),
        "stall_share": {k: len(v) / n_stalls for k, v in kinds.items()},
        "stall_median_s": {k: st.median(v) for k, v in kinds.items()},
        "control_share": {k: v / n_ctrl for k, v in ctrl.items()},
        "image_stall_median_s_by_image_tokens": {k: st.median(v) for k, v in by_bin.items()},
        "image_stall_n_by_image_tokens": {k: len(v) for k, v in by_bin.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder with one sub-folder per setting")
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument("--out", help="figure path (.png); the JSON goes next to it")
    a = ap.parse_args()
    res = {Path(d).name: analyze(d, a.threshold) for d in sorted(glob.glob(f"{a.root}/*/"))
           if glob.glob(f"{d}/**/requests.jsonl", recursive=True)}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
        plot(res, a.out)


def plot(res: dict, out: str) -> None:
    import matplotlib.pyplot as plt
    names = sorted(res, key=lambda s: int("".join(c for c in s if c.isdigit()) or 0))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    labels = [lbl for _, _, lbl in BINS if any(lbl in res[n]["image_stall_median_s_by_image_tokens"] for n in names)]
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        med = res[n]["image_stall_median_s_by_image_tokens"]
        a1.bar([j + i * w for j in range(len(labels))], [med.get(l, 0) for l in labels], w, label=n)
    a1.set_xticks([j + w * (len(names) - 1) / 2 for j in range(len(labels))], labels)
    a1.set_xlabel("largest uncached image on the GPU (tokens)")
    a1.set_ylabel("median stall (s)")
    a1.set_title("Median decode stall by image size", fontsize=11)
    a1.legend(title="setting", fontsize=8)
    n0 = names[0]
    cats = ["image", "text", "none"]
    a2.bar([0, 1, 2], [100 * res[n0]["stall_share"].get(c, 0) for c in cats], 0.4, label="stalls > 150 ms")
    a2.bar([0.4, 1.4, 2.4], [100 * res[n0]["control_share"].get(c, 0) for c in cats], 0.4, label="normal gaps")
    a2.set_xticks([0.2, 1.2, 2.2], ["image prefill", "text-only prefill", "no prefill"])
    a2.set_ylabel("% of gaps")
    a2.set_title(f"What the GPU was prefilling ({n0})")
    a2.legend(fontsize=8)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main()
