"""CPU only: detect text lines at near-full resolution in the images deploy.resolution_quality
evaluated (same datasets, same order) and in VisionArena, and save per image its size and the
height of every text line. Joined with items.json, this tests a legibility rule: protect an image
only if downscaling would shrink its text below a readable height.

Saves sizes and heights only, never images or text.

    python -m deploy.text_legibility --n 300 --va-shard 0 --va-n 1000 --out /kaggle/working/legible
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

from deploy.resolution_quality import SETS
from router.textdetect import text_heights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--va-shard", type=int, default=0)
    ap.add_argument("--va-n", type=int, default=1000)
    ap.add_argument("--max-side", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def row(img):
        t0 = time.perf_counter()
        hs = text_heights(img, a.max_side)
        return {"w": img.size[0], "h": img.size[1], "heights": [round(x, 1) for x in hs],
                "det_s": round(time.perf_counter() - t0, 3)}

    from datasets import load_dataset
    items = []
    for name, (repo, split, _, _) in SETS.items():
        for i, r in enumerate(load_dataset(repo, split=split, streaming=True)):
            if i >= a.n:
                break
            items.append({"set": name, "i": i, **row(r["image"])})
        print(f"{name}: done", flush=True)
    (out / "dataset_heights.json").write_text(json.dumps(items))

    from huggingface_hub import hf_hub_download
    from PIL import Image
    from bench.traces.visionarena import load_rows
    path = hf_hub_download("lmarena-ai/VisionArena-Chat", f"data/train-{a.va_shard:05d}-of-00043.parquet",
                           repo_type="dataset", local_dir=str(out.parent / "va_data"))
    va = []
    for r in load_rows([path], a.va_n, columns=["images"]):
        imgs = r.get("images") or []
        if imgs:
            raw = imgs[0]["bytes"] if isinstance(imgs[0], dict) else imgs[0]
            va.append(row(Image.open(io.BytesIO(raw))))
    (out / "visionarena_heights.json").write_text(json.dumps(va))
    print(f"visionarena: {len(va)} images", flush=True)


if __name__ == "__main__":
    main()
