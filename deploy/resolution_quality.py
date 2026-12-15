"""Accuracy and encoder cost of Qwen2-VL-2B when images are downscaled to a token cap.

The router-side knob: before sending a request, shrink the image so it fits in at most `cap`
visual tokens (Qwen2-VL: one token per 28x28 pixels). This measures what that costs in accuracy
on three kinds of images, worst case first:
  textvqa   photos with text to read (OCR)          lmms-lab/textvqa, validation
  chartqa   charts and plots                        HuggingFaceM4/ChartQA, test
  pope      natural photos, yes/no object questions lmms-lab/POPE, test

Also scores every image with the router's text detector (router/textdetect.py) and saves per
question: dataset, index, text score, and the score at each cap, so any content-aware policy
can be evaluated offline. With --va-shard, also scores VisionArena images (scores only) to see
how many real-traffic images the detector would protect.

Offline vLLM, greedy, short answers. Results only (scores and timings), never images or replies.

    python -m deploy.resolution_quality --n 300 --caps 0 1024 576 384 256 --out /kaggle/working/resq
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

PROMPT = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
          "<|vision_start|><|image_pad|><|vision_end|>{q}\nAnswer the question using a single word "
          "or phrase.<|im_end|>\n<|im_start|>assistant\n")
PATCH = 28

SETS = {
    "textvqa": ("lmms-lab/textvqa", "validation", "question", "answers"),
    "chartqa": ("HuggingFaceM4/ChartQA", "test", "query", "label"),
    "pope": ("lmms-lab/POPE", "test", "question", "answer"),
}


def fit(img, cap: int):
    """Downscale (never upscale) so ceil(w/28) * ceil(h/28) <= cap; 0 = keep as is."""
    img = img.convert("RGB")
    if not cap:
        return img
    w, h = img.size
    s = 1.0
    while math.ceil(w * s / PATCH) * math.ceil(h * s / PATCH) > cap:
        s *= 0.97
    return img if s == 1.0 else img.resize((max(PATCH, int(w * s)), max(PATCH, int(h * s))))


def norm(s: str) -> str:
    s = s.lower().strip().rstrip(".")
    return re.sub(r"\b(a|an|the)\b", "", s).strip()


def score(name: str, pred: str, gold) -> float:
    p = norm(pred)
    if name == "textvqa":       # VQA accuracy: 3 of 10 annotators agreeing = full credit
        return min(1.0, sum(norm(g) == p for g in gold) / 3)
    if name == "chartqa":       # relaxed accuracy: numbers within 5%
        g = norm(gold[0] if isinstance(gold, list) else gold)
        try:
            gv, pv = float(g.replace(",", "").rstrip("%")), float(p.replace(",", "").rstrip("%"))
            return float(abs(pv - gv) <= 0.05 * abs(gv)) if gv else float(pv == gv)
        except ValueError:
            return float(p == g)
    return float(p.startswith(norm(gold)))   # pope: yes / no


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="questions per dataset")
    ap.add_argument("--caps", type=int, nargs="+", default=[0, 1024, 576, 384, 256])
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--va-shard", type=int, default=None, help="also score this VisionArena shard")
    ap.add_argument("--va-n", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    data = {}
    for name in a.sets:
        repo, split, qcol, acol = SETS[name]
        try:
            rows = []
            for r in load_dataset(repo, split=split, streaming=True):
                rows.append((r["image"], r[qcol], r[acol]))
                if len(rows) >= a.n:
                    break
            data[name] = rows
            print(f"{name}: {len(rows)} questions")
        except Exception as e:  # one missing dataset should not sink the run
            print(f"{name}: skipped ({type(e).__name__}: {e})")

    from router.textdetect import text_area_frac
    items = []
    det_s = []
    for name, rows in data.items():
        for i, (img, _, _) in enumerate(rows):
            t0 = time.perf_counter()
            items.append({"set": name, "i": i, "text_frac": text_area_frac(img), "acc": {}})
            det_s.append(time.perf_counter() - t0)
    print(f"text detector: {1000 * sum(det_s) / max(1, len(det_s)):.0f} ms/image on CPU")
    if a.va_shard is not None:
        import io
        from huggingface_hub import hf_hub_download
        from PIL import Image
        from bench.traces.visionarena import load_rows
        fn = f"data/train-{a.va_shard:05d}-of-00043.parquet"
        path = hf_hub_download("lmarena-ai/VisionArena-Chat", fn, repo_type="dataset",
                               local_dir=str(out.parent / "va_data"))
        va = []
        for r in load_rows([path], a.va_n, columns=["images"]):
            imgs = r.get("images") or []
            if imgs:
                raw = imgs[0]["bytes"] if isinstance(imgs[0], dict) else imgs[0]
                im = Image.open(io.BytesIO(raw))
                w, h = im.size
                va.append({"text_frac": text_area_frac(im),
                           "tokens": math.ceil(w / PATCH) * math.ceil(h / PATCH)})
        (out / "visionarena_text_scores.json").write_text(json.dumps(va))
        print(f"visionarena: scored {len(va)} images")
    llm = LLM(model=a.model, dtype="half", max_model_len=8192, gpu_memory_utilization=0.9,
              limit_mm_per_prompt={"image": 1})
    sp = SamplingParams(temperature=0, max_tokens=16)
    results = []
    for name, rows in data.items():
        for cap in a.caps:
            prompts = [{"prompt": PROMPT.format(q=q), "multi_modal_data": {"image": fit(img, cap)}}
                       for img, q, _ in rows]
            llm.generate(prompts[:4], sp, use_tqdm=False)            # warm-up at this size
            t0 = time.perf_counter()
            outs = llm.generate(prompts, sp, use_tqdm=False)
            wall = time.perf_counter() - t0
            acc = [score(name, o.outputs[0].text, g) for o, (_, _, g) in zip(outs, rows)]
            for it in items:
                if it["set"] == name:
                    it["acc"][str(cap)] = acc[it["i"]]
            ptoks = [len(o.prompt_token_ids) for o in outs]
            row = {"set": name, "cap": cap, "n": len(rows), "accuracy": sum(acc) / len(acc),
                   "prompt_tokens_mean": sum(ptoks) / len(ptoks), "prompt_tokens_max": max(ptoks),
                   "wall_s": wall, "s_per_request": wall / len(rows)}
            results.append(row)
            print(f"{name:8} cap {cap or 'full':>5}  acc {row['accuracy']:.3f}  "
                  f"prompt tokens {row['prompt_tokens_mean']:6.0f}  {row['s_per_request'] * 1000:6.1f} ms/req")
            (out / "results.json").write_text(json.dumps(results, indent=1))
            (out / "items.json").write_text(json.dumps(items))


if __name__ == "__main__":
    main()
