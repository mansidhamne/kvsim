"""GPU probe: does an index built ONLY from vLLM's KV events predict the engine's own
cached-token count, request by request? And how far is the old guess-based shadow index off?

One vLLM worker with KV events on, a small KV pool (--num-gpu-blocks-override) so evictions
really happen, and synthetic multi-turn text chats sharing system prompts (no dataset needed).
Before each request: tokenize with the engine's own /tokenize (chat template applied), predict
cached tokens from the event index, send it, compare with usage.prompt_tokens_details.cached_tokens.
Then a few requests with generated images, to record what image blocks look like in events.

    python -m deploy.kv_events_probe --out /kaggle/working/kvev
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import time
import urllib.request
from pathlib import Path

import numpy as np

from deploy.workers import ServeConfig, VllmWorkers, WorkerSpec
from router.index.events import EventIndex, EventSubscriber, wait_for

WORDS = ("cache prefix token block engine latency router decode prefill image vision batch queue "
         "memory tensor kernel attention model request worker schedule budget chunk").split()


def post(url: str, body: dict, timeout: float = 120) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def text(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def png_data_url(seed: int, size: int = 336) -> str:
    from PIL import Image
    arr = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, default=600, help="KV pool size in blocks (forces eviction)")
    ap.add_argument("--convs", type=int, default=40)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    cfg = ServeConfig(kv_events=True, num_gpu_blocks_override=a.blocks)
    spec = WorkerSpec(port=8001, gpu=0, events_port=5557)
    rows, image_rows = [], []
    with VllmWorkers([spec], cfg, log_dir=out / "logs") as ws:
        base = ws.urls[0]
        ix = EventIndex(1, block_size=cfg.block_size, medium=None)
        sub = EventSubscriber(ix, ["tcp://127.0.0.1:5557"], ["tcp://127.0.0.1:5558"])
        sub.keep_log = 100000
        sub.start()
        time.sleep(1.0)
        systems = [text(rng, 300) for _ in range(4)]
        convs = [{"messages": [{"role": "system", "content": rng.choice(systems)}]} for _ in range(a.convs)]
        order = [(c, t) for t in range(a.turns) for c in range(a.convs)]
        rng.shuffle(order)
        next_turn = [0] * a.convs
        for c, _ in order:
            t = next_turn[c]
            next_turn[c] += 1
            msgs = convs[c]["messages"] + [{"role": "user", "content": text(rng, rng.randint(20, 120))}]
            tok = post(f"{base}/tokenize", {"model": "model", "messages": msgs, "add_generation_prompt": True})
            ids = tok["tokens"]
            pred = ix.match_tokens(0, ids)
            r = post(f"{base}/v1/chat/completions", {"model": "model", "messages": msgs, "max_tokens": 48,
                                                     "temperature": 0, "seed": 0})
            usage = r["usage"]
            actual = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            rows.append({"conv": c, "turn": t, "prompt_tokens": usage["prompt_tokens"], "tokenize_len": len(ids),
                         "pred": pred, "actual": actual, "resident": ix.resident_blocks(0)})
            convs[c]["messages"] = msgs + [{"role": "assistant", "content": r["choices"][0]["message"]["content"]}]
            time.sleep(0.15)    # let this request's events land
        # images: same image twice (second should hit), then a different image of the same size
        for i, img_seed in enumerate((1, 1, 2)):
            msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png_data_url(img_seed)}},
                                                 {"type": "text", "text": "Describe this image in one line."}]}]
            n_before = len(sub.log)
            r = post(f"{base}/v1/chat/completions", {"model": "model", "messages": msgs, "max_tokens": 16})
            time.sleep(0.5)
            evs = [e for _, _, batch in sub.log[n_before:] for e in batch if e["type"] == "BlockStored"]
            import hashlib
            raw = base64.b64decode(png_data_url(img_seed).split(",", 1)[1])
            image_rows.append({"image_seed": img_seed, "usage": r["usage"],
                               "sha256_png": hashlib.sha256(raw).hexdigest(),
                               "all_extra_keys": [repr(e.get("extra_keys"))[:1500] for e in evs],
                               "stored_events": len(evs),
                               "extra_keys_sample": [repr(e.get("extra_keys"))[:300] for e in evs[:2]],
                               "event_fields": sorted(evs[0].keys()) if evs else []})
        sub.stop()
        stats = ix.stats()
    pred = np.array([r["pred"] for r in rows])
    act = np.array([r["actual"] for r in rows])
    summary = {"requests": len(rows), "exact": float((pred == act).mean()),
               "mae_tokens": float(np.abs(pred - act).mean()), "bias_tokens": float((pred - act).mean()),
               "over_predict": int((pred > act).sum()), "under_predict": int((pred < act).sum()),
               "hit_tokens_actual": int(act.sum()), "prompt_tokens": int(sum(r["prompt_tokens"] for r in rows)),
               "tokenize_len_matches": float(np.mean([r["tokenize_len"] == r["prompt_tokens"] for r in rows])),
               "index": stats, "images": image_rows}
    (out / "requests.json").write_text(json.dumps(rows, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "images"}, indent=1))
    print(json.dumps(image_rows, indent=1))


if __name__ == "__main__":
    main()
