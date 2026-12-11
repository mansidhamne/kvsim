"""On one T4: does a newer vLLM + model still serve on sm75 with our flags, and do
decode / prefill / encoder times sit where bench.roofline says they should?

    python -m deploy.stack_probe --model Qwen/Qwen3-VL-2B-Instruct --out /kaggle/working/stack/qwen3
Writes probe.json (works? which flags failed? timings) and the model's config.json.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import statistics as st
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from deploy.workers import ServeConfig, VllmWorkers, WorkerSpec, tail


def stream(url: str, body: dict, timeout: float = 300) -> dict:
    """One streamed chat request -> ttft, token gaps, usage."""
    body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    times, usage = [], None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            obj = json.loads(line[5:])
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("choices") and obj["choices"][0].get("delta", {}).get("content"):
                times.append(time.perf_counter() - t0)
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {"ttft_s": times[0] if times else None, "gaps": gaps, "usage": usage}


def img_url(side: int, seed: int) -> str:
    from PIL import Image
    arr = np.random.default_rng(seed).integers(0, 255, (side, side, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", default="", help="extra vllm serve args")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"model": a.model}
    try:
        from huggingface_hub import hf_hub_download
        Path(out / "config.json").write_bytes(Path(hf_hub_download(a.model, "config.json")).read_bytes())
    except Exception as e:  # noqa: BLE001
        res["config_error"] = repr(e)
    import shlex
    cfg = replace(ServeConfig(), model=a.model, extra_args=tuple(shlex.split(a.extra)))
    try:
        ws = VllmWorkers([WorkerSpec(port=8001, gpu=0)], cfg, log_dir=out / "logs").__enter__()
    except Exception as e:  # noqa: BLE001
        res["serves"] = False
        res["error"] = repr(e)
        log = out / "logs" / "vllm_8001.log"
        res["log_tail"] = tail(log, 60) if log.exists() else ""
        (out / "probe.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    res["serves"] = True
    url = ws.urls[0] + "/v1/chat/completions"
    try:
        stream(url, {"model": "model", "messages": [{"role": "user", "content": "warm up"}], "max_tokens": 8})
        # prefix caching reports cached tokens?
        sys_txt = "You are a helpful assistant. " * 120
        m = [{"role": "system", "content": sys_txt}, {"role": "user", "content": "hi"}]
        stream(url, {"model": "model", "messages": m, "max_tokens": 4})
        u = stream(url, {"model": "model", "messages": m, "max_tokens": 4})["usage"]
        res["cached_tokens_reported"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        # decode: B concurrent streams, median token gap
        dec = {}
        for b in (1, 8, 32):
            body = {"model": "model", "max_tokens": 192, "temperature": 0, "ignore_eos": True}
            with ThreadPoolExecutor(b) as ex:
                rs = list(ex.map(lambda i: stream(url, {**body, "messages": [{"role": "user", "content": f"Count slowly from {i}."}]}), range(b)))
            gaps = [g for r in rs for g in r["gaps"][20:]]
            dec[b] = {"itl_p50_s": st.median(gaps), "n": len(gaps)}
        res["decode"] = dec
        # prefill: TTFT vs prompt length (unique prompts, so no cache hits)
        pre = {}
        for n_words in (50, 300, 1000):   # ~6 tokens per word; stay under max_model_len
            txt = " ".join(f"w{i}x{n_words}" for i in range(n_words))
            r = stream(url, {"model": "model", "messages": [{"role": "user", "content": txt}], "max_tokens": 1})
            pre[n_words] = {"ttft_s": r["ttft_s"], "prompt_tokens": r["usage"]["prompt_tokens"]}
        res["prefill"] = pre
        # encoder: TTFT for one image of growing size (minus text-only TTFT)
        enc = {}
        for side in (224, 448, 672, 896):
            r = stream(url, {"model": "model", "max_tokens": 1, "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_url(side, side)}}, {"type": "text", "text": "What is this?"}]}]})
            enc[side] = {"ttft_s": r["ttft_s"], "prompt_tokens": r["usage"]["prompt_tokens"]}
        res["image"] = enc
    except Exception as e:  # noqa: BLE001
        res["bench_error"] = repr(e)
    finally:
        ws.__exit__(None, None, None)
    (out / "probe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
