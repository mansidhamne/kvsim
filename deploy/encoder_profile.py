"""Why does vLLM's encoder-only instance (--mm-encoder-only) take ~2x longer per image token than
the same vision encoder inside a normal worker? Times the same images, one setting change at a time,
on one GPU:

  worker        normal vLLM worker (CUDA graphs): image request, then a text-only request with the
                same prompt length -> encoder time ~ (image prefill) - (text prefill)
  enc_eager     encoder-only, --enforce-eager, budget 114688 (as in the split runs)
  enc_compiled  encoder-only, compile_mm_encoder, budget 114688 (as in the fast split runs)
  enc_b2048     encoder-only, compile_mm_encoder, default budget (scheduler-budget suspect)

Encoder-only requests are built like vLLM's EPD proxy builds them: images only, no text, not
streamed. Per image size: 6 sequential unique images (latency), then 8 at once (batching).
Server-side time comes from vLLM's own histograms (bench.ttft_breakdown helpers).

    python -m deploy.encoder_profile --out /kaggle/working/encprof
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import deploy.epd as epd
from bench.ttft_breakdown import HISTS, hist_delta, parse_hist
from deploy.stack_probe import img_url, stream
from deploy.workers import ServeConfig, VllmWorkers, WorkerSpec, tail

SIDES = (224, 448, 672, 896)          # Qwen2-VL: (side/28)^2 image tokens -> 64, 256, 576, 1024
ENC = ("--no-enable-prefix-caching", "--mm-encoder-only")
COMPILED = ("--compilation-config", json.dumps({"compile_mm_encoder": True}))


def variants() -> dict[str, tuple[str, ...]]:
    prod = ("--ec-transfer-config", epd.ec_config("ec_producer"))
    big = ("--max-num-batched-tokens", "114688")
    return {"worker": ("--no-enable-prefix-caching",),
            "enc_eager": ("--enforce-eager", *ENC, *big, *prod),
            "enc_compiled": (*COMPILED, *ENC, *big, *prod),
            "enc_b2048": (*COMPILED, *ENC, *prod)}


def post(url: str, body: dict) -> float:
    t0 = time.perf_counter()
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        r.read()
    return time.perf_counter() - t0


def metrics(base: str) -> str:
    with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
        return r.read().decode()


def server_means(before: str, after: str) -> dict:
    out = {}
    for k in ("queue", "prefill", "e2e", "ttft"):
        h = hist_delta(parse_hist(after, HISTS[k]), parse_hist(before, HISTS[k]))
        if h["count"] > 0:
            out[k] = h["sum"] / h["count"]
    return out


def measure(base: str, name: str, seed0: int) -> dict:
    url = base + "/v1/chat/completions"
    enc_only = name != "worker"
    res = {}

    def image_req(side: int, seed: int) -> dict:
        parts = [{"type": "image_url", "image_url": {"url": img_url(side, seed)}}]
        if enc_only:   # what the EPD proxy sends: images only, no max_tokens, not streamed
            return {"model": "model", "messages": [{"role": "user", "content": parts}]}
        return {"model": "model", "max_tokens": 1,
                "messages": [{"role": "user", "content": parts + [{"type": "text", "text": "?"}]}]}

    post(url, image_req(224, seed0 - 1))                       # warm-up
    for side in SIDES:
        seeds = [seed0 + side * 100 + i for i in range(14)]      # unique images: no cache hits
        m0 = metrics(base)
        lat = [post(url, image_req(side, s)) for s in seeds[:6]]
        m1 = metrics(base)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda s: post(url, image_req(side, s)), seeds[6:]))
        burst = time.perf_counter() - t0
        m2 = metrics(base)
        row = {"client_s_median": st.median(lat), "server_seq": server_means(m0, m1),
               "burst8_wall_s": burst, "burst8_per_image_s": burst / 8, "server_burst": server_means(m1, m2)}
        if not enc_only:   # same prompt length as text only, to subtract the language-model part
            n = stream(url, image_req(side, seeds[0] + 99))["usage"]["prompt_tokens"]
            txt = " ".join(f"x{i % 97}" for i in range(n))[: n * 3]
            n_txt = stream(url, {"model": "model", "max_tokens": 1,
                                 "messages": [{"role": "user", "content": f"0 {txt}"}]})["usage"]["prompt_tokens"]
            m3 = metrics(base)
            tl = [post(url, {"model": "model", "max_tokens": 1, "messages": [{"role": "user", "content": f"{s} {txt}"}]})
                  for s in seeds[:6]]
            row.update(prompt_tokens=n, text_prompt_tokens=n_txt, text_client_s_median=st.median(tl), text_server=server_means(m3, metrics(base)))
        res[side] = row
        print(name, side, json.dumps(row), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma list of variants")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    epd.EC_DIR = "/dev/shm/kvsim_ec"
    Path(epd.EC_DIR).mkdir(parents=True, exist_ok=True)
    results = {}
    for i, (name, extra) in enumerate(variants().items()):
        if a.only and name not in a.only.split(","):
            continue
        cfg = ServeConfig(gpu_memory_utilization=0.9 if name == "worker" else 0.5, extra_args=extra)  # worker needs KV room
        try:
            ws = VllmWorkers([WorkerSpec(port=8001, gpu=0)], cfg, log_dir=out / f"logs_{name}").__enter__()
        except Exception as e:  # noqa: BLE001
            log = out / f"logs_{name}" / "vllm_8001.log"
            results[name] = {"error": repr(e)[-300:], "log_tail": tail(log, 25) if log.exists() else ""}
            print(name, "failed to start", flush=True)
            continue
        try:
            results[name] = measure(ws.urls[0], name, seed0=1000 * (i + 1))
        except Exception as e:  # noqa: BLE001
            results[name] = {"error": repr(e)[-300:]}
        finally:
            ws.__exit__(None, None, None)
        (out / "profile.json").write_text(json.dumps(results, indent=1))
    # summary: server time per image token, per variant and size
    print("\nserver e2e per request (s), sequential | 8-at-once wall per image (s)")
    for name, r in results.items():
        if "error" in r:
            print(f"{name:<13} ERROR {r['error'][:120]}")
            continue
        cells = []
        for side, row in r.items():
            enc = row["server_seq"].get("e2e")
            if name == "worker" and "text_server" in row:   # image prefill minus same-length text prefill
                enc = row["server_seq"].get("prefill", 0) - row["text_server"].get("prefill", 0)
            cells.append(f"{side}px {enc:.3f}|{row['burst8_per_image_s']:.3f}")
        print(f"{name:<13} " + "   ".join(cells))


if __name__ == "__main__":
    main()
