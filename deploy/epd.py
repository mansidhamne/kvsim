"""Serve one VLM either colocated or with the vision encoder on its own GPU (E+PD).

    python -m deploy.epd --mode colocated --out logs/colocated      # PD worker on GPU 1, encoder inside
    python -m deploy.epd --mode epd --out logs/epd                  # encoder on GPU 0, PD on GPU 1

Both modes expose ONE front door on --port (default 9000) that the phase3b runner uses as an
`--external` worker, so the measurement path is identical:

    front door (this file) --chat--> PD worker            (colocated)
                           --chat--> vLLM EPD proxy --> encoder (GPU 0) then PD (GPU 1)   (epd)
                           --/metrics, /health, /reset_*--> PD worker (and the encoder in epd mode)

Fairness: both PD workers run on GPU 1 with --enforce-eager (vLLM's EPD example requires eager mode),
so the only difference is where the vision encoder runs. The encoder writes embeddings to a shared
folder (ECExampleConnector); the front door empties that folder on every cache reset, so no cell
reuses another cell's embeddings. vLLM's example proxy is downloaded from the vLLM repo at the
installed version's tag (see --proxy-script).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web

from .workers import ServeConfig, VllmWorkers, WorkerSpec

EC_DIR = "/tmp/kvsim_ec_cache"
PROXY_PATHS = ("examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py",
               "examples/online_serving/disaggregated_encoder/disagg_epd_proxy.py")


def ec_config(role: str) -> str:
    return json.dumps({"ec_connector": "ECExampleConnector", "ec_role": role,
                       "ec_connector_extra_config": {"shared_storage_path": EC_DIR}})


def fetch_proxy(dest: Path) -> Path:
    """vLLM's example EPD proxy is not in the pip package: fetch it at the installed version's tag."""
    if dest.exists():
        return dest
    import vllm
    tag = "v" + vllm.__version__.split("+")[0]
    errors = []
    for rel in PROXY_PATHS:
        url = f"https://raw.githubusercontent.com/vllm-project/vllm/{tag}/{rel}"
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                dest.write_bytes(r.read())
            print(f"proxy: {url}", flush=True)
            return dest
        except Exception as e:  # noqa: BLE001
            errors.append(f"{url}: {e}")
    raise RuntimeError("could not fetch vLLM's EPD proxy:\n" + "\n".join(errors))


def front_door(chat_url: str, pd_url: str, enc_url: str | None) -> web.Application:
    app = web.Application(client_max_size=256 * 1024 ** 2)

    async def on_startup(a):
        a["s"] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=10))

    async def on_cleanup(a):
        await a["s"].close()

    async def proxy(request: web.Request, base: str) -> web.StreamResponse:
        body = await request.read()
        headers = {k: v for k, v in request.headers.items() if k.lower() in ("content-type", "authorization")}
        async with request.app["s"].request(request.method, base + request.path_qs, data=body or None,
                                            headers=headers) as up:
            resp = web.StreamResponse(status=up.status, headers={
                "Content-Type": up.headers.get("Content-Type", "application/json")})
            await resp.prepare(request)
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp

    async def proxy_path(request, base: str, path: str) -> web.Response:
        async with request.app["s"].get(base + path) as up:
            return web.Response(status=up.status, text=await up.text())

    async def chat(request):
        return await proxy(request, chat_url)

    async def other(request):
        if request.path == "/metrics_encoder":
            if not enc_url:
                return web.Response(status=404, text="no encoder instance")
            return await proxy_path(request, enc_url, "/metrics")
        if enc_url and request.method == "POST" and request.path in ("/reset_encoder_cache", "/reset_mm_cache"):
            shutil.rmtree(EC_DIR, ignore_errors=True)
            os.makedirs(EC_DIR, exist_ok=True)
            async with request.app["s"].post(enc_url + request.path) as r:
                await r.read()
        return await proxy(request, pd_url)

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/v1/completions", chat)
    app.router.add_route("*", "/{tail:.*}", other)
    return app


def wait_port(port: int, proc: subprocess.Popen, timeout_s: float = 120.0) -> bool:
    """True once something listens on `port`; False if `proc` exits first."""
    import socket
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        with socket.socket() as sk:
            if sk.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(1)
    return False


# Flag spellings differ across vLLM versions; try them in order and keep the first that starts.
ENCODER_VARIANTS = (
    ("--no-enable-prefix-caching", "--mm-encoder-only"),
    ("--disable-prefix-caching", "--mm-encoder-only"),
    ("--no-enable-prefix-caching",),
    ("--disable-prefix-caching",),
)


def main() -> None:
    global EC_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["colocated", "epd"], required=True)
    ap.add_argument("--out", required=True, help="log folder")
    ap.add_argument("--model", default=ServeConfig.model)
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--pd-gpu", type=int, default=1)
    ap.add_argument("--enc-gpu", type=int, default=0)
    ap.add_argument("--proxy-script", default="/tmp/disagg_epd_proxy.py")
    ap.add_argument("--pd-graphs", action="store_true",
                    help="run the prefill+decode worker with CUDA graphs (no --enforce-eager)")
    ap.add_argument("--ec-dir", default=EC_DIR, help="where the encoder hands embeddings to the "
                    "LLM worker (e.g. /dev/shm/kvsim_ec to keep them in RAM)")
    ap.add_argument("--pd-extra", default="", help="extra vllm serve args for the PD worker, e.g. "
                    "'--max-num-batched-tokens 512'")
    ap.add_argument("--enc-fast", action="store_true",
                    help="try a compiled / CUDA-graph vision encoder first (vLLM >= 0.35), then eager")
    a = ap.parse_args()
    EC_DIR = a.ec_dir
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(EC_DIR, ignore_errors=True)
    os.makedirs(EC_DIR, exist_ok=True)

    pd_extra = ([] if a.pd_graphs else ["--enforce-eager"]) + shlex.split(a.pd_extra)
    if a.mode == "epd":
        pd_extra += ["--ec-transfer-config", ec_config("ec_consumer")]
    pd_cfg = ServeConfig(model=a.model, extra_args=tuple(pd_extra))

    stack = []
    try:
        try:
            pd = VllmWorkers([WorkerSpec(port=8002, gpu=a.pd_gpu)], pd_cfg, out / "pd").__enter__()
        except Exception as e:  # noqa: BLE001
            if not a.pd_graphs:
                raise
            print(f"PD worker failed with CUDA graphs, retrying eager: {str(e)[-300:]}", flush=True)
            pd_cfg = ServeConfig(model=a.model, extra_args=("--enforce-eager", *pd_extra))
            pd = VllmWorkers([WorkerSpec(port=8002, gpu=a.pd_gpu)], pd_cfg, out / "pd_eager").__enter__()
        (out / "pd_args.json").write_text(json.dumps(list(pd_cfg.extra_args)))
        stack.append(pd)
        chat_url, enc_url = pd.urls[0], None
        if a.mode == "epd":
            enc = None
            # (speed flags, role flags): fast encoder settings first when asked, eager last
            fast = [("--compilation-config", json.dumps({"cudagraph_mm_encoder": True, "compile_mm_encoder": True})),
                    ("--compilation-config", json.dumps({"compile_mm_encoder": True})),
                    ()] if a.enc_fast else []
            tries = [(f, ENCODER_VARIANTS[0]) for f in fast] + [(("--enforce-eager",), v) for v in ENCODER_VARIANTS]
            for i, (speed, variant) in enumerate(tries):
                variant = (*speed, *variant)
                enc_cfg = ServeConfig(model=a.model, gpu_memory_utilization=0.5, extra_args=(
                    *variant, "--max-num-batched-tokens", "114688",
                    "--ec-transfer-config", ec_config("ec_producer")))
                try:
                    enc = VllmWorkers([WorkerSpec(port=8001, gpu=a.enc_gpu)], enc_cfg,
                                      out / f"enc{i}").__enter__()
                    print(f"encoder started with {variant}", flush=True)
                    (out / "encoder_variant.json").write_text(json.dumps(list(variant)))
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"encoder failed with {variant}: {str(e)[-400:]}", flush=True)
            if enc is None:
                raise RuntimeError("encoder instance did not start with any flag variant")
            stack.append(enc)
            enc_url = enc.urls[0]
            script = fetch_proxy(Path(a.proxy_script))
            proxy = None
            for i, extra in enumerate(([], ["--prefill-servers-urls", "disable"])):
                log = (out / f"proxy{i}.log").open("w")
                proxy = subprocess.Popen([sys.executable, str(script), "--host", "127.0.0.1", "--port", "8100",
                                          "--encode-servers-urls", enc_url, "--decode-servers-urls",
                                          pd.urls[0], *extra],
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                if wait_port(8100, proxy):
                    break
                print(f"proxy failed with {extra or 'default args'}; see proxy{i}.log", flush=True)
                proxy = None
            if proxy is None:
                raise RuntimeError("vLLM EPD proxy did not start")
            stack.append(proxy)
            chat_url = "http://127.0.0.1:8100"
        print(f"READY mode={a.mode} front=http://127.0.0.1:{a.port} chat->{chat_url}", flush=True)
        web.run_app(front_door(chat_url, pd.urls[0], enc_url), host="127.0.0.1", port=a.port,
                    print=None, handle_signals=True)
    finally:
        for s in reversed(stack):
            if isinstance(s, subprocess.Popen):
                if s.poll() is None:
                    os.killpg(s.pid, signal.SIGTERM)
            else:
                s.__exit__(None, None, None)


if __name__ == "__main__":
    main()
