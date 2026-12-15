"""Phase 3: the router. An OpenAI-compatible proxy that picks a worker per request.

    python -m router.server --workers http://127.0.0.1:8001,http://127.0.0.1:8002 \
        --policy cache_aware --cost calibration/results/phase2/calibration_vllm_final.json

Endpoints
  POST /v1/chat/completions   route, forward, stream the worker's response back unchanged
  POST /v1/completions        same, for plain-text prompts (the prompt is hashed as one message)
  GET  /v1/models             forwarded to the first healthy worker (all serve the same model)
  GET  /health                ok
  GET  /metrics               router counters (Prometheus text)
  GET  /stats                 JSON: per-worker load, index size, decisions so far
  POST /reset                 clear router state (index, session map) between experiments

Per request the router:
  1. hashes the prompt into blocks (router.hashing) and estimates its prefill cost,
  2. asks the policy for a worker (router.policies, same code as the simulator),
  3. forwards the request; when the first token comes back it marks the prefill done and
     inserts the blocks into its shadow index,
  4. reads the final usage chunk (cached_tokens) and logs predicted vs actual reuse.

The response carries `x-kvroute-worker` (chosen worker) and `x-kvroute-decision-ms`.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
from aiohttp import web

from kvsim.config import CostModel

from .hashing import blocks_with_reply, prompt_info
from .index.shadow import ShadowIndex
from .load import InFlight, WorkerLoad, parse_vllm_metrics
from .policies import decide, make_policy

DEFAULT_CAPACITY_BLOCKS = 4096


@dataclass
class RouterConfig:
    workers: list[str]
    policy: str = "cache_aware"
    alpha: float = 1.0
    pending_aware: bool = True
    cost: CostModel = field(default_factory=lambda: CostModel(block_size=16))
    capacity_blocks: int | None = None      # per worker; None = read from worker /metrics
    scrape_interval_s: float = 0.5
    decision_log: str | None = None         # JSONL path
    seed: int = 0
    request_timeout_s: float = 900.0
    # Load-triggered image downscaling: a conversation whose first turn lands on a worker with
    # >= cap_when_decoding requests decoding gets its images shrunk to <= image_cap_tokens visual
    # tokens (Qwen2-VL: one per 28x28 px) on every turn, so its cached prefix stays identical.
    image_cap_tokens: int = 0               # 0 = off
    cap_when_decoding: int = 0              # 0 = always cap
    # content-aware: images whose detected text covers >= this share of the area are left at
    # full resolution (router/textdetect.py); 0 = off
    protect_text_frac: float = 0.0


class Router:
    def __init__(self, cfg: RouterConfig):
        self.cfg = cfg
        self.cost = cfg.cost
        n = len(cfg.workers)
        self.loads = [WorkerLoad(f"w{i}", u.rstrip("/")) for i, u in enumerate(cfg.workers)]
        self.index = ShadowIndex([cfg.capacity_blocks or DEFAULT_CAPACITY_BLOCKS] * n)
        self._capacity_known = [cfg.capacity_blocks is not None] * n
        self.policy = make_policy(cfg.policy, cfg.seed, **self._policy_kw())
        self._img_cache: dict = {}
        self._capped_conv: dict[str, bool] = {}
        self._small: dict[str, str] = {}    # shortcut: grows with distinct images; fine per run
        self.log_rows: list[dict] = []
        self.counters = {"requests": 0, "errors": 0, "decision_s_sum": 0.0}

    def reset(self) -> None:
        self.index.reset()
        self.policy = make_policy(self.cfg.policy, self.cfg.seed, **self._policy_kw())
        self._capped_conv.clear()
        for l in self.loads:
            l.inflight.clear()
            l.routed = 0
        self.log_rows.clear()
        self.counters = {"requests": 0, "errors": 0, "decision_s_sum": 0.0}

    def _policy_kw(self) -> dict:
        if self.cfg.policy == "cache_aware":
            return {"alpha": self.cfg.alpha, "pending_aware": self.cfg.pending_aware}
        if self.cfg.policy == "cache_aware_v2":
            return {"pending_aware": self.cfg.pending_aware}
        return {}

    # ------------------------------------------------------------------ worker state
    async def scrape_loop(self, session: aiohttp.ClientSession) -> None:
        while True:
            for i, l in enumerate(self.loads):
                try:
                    async with session.get(l.url + "/metrics",
                                           timeout=aiohttp.ClientTimeout(total=2)) as r:
                        m = parse_vllm_metrics(await r.text())
                    l.scraped, l.scraped_at = m, time.perf_counter()
                    if not self._capacity_known[i] and m.get("num_gpu_blocks"):
                        bs = m.get("block_size", self.cost.block_size)
                        cap = m["num_gpu_blocks"] * bs // self.cost.block_size
                        self.index.set_capacity(i, cap)
                        self._capacity_known[i] = True
                except Exception:  # noqa: BLE001 - a missed scrape is not fatal
                    pass
            await asyncio.sleep(self.cfg.scrape_interval_s)

    # ------------------------------------------------------------------ request path
    async def handle(self, request: web.Request) -> web.StreamResponse:
        session: aiohttp.ClientSession = request.app[SESSION_KEY]
        body = await request.json()
        conv = request.headers.get("x-kvroute-conv") or str(uuid.uuid4())
        rid = f"r{self.counters['requests']}-{uuid.uuid4().hex[:6]}"
        self.counters["requests"] += 1

        t0 = time.perf_counter()
        info = prompt_info(messages_of(body), self.cost.block_size,
                           self.cost.image_cost_multiplier, self._img_cache)
        d = decide(self.policy, info, conv, self.loads, self.index, self.cost, t0)
        decision_s = time.perf_counter() - t0
        self.counters["decision_s_sum"] += decision_s

        load = self.loads[d.wid]
        capped = await self._maybe_cap(body, conv, load)
        if capped:     # the prompt changed: re-hash so the cache index sees what the engine sees
            info = prompt_info(messages_of(body), self.cost.block_size,
                               self.cost.image_cost_multiplier, self._img_cache)
        load.routed += 1
        fl = InFlight(rid, info.blocks, d.est_prefill_s, d.full_prefill_s, time.perf_counter())
        load.inflight[rid] = fl
        self.index.on_routed(d.wid, info.blocks)

        row = {"rid": rid, "conv": conv, "turn": request.headers.get("x-kvroute-turn"),
               "policy": self.cfg.policy, "worker": load.name, "t_routed": t0,
               "decision_ms": round(decision_s * 1e3, 3), "prompt_tokens_est": info.n_tokens,
               "blocks": len(info.blocks), "predicted_hit_tokens": d.predicted_hit_blocks * self.cost.block_size,
               "predicted_resident_tokens": d.predicted_resident_blocks * self.cost.block_size,
               "est_prefill_s": round(d.est_prefill_s, 4), "scores": d.scores,
               "image_capped": capped, "decoding_on_worker": load.n_decoding()}
        headers = {"x-kvroute-worker": load.name, "x-kvroute-decision-ms": f"{decision_s * 1e3:.3f}"}
        resp: web.StreamResponse | None = None
        prefilled = False
        completed = False
        reply: list[str] = []

        def mark_prefilled():
            nonlocal prefilled
            if not prefilled:
                prefilled = True
                fl.first_token_at = time.perf_counter()
                row["router_ttft_s"] = round(fl.first_token_at - t0, 4)
                self.index.on_prefilled(d.wid, info.blocks)

        try:
            up = await self._open_upstream(session, load.url + request.path, body, row)
            async with up:
                row["status"] = up.status
                if up.status != 200 or not body.get("stream"):
                    data = await up.read()
                    if up.status == 200:
                        mark_prefilled()
                        try:
                            self._record_usage(row, json.loads(data).get("usage"))
                        except ValueError:
                            pass
                    return web.Response(body=data, status=up.status, headers={
                        **headers, "Content-Type": up.headers.get("Content-Type", "application/json")})
                resp = web.StreamResponse(status=200, headers={
                    **headers, "Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
                await resp.prepare(request)
                buf = b""
                async for chunk in up.content.iter_any():
                    await resp.write(chunk)
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        self._inspect_line(line.strip(), row, mark_prefilled, reply)
                if buf.strip():
                    self._inspect_line(buf.strip(), row, mark_prefilled, reply)
                await resp.write_eof()
                completed = True
                return resp
        except Exception as e:  # noqa: BLE001
            self.counters["errors"] += 1
            row["error"] = f"{type(e).__name__}: {e}"[:300]
            if resp is None:
                return web.json_response({"error": row["error"]}, status=502, headers=headers)
            return resp
        finally:
            if not prefilled:
                self.index.on_dropped(d.wid, info.blocks)
            elif completed and reply and "messages" in body:
                # the engine also cached the generated reply; a follow-up that sends it back in
                # its history will hit it, so the router's view includes it too
                self.index.on_extended(d.wid, blocks_with_reply(
                    body["messages"], "".join(reply), self.cost.block_size, self._img_cache))
            load.inflight.pop(rid, None)
            row["router_e2e_s"] = round(time.perf_counter() - t0, 4)
            self.log_rows.append(row)

    async def _maybe_cap(self, body: dict, conv: str, load: WorkerLoad) -> bool:
        cap = self.cfg.image_cap_tokens
        if not cap or "messages" not in body:
            return False
        if conv not in self._capped_conv:
            self._capped_conv[conv] = load.n_decoding() >= self.cfg.cap_when_decoding
        if not self._capped_conv[conv]:
            return False
        changed = False
        for m in body["messages"]:
            if not isinstance(m.get("content"), list):
                continue
            for part in m["content"]:
                url = (part.get("image_url") or {}).get("url", "") if part.get("type") == "image_url" else ""
                if url.startswith("data:"):
                    new = self._small.get(url)
                    if new is None:     # off the event loop: decoding + text detection take ~0.1 s
                        new = await asyncio.to_thread(downscale_data_url, url, cap, self.cfg.protect_text_frac)
                        self._small[url] = new
                    if new != url:
                        part["image_url"]["url"] = new
                        changed = True
        return changed

    # A pooled keep-alive connection can be closed by the worker just as the router reuses it
    # (run 2: one request failed in 6 ms with ServerDisconnectedError, never reaching vLLM).
    # These errors happen before any response byte, so the request never ran: retrying is safe.
    RETRYABLE = (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError,
                 aiohttp.ClientConnectorError)

    async def _open_upstream(self, session: aiohttp.ClientSession, url: str, body: dict,
                             row: dict, attempts: int = 3) -> aiohttp.ClientResponse:
        for attempt in range(attempts):
            try:
                return await session.post(url, json=body, timeout=aiohttp.ClientTimeout(
                    total=self.cfg.request_timeout_s))
            except self.RETRYABLE as e:
                row["retries"] = attempt + 1
                row.setdefault("retry_errors", []).append(type(e).__name__)
                self.counters["retries"] = self.counters.get("retries", 0) + 1
                if attempt == attempts - 1:
                    raise
                await asyncio.sleep(0.05 * (attempt + 1))
        raise RuntimeError("unreachable")

    def _inspect_line(self, line: bytes, row: dict, mark_prefilled, reply: list | None = None) -> None:
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        try:
            obj = json.loads(data)
        except ValueError:
            return
        for ch in obj.get("choices") or []:
            # chat: delta.content; completions: text
            content = (ch.get("delta") or {}).get("content") or ch.get("text")
            if content and reply is not None:
                reply.append(content)
            if content or ch.get("finish_reason"):
                mark_prefilled()
        if obj.get("usage"):
            self._record_usage(row, obj["usage"])

    @staticmethod
    def _record_usage(row: dict, usage: dict | None) -> None:
        if not usage:
            return
        det = usage.get("prompt_tokens_details") or {}
        row["prompt_tokens"] = usage.get("prompt_tokens")
        row["actual_cached_tokens"] = det.get("cached_tokens")
        row["completion_tokens"] = usage.get("completion_tokens")

    # ------------------------------------------------------------------ observability
    def stats(self) -> dict:
        return {
            "policy": self.cfg.policy, "counters": self.counters,
            "workers": [{"name": l.name, "url": l.url, "inflight": l.n_inflight(), "routed": l.routed,
                         "backlog_s": round(l.backlog_s(), 4), "scraped": l.scraped,
                         "index_blocks": len(self.index.caches[i]),
                         "index_capacity": self.index.caches[i].capacity}
                        for i, l in enumerate(self.loads)],
        }

    def metrics_text(self) -> str:
        c = self.counters
        lines = [f"kvroute:requests_total {c['requests']}", f"kvroute:errors_total {c['errors']}",
                 f"kvroute:decision_seconds_sum {c['decision_s_sum']:.6f}"]
        for l in self.loads:
            lines.append(f'kvroute:inflight{{worker="{l.name}"}} {l.n_inflight()}')
            lines.append(f'kvroute:routed_total{{worker="{l.name}"}} {l.routed}')
        return "\n".join(lines) + "\n"

    def write_log(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w") as f:
            for r in self.log_rows:
                f.write(json.dumps(r) + "\n")


PATCH_PX = 28


def downscale_data_url(url: str, cap_tokens: int, protect_text_frac: float = 0.0) -> str:
    """Shrink a base64 image so ceil(w/28) * ceil(h/28) <= cap_tokens; never upscales.
    With protect_text_frac > 0, an image whose detected text covers at least that share of its
    area is returned unchanged. Deterministic, so every turn of a conversation sends the same bytes."""
    from PIL import Image
    head, b64 = url.split(",", 1)
    img = Image.open(io.BytesIO(base64.b64decode(b64)))
    w, h = img.size
    if math.ceil(w / PATCH_PX) * math.ceil(h / PATCH_PX) <= cap_tokens:
        return url
    if protect_text_frac > 0:
        from .textdetect import text_area_frac
        if text_area_frac(img) >= protect_text_frac:
            return url
    s = 1.0
    while math.ceil(w * s / PATCH_PX) * math.ceil(h * s / PATCH_PX) > cap_tokens:
        s *= 0.97
    if s == 1.0:
        return url
    img = img.convert("RGB").resize((max(PATCH_PX, int(w * s)), max(PATCH_PX, int(h * s))))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def messages_of(body: dict) -> list[dict]:
    """The prompt as chat messages, for hashing. /v1/completions sends `prompt` (a string, or a
    list of strings / token ids); it is hashed as one message so identical prompt prefixes map
    to identical blocks."""
    if "messages" in body:
        return body.get("messages") or []
    prompt = body.get("prompt", "")
    if isinstance(prompt, list):
        prompt = " ".join(str(x) for x in prompt)
    return [{"role": "prompt", "content": str(prompt)}]


ROUTER_KEY = web.AppKey("router", Router)
SESSION_KEY = web.AppKey("session", aiohttp.ClientSession)
SCRAPE_KEY = web.AppKey("scrape", asyncio.Task)


def make_app(cfg: RouterConfig) -> web.Application:
    router = Router(cfg)
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app[ROUTER_KEY] = router

    async def on_startup(a):
        # vLLM closes idle keep-alive connections after 5 s (VLLM_HTTP_TIMEOUT_KEEP_ALIVE);
        # aiohttp keeps them for 15 s by default, so the router could reuse a connection the
        # worker had just closed (run 2: one ServerDisconnectedError). Drop ours first.
        a[SESSION_KEY] = aiohttp.ClientSession(connector=aiohttp.TCPConnector(
            limit=1024, keepalive_timeout=3.0))
        a[SCRAPE_KEY] = asyncio.create_task(router.scrape_loop(a[SESSION_KEY]))

    async def on_cleanup(a):
        a[SCRAPE_KEY].cancel()
        try:
            await a[SCRAPE_KEY]
        except asyncio.CancelledError:
            pass
        if cfg.decision_log:
            router.write_log(cfg.decision_log)
        await a[SESSION_KEY].close()

    async def health(_):
        return web.Response(text="ok")

    async def metrics(_):
        return web.Response(text=router.metrics_text(), content_type="text/plain")

    async def stats(_):
        return web.json_response(router.stats())

    async def reset(_):
        router.reset()
        return web.json_response({"success": True})

    async def models(_):
        session = app[SESSION_KEY]
        last = None
        for l in router.loads:
            try:
                async with session.get(l.url + "/v1/models", timeout=aiohttp.ClientTimeout(total=5)) as r:
                    data = await r.read()
                    if r.status == 200:
                        return web.Response(body=data, status=200,
                                            content_type=r.headers.get("Content-Type", "application/json").split(";")[0])
                    last = f"{l.name}: HTTP {r.status}"
            except Exception as e:  # noqa: BLE001
                last = f"{l.name}: {type(e).__name__}"
        return web.json_response({"error": f"no worker answered /v1/models ({last})"}, status=502)

    app.router.add_post("/v1/chat/completions", router.handle)
    app.router.add_post("/v1/completions", router.handle)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/health", health)
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/stats", stats)
    app.router.add_post("/reset", reset)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


class RouterRunner:
    """Run the router in this process (used by experiments and tests).

        async with RouterRunner(cfg) as rr:
            rr.url, rr.router
    """

    def __init__(self, cfg: RouterConfig, host: str = "127.0.0.1", port: int = 0):
        self.cfg, self.host, self.port = cfg, host, port
        self.runner: web.AppRunner | None = None
        self.url = ""

    @property
    def router(self) -> Router:
        return self.runner.app[ROUTER_KEY]  # type: ignore[union-attr]

    async def __aenter__(self) -> "RouterRunner":
        self.runner = web.AppRunner(make_app(self.cfg), access_log=None)
        await self.runner.setup()
        site = web.TCPSite(self.runner, self.host, self.port)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.url = f"http://{self.host}:{port}"
        return self

    async def __aexit__(self, *exc) -> None:
        if self.runner:
            await self.runner.cleanup()


def main() -> None:
    ap = argparse.ArgumentParser(description="KV-cache-aware router (OpenAI-compatible proxy).")
    ap.add_argument("--workers", required=True, help="comma-separated worker base URLs")
    ap.add_argument("--policy", default="cache_aware")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--cost", help="calibration JSON with a cost_model section")
    ap.add_argument("--capacity-blocks", type=int, help="per-worker KV blocks; default: read from /metrics")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--decision-log", default="router_decisions.jsonl")
    ap.add_argument("--image-cap", type=int, default=0, help="downscale images to <= this many tokens")
    ap.add_argument("--cap-when-decoding", type=int, default=0,
                    help="only for conversations starting on a worker with >= this many decoding")
    ap.add_argument("--protect-text", type=float, default=0.0,
                    help="leave images whose detected text covers >= this share of the area uncapped")
    a = ap.parse_args()
    cost = CostModel.from_calibration(a.cost) if a.cost else CostModel(block_size=16)
    cfg = RouterConfig(workers=a.workers.split(","), policy=a.policy, alpha=a.alpha, cost=cost,
                       capacity_blocks=a.capacity_blocks, decision_log=a.decision_log,
                       image_cap_tokens=a.image_cap, cap_when_decoding=a.cap_when_decoding,
                       protect_text_frac=a.protect_text)
    web.run_app(make_app(cfg), host="127.0.0.1", port=a.port, access_log=None)


if __name__ == "__main__":
    main()
