"""Phase 3: router hashing, index, load signals, policies, proxy, and the experiment pipeline."""
import asyncio

import aiohttp
import numpy as np

from bench.loadgen import run as replay
from bench.loadgen import summarize
from bench.mock_worker import MockCluster, MockConfig
from bench.workload import ImagePool, TraceConfig, build_messages, generate_trace
from kvsim.config import CostModel
from router.hashing import prompt_info
from router.index.shadow import ShadowIndex
from router.load import InFlight, WorkerLoad, parse_vllm_metrics
from router.policies import decide, make_policy
from router.server import RouterConfig, RouterRunner

SMALL = TraceConfig(seed=5, active_convs=6, duration_s=30, think_mean_s=3, pool_size=8,
                    images_per_conv=(1, 2), system_words=60, user_words=(5, 10), reply_words=(8, 16))
COST = CostModel(block_size=16, prefill_tokens_per_s=20_000, fixed_overhead_s=0.005,
                 image_cost_multiplier=2.0)


def test_prompt_info_prefix_and_image_weight():
    tr, pool = generate_trace(SMALL), ImagePool()
    conv = max(tr.conversations, key=lambda c: len(c.turns))
    a = prompt_info(build_messages(tr, conv, 0, pool), 16, 2.0)
    b = prompt_info(build_messages(tr, conv, 1, pool), 16, 2.0)
    assert b.blocks[:len(a.blocks) - 1] == a.blocks[:len(a.blocks) - 1]
    assert a.n_image_tokens == sum(256 if r.width == 448 else 384 for r in conv.images)
    # image tokens weigh double: total weight > token count / block size
    assert a.uncached_weight(0) > a.n_tokens / 16
    assert a.uncached_weight(len(a.blocks)) == a.tail_weight


def test_shadow_index_pending_then_resident():
    idx = ShadowIndex([10, 10])
    blocks = (1, 2, 3)
    idx.on_routed(0, blocks)
    assert idx.match(0, blocks) == 3 and idx.resident_match(0, blocks) == 0
    idx.on_prefilled(0, blocks)
    assert idx.resident_match(0, blocks) == 3 and not idx.pending[0]
    idx.on_routed(1, blocks)
    idx.on_dropped(1, blocks)
    assert idx.match(1, blocks) == 0
    idx.set_capacity(0, 2)
    assert len(idx.caches[0]) <= 2


def test_backlog_counts_only_unfinished_prefills():
    w = WorkerLoad("w0", "http://x")
    w.inflight["a"] = InFlight("a", (), 1.0, 2.0, sent_at=100.0)
    w.inflight["b"] = InFlight("b", (), 1.0, 2.0, sent_at=100.0, first_token_at=100.5)
    assert abs(w.backlog_s(now=100.25) - 0.75) < 1e-9
    assert abs(w.backlog_s(now=100.25, blind=True) - 1.75) < 1e-9
    assert w.backlog_s(now=200.0) == 0.0


def test_parse_vllm_metrics_reads_capacity_and_totals():
    text = ('vllm:cache_config_info{block_size="16",num_gpu_blocks="9000",engine="0"} 1.0\n'
            'vllm:num_requests_waiting{engine="0"} 3.0\n'
            'vllm:prefix_cache_hits_total{engine="0"} 1234.0\n# HELP x\n')
    m = parse_vllm_metrics(text)
    assert m == {"num_gpu_blocks": 9000, "block_size": 16, "waiting": 3.0, "prefix_hits": 1234.0}


def test_cache_aware_prefers_cached_worker_until_queue_is_too_long():
    loads = [WorkerLoad("w0", "a"), WorkerLoad("w1", "b")]
    idx = ShadowIndex([1000, 1000])
    msgs = [{"role": "user", "content": " ".join(["word"] * 3000)}]
    info = prompt_info(msgs, 16)
    idx.on_routed(0, info.blocks)
    idx.on_prefilled(0, info.blocks)                       # w0 holds the prefix
    pol = make_policy("cache_aware", 0)
    assert decide(pol, info, "c", loads, idx, COST, 0.0).wid == 0
    # give w0 a prefill backlog longer than recomputing on w1
    loads[0].inflight["x"] = InFlight("x", (), 5.0, 5.0, sent_at=0.0)
    d = decide(pol, info, "c", loads, idx, COST, 0.0)
    assert d.wid == 1 and d.predicted_hit_blocks == 0
    assert decide(make_policy("least_requests", 0), info, "c", loads, idx, COST, 0.0).wid == 1


def test_router_proxies_and_logs_actual_reuse():
    tr, pool = generate_trace(SMALL), ImagePool()

    async def go():
        async with MockCluster(2, MockConfig(time_scale=20, cache_blocks=2000)) as cl:
            async with RouterRunner(RouterConfig(cl.urls, policy="cache_aware", cost=COST)) as rr:
                await asyncio.sleep(0.6)
                recs = await replay(tr, pool, [rr.url], time_scale=20)
                async with aiohttp.ClientSession() as s:
                    async with s.get(rr.url + "/stats") as r:
                        stats = await r.json()
                return recs, list(rr.router.log_rows), stats

    recs, log, stats = asyncio.run(go())
    s = summarize(recs)
    assert s["errors"] == 0 and s["ok"] == tr.n_requests()
    assert set(s["per_worker"]) <= {"w0", "w1"}
    assert len(log) == tr.n_requests() and all("actual_cached_tokens" in r for r in log)
    # on the mock the router's tokenization IS the engine's, so predictions are near exact
    exact = sum(abs(r["predicted_resident_tokens"] - r["actual_cached_tokens"]) <= 16 for r in log)
    assert exact / len(log) > 0.9
    assert all(w["index_capacity"] == 2000 for w in stats["workers"])     # read from /metrics


def test_phase3_pipeline_on_mocks(tmp_path):
    from deploy.phase3 import Phase3Config, run_phase3
    from deploy.validate import validate_phase3
    from bench.workload import RequestOptions

    cfg = Phase3Config(policies=("round_robin", "cache_aware"), active_convs=(6,), duration_s=30,
                       warmup_s=5, time_scale=20, trace_overrides={"think_mean_s": 3.0, "pool_size": 8})

    async def go():
        async with MockCluster(2, MockConfig(time_scale=20, cache_blocks=3000)) as cl:
            return await run_phase3(cl.urls, cfg, tmp_path, COST, ImagePool(),
                                    RequestOptions(model="mock"), progress=lambda *_: None)

    cells = asyncio.run(go())
    rep = validate_phase3(cells)
    assert rep["ok"], [c for c in rep["checks"] if c["status"] == "FAIL"]
    by = {c["policy"]: c["summary"] for c in cells}
    assert by["cache_aware"]["hit_rate"] > by["round_robin"]["hit_rate"]
    assert (tmp_path / "phase3.png").exists()
    assert (tmp_path / "convs6" / "cache_aware" / "decisions.jsonl").exists()


def test_router_passthrough_models_and_completions():
    async def go():
        async with MockCluster(2, MockConfig(time_scale=20)) as cl:
            async with RouterRunner(RouterConfig(cl.urls, policy="cache_aware", cost=COST)) as rr:
                await asyncio.sleep(0.6)
                async with aiohttp.ClientSession() as s:
                    async with s.get(rr.url + "/v1/models") as r:
                        models = (r.status, await r.json())
                    prompt = "Once upon a time " + " ".join(["there was a long story"] * 60)
                    outs = []
                    for suffix in (" and then", " but later"):            # shared prefix
                        body = {"model": "mock", "prompt": prompt + suffix, "max_tokens": 4,
                                "stream": True, "stream_options": {"include_usage": True}}
                        async with s.post(rr.url + "/v1/completions", json=body) as r:
                            text, worker = (await r.text()), r.headers["x-kvroute-worker"]
                        outs.append((r.status, worker, text))
                    body = {"model": "mock", "prompt": prompt, "max_tokens": 3}
                    async with s.post(rr.url + "/v1/completions", json=body) as r:
                        plain = (r.status, await r.json())
                return models, outs, plain, list(rr.router.log_rows)

    models, outs, plain, log = asyncio.run(go())
    assert models[0] == 200 and models[1]["data"][0]["id"] == "mock"
    assert all(status == 200 and '"text"' in text and "[DONE]" in text for status, _, text in outs)
    assert outs[0][1] == outs[1][1]                     # follow-up routed to the cached worker
    assert log[1]["actual_cached_tokens"] > 0.8 * log[1]["prompt_tokens"]
    assert plain[0] == 200 and plain[1]["choices"][0]["text"]
    assert all("router_ttft_s" in r for r in log)


def test_image_weight_is_not_squared_by_attention():
    """Run-1 bug: the image cost multiplier was applied before the quadratic attention term,
    so image-heavy prompts were estimated ~9x too slow. Attention must use raw tokens."""
    cost = CostModel(block_size=16, prefill_tokens_per_s=11_000, image_cost_multiplier=6.0,
                     fixed_overhead_s=0.04, attn_s_per_token_pair=3.2e-7)
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "uuid": f"img{i}", "image_url": {"url": ImagePool().data_url(
            __import__("bench.workload", fromlist=["ImageRef"]).ImageRef(i, 448, 448))}}
        for i in range(8)] + [{"type": "text", "text": "describe " * 200}]}]
    info = prompt_info(msgs, 16, cost.image_cost_multiplier)
    from router.policies import _Req
    est = cost.request_prefill_time(_Req(info, "c"), 0)
    raw, img = info.n_tokens, info.n_image_tokens
    expected = 0.04 + (raw + img * 5.0) / 11_000 + 3.2e-7 * raw * raw / 2
    assert abs(est - expected) < 1e-6
    assert est < 3.0            # the buggy formula gave ~20 s for this 2.3k-token prompt


def test_validation_fails_on_unrealistic_estimates():
    from deploy.validate import validate_phase3
    base = {"errors": 0, "requests": 100, "hit_rate": 0.8, "late_frac": 0.0, "sample_outputs": [],
            "estimate_ratio_n": 50}
    cells = [{"active_convs": 12, "policy": p, "trace_fingerprint": "x", "reset_ok": [True],
              "server": {"prefix_hits": 10.0}, "client_all": {"cached_tokens": 10, "requests": 100},
              "summary": {**base, "estimate_ratio_median": r}}
             for p, r in (("round_robin", 9.0), ("cache_aware", 9.0), ("least_loaded", 1.1))]
    rep = validate_phase3(cells)
    st = {(c["name"].split(":")[0]): c["status"] for c in rep["checks"] if "estimates" in c["name"]}
    assert st["12 convs / cache_aware"] == "FAIL"
    assert st["12 convs / round_robin"] == "WARN"       # doesn't act on estimates
    assert st["12 convs / least_loaded"] == "PASS"
    assert not rep["ok"]


def test_router_retries_a_stale_connection(monkeypatch):
    """Run 2: a reused keep-alive connection was already closed by the worker. The request
    never reached vLLM, so the router must retry instead of returning 502."""
    real_post = aiohttp.ClientSession.post
    calls = {"n": 0}

    def flaky_post(self, url, *a, **kw):
        if str(url).endswith("/v1/chat/completions"):
            calls["n"] += 1
            if calls["n"] == 1:
                async def boom():
                    raise aiohttp.ServerDisconnectedError()
                return boom()
        return real_post(self, url, *a, **kw)

    async def go():
        async with MockCluster(2, MockConfig(time_scale=20)) as cl:
            async with RouterRunner(RouterConfig(cl.urls, policy="cache_aware", cost=COST)) as rr:
                monkeypatch.setattr(aiohttp.ClientSession, "post", flaky_post)
                try:
                    body = {"model": "mock", "messages": [{"role": "user", "content": "hello there"}],
                            "max_tokens": 3}
                    async with aiohttp.ClientSession() as s:
                        async with real_post(s, rr.url + "/v1/chat/completions", json=body) as r:
                            status = r.status
                finally:
                    monkeypatch.setattr(aiohttp.ClientSession, "post", real_post)
                return status, rr.router.log_rows[-1], rr.router.counters

    status, row, counters = asyncio.run(go())
    assert status == 200 and row.get("retries") == 1 and "error" not in row
    assert counters["retries"] == 1 and counters["errors"] == 0


# ------------------------------------------------------------------ cache_aware_v2

def _two_workers_with_prefix_on_w0(backlog_w0: float, cached_on_w0: bool = True):
    loads = [WorkerLoad("w0", "a"), WorkerLoad("w1", "b")]
    idx = ShadowIndex([1000, 1000])
    msgs = [{"role": "user", "content": " ".join(["word"] * 2000)}]
    info = prompt_info(msgs, 16)
    if cached_on_w0:
        idx.on_routed(0, info.blocks)
        idx.on_prefilled(0, info.blocks)
    if backlog_w0:
        loads[0].inflight["x"] = InFlight("x", (), backlog_w0, backlog_w0, sent_at=0.0)
    return loads, idx, info


def test_v2_switching_cost_keeps_a_conversation_whose_cache_is_still_home():
    from router.policies import CacheAwareV2
    loads, idx, info = _two_workers_with_prefix_on_w0(0.0)
    v1, v2 = make_policy("cache_aware", 0), CacheAwareV2(np.random.default_rng(0))
    assert decide(v2, info, "c", loads, idx, COST, 0.0).wid == 0           # turn 1 -> home = w0
    # w0 gets a backlog a bit longer than recomputing the whole prompt on idle w1
    full = COST.request_prefill_time(__import__("router.policies", fromlist=["_Req"])._Req(info, "c"), 0)
    loads[0].inflight["x"] = InFlight("x", (), full * 1.3, full * 1.3, sent_at=0.0)
    assert decide(v1, info, "c", loads, idx, COST, 0.0).wid == 1           # v1 moves (loses cache)
    assert decide(v2, info, "c", loads, idx, COST, 0.0).wid == 0           # v2 stays


def test_v2_moves_freely_once_home_lost_the_cache():
    from router.policies import CacheAwareV2
    loads, idx, info = _two_workers_with_prefix_on_w0(0.0)
    v2 = CacheAwareV2(np.random.default_rng(0))
    assert decide(v2, info, "c", loads, idx, COST, 0.0).wid == 0
    idx.reset()                                                             # home evicted it
    loads[0].inflight["x"] = InFlight("x", (), 0.5, 0.5, sent_at=0.0)
    assert decide(v2, info, "c", loads, idx, COST, 0.0).wid == 1


def test_v2_counts_decoding_requests():
    from router.policies import CacheAwareV2
    loads = [WorkerLoad("w0", "a"), WorkerLoad("w1", "b")]
    for j in range(10):                                   # w0: 10 requests decoding, no backlog
        loads[0].inflight[f"d{j}"] = InFlight(f"d{j}", (), 0.1, 0.1, sent_at=0.0, first_token_at=0.1)
    idx = ShadowIndex([1000, 1000])
    info = prompt_info([{"role": "user", "content": "hello " * 300}], 16)
    assert decide(make_policy("cache_aware", 0), info, "n", loads, idx, COST, 1.0).wid in (0, 1)
    assert decide(CacheAwareV2(np.random.default_rng(0)), info, "n", loads, idx, COST, 1.0).wid == 1


def test_downscale_data_url_caps_tokens_and_is_deterministic():
    import base64, io, math
    from PIL import Image
    from router.server import downscale_data_url
    buf = io.BytesIO()
    Image.new("RGB", (1600, 900), (40, 90, 160)).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    small = downscale_data_url(url, 384)
    assert small == downscale_data_url(url, 384)             # same bytes every turn
    w, h = Image.open(io.BytesIO(base64.b64decode(small.split(",", 1)[1]))).size
    assert math.ceil(w / 28) * math.ceil(h / 28) <= 384
    assert downscale_data_url(small, 4096) == small          # never upscales


def test_router_caps_images_only_for_conversations_started_under_load():
    tr, pool = generate_trace(SMALL), ImagePool()

    async def go(when):
        async with MockCluster(2, MockConfig(time_scale=20, cache_blocks=2000)) as cl:
            cfg = RouterConfig(cl.urls, policy="session_affinity", cost=COST,
                               image_cap_tokens=64, cap_when_decoding=when)
            async with RouterRunner(cfg) as rr:
                await asyncio.sleep(0.6)
                recs = await replay(tr, pool, [rr.url], time_scale=20)
                return recs, list(rr.router.log_rows)

    recs, log = asyncio.run(go(0))                          # always: every image shrinks
    assert summarize(recs)["errors"] == 0
    capped = {r["conv"] for r in log if r["image_capped"]}
    assert capped and all(r["image_capped"] for r in log if r["conv"] in capped)
    _, log = asyncio.run(go(10_000))                         # threshold never reached
    assert not any(r["image_capped"] for r in log)


def test_downscale_leaves_text_heavy_images_alone():
    import base64, io
    import pytest
    pytest.importorskip("rapidocr_onnxruntime")
    from PIL import Image, ImageDraw, ImageFont
    from router.server import downscale_data_url
    img = Image.new("RGB", (1600, 1000), (230, 230, 230))
    d = ImageDraw.Draw(img)
    for i in range(8):
        d.text((40, 40 + i * 120), "Total revenue 12,345 STOP here", fill=(10, 10, 10),
               font=ImageFont.load_default(size=60))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    assert downscale_data_url(url, 384, protect_text_frac=0.05) == url
    assert downscale_data_url(url, 384) != url
