# kvsim: KV-cache-aware routing for multimodal LLM serving

A router that sits in front of several vLLM workers and sends each request to the GPU that
already holds the most of its prompt in KV cache, unless that GPU is too busy. Built from a
simulator, then measured on real GPUs with real vision-language chat traffic and a production
prefix trace. A second set of experiments looks inside one engine: where the decode latency tail
of a VLM comes from (the vision encoder), what moving the encoder to its own GPU buys and costs,
and how much capacity routing is worth once measured as goodput.

![Routing policies vs round-robin](results/phase3b/headline.png)

**Results** (2x Tesla T4, vLLM 0.32, Qwen2-VL-2B; each comparison is paired within one seed and
session, numbers are medians and "n/n" is how many seeds agree):

* **Routing on cache state beats cache-blind load balancing on real VLM chats.** With an ample cache,
  keeping a conversation where its KV cache lives cut TTFT p99 by **33-38%** and p50 by 11-13% versus
  round-robin (7/7), with 63-70% more prompt tokens served from cache.
* **On a production trace where users share prefixes, cache-aware routing wins outright**: TTFT p99
  **-26%** and goodput **+12%** vs round-robin, and **+40% reuse** vs session pinning (5/5).
* **On chat traffic, simple session pinning is as good as cache-aware routing** (images almost never
  repeat across conversations). An apparent -8% p99 edge for cache-aware under a scarce cache did not
  replicate in a second session, and is reported as such.
* **Router v2** fixed two flaws measured in v1 (an estimate that ignored decoding requests; moves that
  threw away a still-cached conversation): harmful moves dropped from 4-16 to 2 per run and reuse rose
  13% under a scarce cache; its latency gain over v1 is within run-to-run noise.

Pooled numbers: [`results/phase3b/pooled_paired.json`](results/phase3b/pooled_paired.json); every run's per-request
logs (sanitized), summary and validation report are under [`results/`](results/).

## Inside one engine: the VLM latency tail

Same hardware and traffic (VisionArena), vLLM 0.32. Goodput = the highest load (conversations/s)
at which 90% of requests meet both TTFT <= 2 s and TPOT <= 0.1 s
([`bench/goodput.py`](bench/goodput.py)).

* **Routing is worth ~15% capacity.** Two workers with CUDA graphs (vLLM defaults), loads 0.9-2.1:
  goodput **1.50 conv/s with session affinity vs 1.31 with round-robin** (per seed 1.38-1.62 vs
  1.25-1.45). Under overload TPOT fails first (at 1.8, ~85% of requests still meet TTFT); no
  preemptions, so it is decode batches growing, not KV memory.
  [`results/baseline_curve/`](results/baseline_curve/)
* **The decode tail comes from the vision encoder, not from prefill chunk size.** Shrinking the
  chunked-prefill budget from 4096 to 512 tokens cuts ITL p99 only 13-15% (0.50 -> 0.44 s
  round-robin, 0.43 -> 0.36 s session affinity). **99% of decode stalls over 150 ms overlap an
  uncached image on the same GPU** (vs 7% of ordinary token gaps), and stalls grow with image
  size (median 0.18 s under 400 image tokens, 0.38-0.51 s at 800-1600). vLLM chunks the LLM
  prefill but runs an image's whole encoder in one step. [`results/chunk_sweep/`](results/chunk_sweep/)
* **Moving the encoder to its own GPU removes most stalls** (vLLM encoder disaggregation, one
  prefill+decode worker, both sides `--enforce-eager`): stalls per 1k tokens **33.3 -> 9.0**,
  ITL p99 0.50 -> 0.13 s, TTFT p99 3.2 -> 2.6 s, SLO attainment 0.91 -> 0.96. This setup uses
  2 GPUs against 1. [`results/encoder_split/one_worker/`](results/encoder_split/one_worker/)
* **At equal GPU count the split loses capacity.** Encoder GPU + one LLM GPU vs two colocated
  workers: goodput **0.84 vs >= 1.2 conv/s** (1.2 is the highest load run, so a lower bound). The
  encoder-only instance spends 0.89 ms per image token, 2x an encoder inside a normal worker, and
  saturates. It still keeps the ITL-tail win.
  [`results/encoder_split/equal_gpus/`](results/encoder_split/equal_gpus/)
* **A faster encoder narrows the gap but doesn't close it** (vLLM 0.35, compiled encoder; CUDA
  graphs for the encoder were refused; CUDA graphs on the LLM worker and on both colocated
  workers): split goodput **1.10 conv/s** (seeds 0.96-1.26), up from 0.84, vs colocated **1.44**
  session affinity / **1.32** round-robin. The encoder GPU is still the TTFT bottleneck, and with
  CUDA graphs on both sides the tail advantage shrinks (ITL p99 at 1.2 conv/s: 0.32 s vs
  0.43-0.51 s). The remaining split stalls overlap image-token LLM prefill chunks, so a smaller
  chunk budget on the split was the next test. 3 of 621 requests failed at 1.5 conv/s, seed 1.
  [`results/encoder_split/fast/`](results/encoder_split/fast/)
* **A 512-token chunk budget fixes the split's decode tail but not its capacity.** Same split with
  `--max-num-batched-tokens 512` on the LLM worker: ITL p99 **0.32 -> 0.20 s** at 1.2 conv/s and
  0.52 -> 0.23 s at 1.5 (median stall 0.32 -> 0.20 s), as the engine model predicted. Goodput is
  unchanged within seed noise (1.04 vs 1.10 conv/s) because the split is TTFT-bound; at 0.6
  conv/s ITL p99 rises 0.064 -> 0.102 s. 1 of 513 and 3 of 621 requests failed at 1.5 conv/s.
  [`results/encoder_split/fast_budget512/`](results/encoder_split/fast_budget512/)
* **Why the split loses on TTFT: two stages in series.** From vLLM's per-request histograms
  ([`bench/ttft_breakdown.py`](bench/ttft_breakdown.py), vLLM 0.35, seed 0). Colocated: TTFT
  0.62-0.78 s = prefill including the encoder (0.53-0.63 s) + 0.10-0.15 s HTTP and preprocessing,
  no queueing. Split: TTFT 0.79-1.56 s = encoder instance 0.46-0.81 s, then queue 0-0.09 s and
  LLM prefill 0.28-0.52 s, + 0.06-0.14 s other. Each stage takes nearly as long as the colocated
  worker's whole prefill. Follow-up turns do hit the encoder's cache (119 of 503 at 1.2 conv/s),
  so re-encoding is not the cause. [`results/ttft_breakdown/`](results/ttft_breakdown/)

**A prefix index fed by vLLM's KV-cache events** ([`router/index/events.py`](router/index/events.py))
predicted the engine's cached tokens **exactly on 160/160 requests** with a 600-block pool and 1,651
evictions (0 sequence gaps). Image blocks carry `(mm_hash, offset)` in `extra_keys`, where
`mm_hash` is vLLM's hash of the decoded image, not a hash of the file bytes, so a router has to
compute it with vLLM's own hasher.
[`results/kv_events_probe/`](results/kv_events_probe/)

**Step-level engine model** ([`kvsim/engine.py`](kvsim/engine.py)): continuous batching, chunked
prefill, an unchunked vision encoder, optional separate encoder. Fitted on 2 of the 16 chunk-sweep
cells, it reproduces all 16 with a median error of 12% per metric (TTFT p50-p99, ITL p50/p99,
stall rate; worst 26%). As a goodput predictor it overestimates by 8-15% but ranks policies
correctly, so it picks loads for GPU sweeps rather than replacing them. It overpredicted the
equal-GPU encoder split (1.72 conv/s vs 0.84 measured) because an encoder-only instance is 2x
slower per image token than an encoder inside a worker; the refit cost is in
[`calibration/results/step_cost_t4_epd_encoder.json`](calibration/results/step_cost_t4_epd_encoder.json).
[`results/simulator/`](results/simulator/)

**Roofline check** ([`bench/roofline.py`](bench/roofline.py)): fitted step costs sit within
0.6-1.5x of the T4 roofline. Decode is memory-bound (reading weights ~13 ms/step); the encoder is
1.5x slower than its roofline (no FlashAttention on sm75); each extra sequence in a decode batch
costs ~9x its roofline (scheduling and sampling overhead). vLLM 0.35 still serves Qwen2-VL-2B and
Qwen3-VL-2B on a T4 with these flags ([`results/stack_v035/`](results/stack_v035/)).
[`results/roofline/`](results/roofline/)

## How it works

```
load generator ──► router (OpenAI-compatible proxy) ──► vLLM worker 0 (GPU 0)
 (real traces)        │                              └► vLLM worker 1 (GPU 1)
                      ├ hash the prompt into 16-token blocks (text + image ids)
                      ├ per-worker prefix index: what each GPU holds, incl. generated replies
                      ├ load: requests in flight, prefill backlog, scraped /metrics
                      ├ policy picks a worker; reply streams back unchanged
                      └ logs predicted vs actual cached tokens for every request
```

| policy | rule |
|---|---|
| round-robin, least-requests | cache-blind baselines |
| session affinity | a conversation stays on the GPU of its first turn |
| cache-aware (v1) | lowest estimated time to first token: prefill backlog + prefill of the uncached part (same code as the simulator's policy) |
| cache-aware v2 | v1 x (1 + 0.02 x requests in flight), plus a switching cost when the home GPU still holds the conversation |

The cost model is measured on the T4: prefill = 43 ms + n / 11,100 tok/s + a quadratic attention term
(3.2e-7 s x n x (cached + n/2)), image tokens ~5.9x a text token
([`calibration/results/phase2/`](calibration/results/phase2/)).

## Workloads

| | source | used for |
|---|---|---|
| **VisionArena-Chat** | real user-VLM conversations (LMArena, 199k total; runs sample from ~9k in 2 of 43 shards): real images, questions, turn counts; follow-ups carry the model's own replies | headline experiments |
| **ServeGen** (Alibaba) | real think time between turns (median 274 s; compressed 10x so runs fit a session) | timing |
| **Mooncake** (Kimi) | one hour of production requests with block hashes: prefix sharing across users, real arrival times | production pattern |
| synthetic | the original generator (3-8 turns, 2-6 images) | controlled sweeps |

Profiling the real data changed the picture: 78% of real VLM chats are a single question, images
almost never repeat across conversations, and real users think for minutes, so the best possible
reuse is ~0.2-0.3 of prompt tokens instead of the 0.86 the synthetic traffic implied.

## Methodology (what makes the numbers trustworthy)

* Every policy replays the **same trace** on the **same workers**; all caches (prefix, multimodal,
  encoder) are reset between policies; a warm-up replay runs first; the **policy order rotates** with
  the seed; comparisons are **paired** within a seed and session, over 2-7 seeds and 2 Kaggle sessions.
* **Validation fails a run** for errors, missing measurements, a cold request that hit the cache,
  unequal work across policies, unrealistic router estimates, or degenerate model output (an fp16
  sanity question is asked first). Validation caught a cost-model bug (image weight inside the
  quadratic attention term: estimates 9x too high), a tokenizer undercount on CJK text, and a
  keep-alive race in the proxy, all fixed and covered by tests.
* Run-to-run noise is measured, not assumed: between sessions, TTFT p99 moves ~7-14%, so smaller
  p99 differences are not claimed.

## Limitations

Two small GPUs (T4, no FlashAttention) and a 2B model; think times compressed 10x; the router's
view of each cache is built from its own routing decisions, so under a scarce cache it drifts
(87-91% of predictions within 5 points vs 99% otherwise); one router process. The KV-events index
is validated on text but not yet wired into a routing policy. Engine experiments have ~200-900
requests per cell, so p99s are noisy; the first two encoder-split runs use `--enforce-eager`.

## Reproduce

```bash
pip install -e ".[dev,router,traces]"
pytest                                    # 97 tests, ~45 s, no GPU
# whole pipeline on mock workers (laptop)
python -m bench.mock_worker --n 2 --base-port 8001 --time-scale 10 --cache-blocks 3000 &
python -m deploy.kaggle_run phase3b --workload mooncake --external http://127.0.0.1:8001,http://127.0.0.1:8002 \
    --loads 1 --seeds 0 --duration 60 --warmup 10 --session-warmup 10 --time-scale 10 --out results/mock
```

GPU runs: the `deploy/kaggle_*.ipynb` notebooks on a free Kaggle 2x T4 notebook (routing:
[`kaggle_phase3b.ipynb`](deploy/kaggle_phase3b.ipynb); engine experiments: `kaggle_chunk_sweep`,
`kaggle_baseline_curve`, `kaggle_encoder_split*`, `kaggle_ttft_breakdown`, `kaggle_kv_events`,
`kaggle_stack_probe`).

Analysis, no GPU: `python -m bench.goodput` (goodput and attainment curves), `bench.itl_stalls`
(stall attribution), `bench.ttft_breakdown`, `bench.sim_fit` / `bench.sim_validate` / `bench.sim_sweep` (engine model),
`bench.roofline`.

## Repository

```
router/       the router: proxy, prompt hashing, prefix indexes (shadow, KV events), load signals, policies
bench/        load generator, mock vLLM worker, trace builders, analysis (goodput, stalls, roofline, engine model fit)
deploy/       vLLM launcher, encoder-split server, calibration, experiment runner, probes, Kaggle notebooks
kvsim/        discrete-event simulator (policies shared with the router) and the step-level engine model
results/      routing runs (phase3, phase3b) and engine experiments (sanitized)
```

| phase | what |
|---|---|
| 0 | discrete-event simulator + Ollama/M1 calibration (`kvsim/`, `experiments/`, `calibration/`) |
| 1 | real-image workload, mock vLLM worker, load generator (`bench/`) |
| 2 | vLLM on a T4: smoke checks, measured cost model (`deploy/calibrate.py`) |
| 3 | router on 2x T4, synthetic traffic (`router/`, `deploy/phase3.py`) |
| 3b | real traffic, scarce caches, repeated seeds, router v2 (`bench/traces/`, `deploy/phase3b.py`) |
| engine | goodput curves, chunk sweep, encoder split, KV events, step model, roofline (`kvsim/engine.py`, `deploy/epd.py`, `router/index/events.py`) |

## Data and licenses

VisionArena-Chat is used under LMArena's terms, which forbid redistribution: it is downloaded on
the GPU machine only, and committed results contain no prompts, images or model replies
(`deploy/sanitize_results.py`). ServeGen (Apache-2.0) and Mooncake (Apache-2.0) are credited where
used; only derived statistics are committed.
