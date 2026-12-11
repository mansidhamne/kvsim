"""Step-level model of one vLLM V1 engine: continuous batching, chunked prefill, a vision encoder
that is NOT chunked, and an optional separate encoder instance (E+PD).

Replaces the request-level FIFO model in `worker.py` for latency questions. Each engine step:

  1. every request that is decoding gets 1 token;
  2. requests already prefilling continue, then waiting requests start (FCFS), each taking a chunk
     of the remaining per-step token budget (`max_num_batched_tokens`), up to `max_num_seqs`;
  3. a request whose images still need encoding runs its WHOLE vision encoder in the first step
     that schedules it (vLLM computes an image's embeddings in one go, then caches them; only the
     language-model part of the image tokens is chunked);
  4. the step takes
        base + per_decode * n_decode + per_ctx * decode context tokens
        + per_prefill * prefill tokens + attn * sum(chunk * (done + chunk / 2))
        + encoder time of the images started this step (colocated only)
     and every request in it emits its token at the end of the step.

With `encoder="separate"`, images are encoded on their own FIFO server before the request reaches
the engine, and the engine pays `load_per_image_token` to read the embeddings instead.

The model takes requests as measured (prompt tokens, cached tokens, image tokens, output tokens,
arrival time), so it can replay a real run and be checked against it (bench/sim_validate.py).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class StepCost:
    base_s: float = 0.016               # fixed cost of a step (kernel launches, sampling)
    per_decode_s: float = 0.0006        # per decoding sequence in the step
    per_ctx_token_s: float = 2.0e-7     # per token of decode context read (KV bandwidth)
    per_prefill_token_s: float = 9.0e-5 # per prefill token (GEMMs)
    attn_s: float = 3.2e-7              # x chunk x (done + chunk / 2): prefill attention
    encoder_per_image_token_s: float = 4.45e-4  # vision encoder, whole image at once
    separate_encoder_per_image_token_s: float | None = None  # encoder-only instance (None: same)
    load_per_image_token_s: float = 2.0e-5      # read embeddings from the encoder instance (E+PD)
    ttft_overhead_s: float = 0.03       # HTTP, router, preprocessing outside the engine


@dataclass(frozen=True)
class EngineConfig:
    max_num_batched_tokens: int = 2048
    max_num_seqs: int = 256
    encoder: str = "colocated"          # "colocated" | "separate"
    # True: a step that runs a request's vision encoder does not also prefill that request's
    # tokens; its language-model prefill starts in the next step. False: same step.
    encoder_own_step: bool = True
    # "separate" only: images with fewer uncached tokens than this are encoded in place by the
    # engine (selective offload); 0 sends every image to the encoder instance
    offload_min_tokens: int = 0


@dataclass
class SimRequest:
    rid: str
    arrival_s: float
    prompt_tokens: int
    cached_tokens: int
    image_tokens: int                   # uncached image tokens that need the encoder
    output_tokens: int
    # filled by the simulation
    ready_s: float = 0.0                # when it can enter the engine (after a separate encoder)
    done_prefill: int = 0
    encoded: bool = False
    first_token_s: float | None = None
    token_times: list[float] = field(default_factory=list)

    @property
    def to_prefill(self) -> int:
        return max(1, self.prompt_tokens - self.cached_tokens)

    @property
    def ttft_s(self) -> float | None:
        return None if self.first_token_s is None else self.first_token_s - self.arrival_s

    def itls(self) -> list[float]:
        t = self.token_times
        return [b - a for a, b in zip(t, t[1:])]


def _separate_encoder(reqs: list[SimRequest], cost: StepCost, min_tokens: int = 0) -> None:
    """One FIFO encoder server in front of the engine (images of >= min_tokens tokens only)."""
    free = 0.0
    per_tok = cost.separate_encoder_per_image_token_s or cost.encoder_per_image_token_s
    for r in sorted(reqs, key=lambda r: r.arrival_s):
        if r.image_tokens and r.image_tokens >= min_tokens:
            start = max(free, r.arrival_s)
            free = start + per_tok * r.image_tokens
            r.ready_s = free
            r.encoded = True
        else:
            r.ready_s = r.arrival_s


def simulate_engine(reqs: list[SimRequest], cost: StepCost, cfg: EngineConfig,
                    stall_s: float = 0.15) -> dict:
    """Run one engine over `reqs` (mutated in place with token times). Returns step statistics."""
    reqs = sorted(reqs, key=lambda r: r.arrival_s)
    if cfg.encoder == "separate":
        _separate_encoder(reqs, cost, cfg.offload_min_tokens)
    else:
        for r in reqs:
            r.ready_s = r.arrival_s
    pending = deque(sorted(reqs, key=lambda r: r.ready_s))
    waiting: deque[SimRequest] = deque()
    running: list[SimRequest] = []      # admitted: prefilling or decoding
    t, steps, long_steps = 0.0, 0, 0
    while pending or waiting or running:
        while pending and pending[0].ready_s <= t:
            waiting.append(pending.popleft())
        if not waiting and not running:
            t = pending[0].ready_s
            continue
        budget = cfg.max_num_batched_tokens
        decoding = [r for r in running if r.first_token_s is not None]
        n_dec = len(decoding)
        budget -= n_dec
        ctx = sum(r.prompt_tokens + len(r.token_times) for r in decoding)
        chunks: list[tuple[SimRequest, int]] = []
        enc_tokens = 0
        load_tokens = 0
        for r in running:
            if r.first_token_s is None and budget > 0:
                c = min(r.to_prefill - r.done_prefill, budget)
                chunks.append((r, c))
                budget -= c
        while waiting and budget > 0 and len(running) < cfg.max_num_seqs:
            r = waiting.popleft()
            running.append(r)
            if r.image_tokens and not r.encoded:
                enc_tokens += r.image_tokens
                r.encoded = True
                if cfg.encoder_own_step:
                    continue
            elif r.image_tokens and cfg.encoder == "separate" and r.image_tokens >= cfg.offload_min_tokens:
                load_tokens += r.image_tokens
            c = min(r.to_prefill, budget)
            chunks.append((r, c))
            budget -= c
        pre = sum(c for _, c in chunks)
        attn = sum(c * (r.cached_tokens + r.done_prefill + c / 2) for r, c in chunks)
        dt = (cost.base_s + cost.per_decode_s * n_dec + cost.per_ctx_token_s * ctx
              + cost.per_prefill_token_s * pre + cost.attn_s * attn
              + cost.encoder_per_image_token_s * enc_tokens + cost.load_per_image_token_s * load_tokens)
        t += dt
        steps += 1
        long_steps += dt > stall_s
        for r in decoding:
            r.token_times.append(t)
        for r, c in chunks:
            r.done_prefill += c
            if r.done_prefill >= r.to_prefill:
                r.first_token_s = t + cost.ttft_overhead_s
                r.token_times.append(t)
        running = [r for r in running
                   if not (r.first_token_s is not None and len(r.token_times) >= r.output_tokens)]
    return {"steps": steps, "long_steps": long_steps, "end_s": t}


def from_records(records: list[dict]) -> list[SimRequest]:
    """Requests as measured by bench.loadgen (requests.jsonl rows) -> SimRequests."""
    out = []
    for r in records:
        if r.get("status") != 200 or not r.get("ttft_s"):
            continue
        cached = r.get("cached_tokens") or 0
        img = (r.get("mm_tokens") or {}).get("image", 0)
        out.append(SimRequest(
            rid=f"{r['conv_id']}:{r['turn']}", arrival_s=r["sent_s"], prompt_tokens=r["prompt_tokens"],
            cached_tokens=cached, image_tokens=img if cached == 0 else 0,
            output_tokens=max(1, r.get("completion_tokens") or 1)))
    return out


def fresh(reqs: list[SimRequest]) -> list[SimRequest]:
    """Copies with simulation state cleared (to replay the same requests under another config)."""
    return [replace(r, ready_s=0.0, done_prefill=0, encoded=False, first_token_s=None, token_times=[])
            for r in reqs]
