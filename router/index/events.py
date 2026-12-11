"""Prefix index fed by vLLM KV-cache events: the engine says what it stored and what it
evicted, so the router no longer has to guess (router/index/shadow.py guesses).

This is the mechanism behind llm-d's "precise prefix-cache aware" scheduling. Wire format, as
vLLM 0.32 publishes it (vllm/distributed/kv_events.py), with `--kv-events-config
'{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:PORT", ...}'`:

  ZMQ PUB multipart: [topic, seq (8 bytes, big-endian), msgpack(KVEventBatch)]
  KVEventBatch  = [ts, [event, ...], data_parallel_rank]           (array_like struct)
  event         = tagged struct, "BlockStored" | "BlockRemoved" | "AllBlocksCleared"
    BlockStored:  block_hashes, parent_block_hash, token_ids, block_size, lora_id, medium,
                  lora_name, extra_keys, ...
    BlockRemoved: block_hashes, medium, ...
  Replay: ROUTER socket on replay_endpoint; send [b"", seq (8 bytes)] and get every buffered
  message with seq >= that, then an end marker whose seq is -1.

Events are decoded without a schema (tagged arrays or tagged maps both work), so newer vLLM
fields appended at the end don't break the parser.

Keys. Engine block hashes depend on the engine's hash seed and algorithm, so the router can't
compute them for a NEW prompt. Instead every stored block also gets a *chain key* the router can
compute: hash(parent chain key, the block's token ids, its extra keys). `token_ids` comes in the
event, so the index learns chain keys without knowing the engine's hash function. To match a
prompt, the router needs the engine's token ids (vLLM's /tokenize endpoint applies the chat
template).

Images: image blocks hold placeholder token ids, identical for any two images of the same size.
vLLM puts the image's content hash in `extra_keys`, which the chain key includes. The router can
only reproduce it if it knows that hash, so for image blocks `match` stops at the first image
block unless the caller passes the extra keys (see `match_tokens`). The text before the image
still matches. That gap is the thing to measure, not to assume away.
"""
from __future__ import annotations

import hashlib
import struct
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

STORED_FIELDS = ("block_hashes", "parent_block_hash", "token_ids", "block_size", "lora_id",
                 "medium", "lora_name", "extra_keys")
REMOVED_FIELDS = ("block_hashes", "medium")
ROOT = b"\x00" * 16


# ---------------------------------------------------------------- decoding

def _norm_hash(h: Any) -> Any:
    """Engine hashes arrive as bytes or ints depending on the hash algorithm; keep them hashable."""
    if isinstance(h, (list, tuple)):
        return tuple(h)
    return h


def decode_event(ev: Any) -> dict:
    """One tagged event (array form ["BlockStored", ...] or map form {"type": ...}) -> dict."""
    if isinstance(ev, dict):
        tag = ev.get("type") or ev.get("tag")
        out = {k: v for k, v in ev.items() if k not in ("type", "tag")}
    elif isinstance(ev, (list, tuple)) and ev and isinstance(ev[0], str):
        tag, vals = ev[0], list(ev[1:])
        names = STORED_FIELDS if tag == "BlockStored" else REMOVED_FIELDS if tag == "BlockRemoved" else ()
        out = dict(zip(names, vals))
    else:
        raise ValueError(f"unknown event shape: {type(ev).__name__}")
    out["type"] = tag
    return out


def decode_batch(payload: bytes) -> tuple[float, list[dict], int | None]:
    import msgspec
    obj = msgspec.msgpack.decode(payload)
    if isinstance(obj, dict):
        ts, events, rank = obj.get("ts"), obj.get("events", []), obj.get("data_parallel_rank")
    else:
        ts, events = obj[0], obj[1]
        rank = obj[2] if len(obj) > 2 else None
    return ts, [decode_event(e) for e in events], rank


def encode_batch(events: list[list], ts: float | None = None) -> bytes:
    """For tests and the mock worker: the same layout vLLM sends."""
    import msgspec
    return msgspec.msgpack.encode([ts if ts is not None else time.time(), events, None])


def chain_key(parent: bytes, token_ids: Sequence[int], extra: Any = None) -> bytes:
    h = hashlib.blake2b(parent, digest_size=16)
    h.update(struct.pack(f"<{len(token_ids)}q", *token_ids))
    if extra:
        h.update(repr(extra).encode())
    return h.digest()


# ---------------------------------------------------------------- the index

@dataclass
class _Worker:
    by_engine: dict = field(default_factory=dict)     # engine hash -> chain key
    keys: Counter = field(default_factory=Counter)    # chain key -> copies (per medium)
    last_seq: int | None = None
    gaps: int = 0
    stored: int = 0
    removed: int = 0
    unknown_parent: int = 0
    events_seen: int = 0


class EventIndex:
    """Per-worker set of resident blocks, keyed by chain key, maintained from KV events.

    Same matching interface as ShadowIndex, so a policy can use either:
      match(w, keys) -> number of leading blocks resident on worker w.
    """

    def __init__(self, n_workers: int, block_size: int = 16, medium: str | None = "GPU"):
        self.block_size = block_size
        self.medium = medium        # count only this tier; None = any tier (CPU offload too)
        self.w = [_Worker() for _ in range(n_workers)]
        self.lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.w)

    # -- applying events
    def apply(self, wid: int, ev: dict) -> None:
        st = self.w[wid]
        st.events_seen += 1
        t = ev["type"]
        if t == "AllBlocksCleared":
            st.by_engine.clear()
            st.keys.clear()
            return
        med = ev.get("medium")
        if self.medium and med and str(med).upper() != self.medium:
            return
        if t == "BlockStored":
            toks = list(ev.get("token_ids") or [])
            hashes = [_norm_hash(h) for h in ev.get("block_hashes") or []]
            bs = ev.get("block_size") or self.block_size
            parent_e = _norm_hash(ev.get("parent_block_hash"))
            if parent_e is None:
                parent = ROOT
            elif parent_e in st.by_engine:
                parent = st.by_engine[parent_e]
            else:   # parent evicted or stored before we subscribed: chain can't be rebuilt
                st.unknown_parent += 1
                parent = None
            extras = ev.get("extra_keys") or [None] * len(hashes)
            for i, eh in enumerate(hashes):
                blk = toks[i * bs:(i + 1) * bs]
                if parent is None or len(blk) < bs:
                    break
                k = chain_key(parent, blk, extras[i] if i < len(extras) else None)
                if eh not in st.by_engine:
                    st.keys[k] += 1
                st.by_engine[eh] = k
                st.stored += 1
                parent = k
        elif t == "BlockRemoved":
            for eh in (_norm_hash(h) for h in ev.get("block_hashes") or []):
                k = st.by_engine.pop(eh, None)
                if k is not None:
                    st.removed += 1
                    st.keys[k] -= 1
                    if st.keys[k] <= 0:
                        del st.keys[k]

    def apply_batch(self, wid: int, seq: int | None, payload: bytes) -> list[dict]:
        _, events, _ = decode_batch(payload)
        with self.lock:
            st = self.w[wid]
            if seq is not None:
                if st.last_seq is not None and seq != st.last_seq + 1:
                    st.gaps += 1
                st.last_seq = seq
            for ev in events:
                self.apply(wid, ev)
        return events

    # -- matching
    def keys_for(self, token_ids: Sequence[int], extra_keys: Sequence[Any] | None = None) -> list[bytes]:
        """Chain keys of a prompt's full blocks (the engine only caches full blocks)."""
        out, parent = [], ROOT
        bs = self.block_size
        for i in range(len(token_ids) // bs):
            extra = extra_keys[i] if extra_keys and i < len(extra_keys) else None
            parent = chain_key(parent, token_ids[i * bs:(i + 1) * bs], extra)
            out.append(parent)
        return out

    def match(self, wid: int, keys: Sequence[bytes]) -> int:
        ks = self.w[wid].keys
        n = 0
        for k in keys:
            if k not in ks:
                break
            n += 1
        return n

    def match_tokens(self, wid: int, token_ids: Sequence[int],
                     extra_keys: Sequence[Any] | None = None) -> int:
        """Matched prefix in TOKENS (what usage.prompt_tokens_details.cached_tokens reports)."""
        return self.match(wid, self.keys_for(token_ids, extra_keys)) * self.block_size

    def resident_blocks(self, wid: int) -> int:
        return len(self.w[wid].by_engine)

    def stats(self) -> list[dict]:
        return [{"resident": len(s.by_engine), "stored": s.stored, "removed": s.removed,
                 "gaps": s.gaps, "unknown_parent": s.unknown_parent, "events": s.events_seen,
                 "last_seq": s.last_seq} for s in self.w]


# ---------------------------------------------------------------- subscriber

class EventSubscriber:
    """One background thread per process: SUB sockets to every worker's publisher, applying each
    batch to the index as it arrives. On a sequence gap it asks the worker's replay socket for
    the missed batches (when a replay endpoint is given)."""

    def __init__(self, index: EventIndex, endpoints: Sequence[str],
                 replay_endpoints: Sequence[str | None] | None = None, topic: str = "kv-events"):
        self.index = index
        self.endpoints = list(endpoints)
        self.replay = list(replay_endpoints or [None] * len(endpoints))
        self.topic = topic.encode()
        self._stop = threading.Event()
        self._t: threading.Thread | None = None
        self.log: list[tuple[int, int | None, list[dict]]] = []   # (worker, seq, events), capped
        self.keep_log = 0

    def start(self) -> "EventSubscriber":
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._t:
            self._t.join(timeout=5)

    def _replay(self, ctx, wid: int, start: int) -> None:
        import zmq
        ep = self.replay[wid]
        if not ep:
            return
        s = ctx.socket(zmq.DEALER)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(ep)
        s.send_multipart([b"", start.to_bytes(8, "big")])
        while s.poll(2000):
            parts = s.recv_multipart()
            _, _topic, seqb, payload = parts[-4:] if len(parts) >= 4 else (None, b"", b"", b"")
            seq = int.from_bytes(seqb, "big", signed=True)
            if seq < 0:
                break
            self.index.apply_batch(wid, None, payload)
            with self.index.lock:
                self.index.w[wid].last_seq = seq
        s.close()

    def _run(self) -> None:
        import zmq
        ctx = zmq.Context.instance()
        poller = zmq.Poller()
        socks = []
        for ep in self.endpoints:
            s = ctx.socket(zmq.SUB)
            s.setsockopt(zmq.SUBSCRIBE, self.topic)
            s.connect(ep)
            poller.register(s, zmq.POLLIN)
            socks.append(s)
        while not self._stop.is_set():
            for s, _ in poller.poll(200):
                wid = socks.index(s)
                topic, seqb, payload = s.recv_multipart()
                seq = int.from_bytes(seqb, "big")
                last = self.index.w[wid].last_seq
                if last is not None and seq > last + 1:
                    self._replay(ctx, wid, last + 1)
                    last = self.index.w[wid].last_seq
                    if last is not None and seq <= last:
                        continue
                events = self.index.apply_batch(wid, seq, payload)
                if self.keep_log:
                    self.log.append((wid, seq, events))
                    del self.log[:-self.keep_log]
        for s in socks:
            s.close()


def wait_for(cond, timeout: float = 5.0, every: float = 0.02) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(every)
    return False


def stored_event(hashes: Iterable, parent, token_ids: Sequence[int], block_size: int = 16,
                 medium: str = "GPU", extra_keys=None) -> list:
    """Array-form BlockStored, as vLLM encodes it (for tests / mocks)."""
    return ["BlockStored", list(hashes), parent, list(token_ids), block_size, None, medium, None,
            extra_keys]


def removed_event(hashes: Iterable, medium: str = "GPU") -> list:
    return ["BlockRemoved", list(hashes), medium]
