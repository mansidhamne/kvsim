"""Roofline for one T4 serving a small VLM: which phase is limited by what, and how close the
fitted step costs (calibration/results/step_cost_t4.json) are to the hardware limits.

Per step:   time >= max(FLOPs / peak_flops, bytes / peak_bandwidth)
  decode   (B sequences, mean context C): reads all weights once + every sequence's KV cache;
           ~2 FLOPs per weight per sequence -> arithmetic intensity ~B FLOP/byte, far below the
           T4 ridge (~200), so decode is memory-bound until batches of ~200.
  prefill  (n tokens): weights read once, 2*P*n FLOPs -> compute-bound past a few hundred tokens.
  encoder  (one image): ViT over every patch, attention quadratic in patches, no FlashAttention
           on sm75 -> compute-bound and slower per token than LLM prefill.

    python -m bench.roofline                       # Qwen2-VL-2B (the model the runs used)
    python -m bench.roofline --hf-config config.json   # any HF config, e.g. Qwen3-VL-2B
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class GPU:
    name: str = "Tesla T4"
    peak_tflops: float = 65.0        # fp16 tensor cores, at boost clock (spec sheet)
    peak_gbps: float = 320.0         # GDDR6
    # what a real kernel gets: T4s throttle to ~1.1 GHz under sustained load (70 W cap)
    eff_flops: float = 0.35
    eff_bw: float = 0.75


@dataclass(frozen=True)
class LLM:
    name: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    tied: bool
    bytes_per: int = 2

    @property
    def params(self) -> float:
        attn = self.hidden * self.head_dim * (self.heads * 2 + self.kv_heads * 2)
        mlp = 3 * self.hidden * self.intermediate
        emb = self.vocab * self.hidden * (1 if self.tied else 2)
        return self.layers * (attn + mlp) + emb

    @property
    def matmul_params(self) -> float:   # embedding lookup does no FLOPs; LM head does
        return self.params - self.vocab * self.hidden * (0 if self.tied else 1)

    @property
    def kv_bytes_per_token(self) -> int:
        return self.layers * 2 * self.kv_heads * self.head_dim * self.bytes_per


@dataclass(frozen=True)
class ViT:
    layers: int
    hidden: int
    intermediate: int
    patch: int
    merge: int                        # LLM image token = merge x merge patches
    glu: bool = False

    @property
    def params(self) -> float:
        mlp = (3 if self.glu else 2) * self.hidden * self.intermediate
        return self.layers * (4 * self.hidden ** 2 + mlp)

    def flops_per_image(self, llm_tokens: int) -> float:
        p = llm_tokens * self.merge ** 2                        # patches
        dense = 2 * self.params * p
        attn = self.layers * 4 * p * p * self.hidden            # QK^T and AV, full attention
        return dense + attn


QWEN2_VL_2B = (LLM("Qwen2-VL-2B (LLM)", 28, 1536, 12, 2, 128, 8960, 151936, tied=True),
               ViT(32, 1280, 5120, 14, 2))


def from_hf_config(path: str) -> tuple[LLM, ViT | None]:
    c = json.loads(Path(path).read_text())
    t = c.get("text_config", c)
    llm = LLM(c.get("_name_or_path") or c.get("model_type", "model"), t["num_hidden_layers"], t["hidden_size"],
              t["num_attention_heads"], t.get("num_key_value_heads", t["num_attention_heads"]),
              t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"], t["intermediate_size"],
              t["vocab_size"], bool(c.get("tie_word_embeddings", t.get("tie_word_embeddings", False))))
    v = c.get("vision_config")
    vit = None
    if v:
        hid = v.get("hidden_size") or v.get("embed_dim")
        inter = v.get("intermediate_size") or int(hid * v.get("mlp_ratio", 4))
        vit = ViT(v.get("depth") or v.get("num_hidden_layers"), hid, inter, v.get("patch_size", 14),
                  v.get("spatial_merge_size", 2), glu=v.get("hidden_act", "") in ("silu", "swiglu"))
    return llm, vit


def decode_step(llm: LLM, gpu: GPU, batch: int, ctx: float) -> dict:
    flops = 2 * llm.matmul_params * batch + 4 * llm.layers * llm.heads * llm.head_dim * ctx * batch
    bytes_ = llm.params * llm.bytes_per + llm.kv_bytes_per_token * ctx * batch
    return _bound(flops, bytes_, gpu)


def prefill(llm: LLM, gpu: GPU, n: int, ctx: float = 0) -> dict:
    flops = 2 * llm.matmul_params * n + 4 * llm.layers * llm.heads * llm.head_dim * n * (ctx + n / 2)
    bytes_ = llm.params * llm.bytes_per + llm.kv_bytes_per_token * (ctx + n)
    return _bound(flops, bytes_, gpu)


def encoder(vit: ViT, gpu: GPU, llm_tokens: int) -> dict:
    flops = vit.flops_per_image(llm_tokens)
    bytes_ = vit.params * 2 + llm_tokens * vit.merge ** 2 * vit.hidden * 2 * vit.layers * 4
    return _bound(flops, bytes_, gpu)


def _bound(flops: float, bytes_: float, gpu: GPU) -> dict:
    t_c = flops / (gpu.peak_tflops * 1e12)
    t_m = bytes_ / (gpu.peak_gbps * 1e9)
    t_ce = flops / (gpu.peak_tflops * 1e12 * gpu.eff_flops)
    t_me = bytes_ / (gpu.peak_gbps * 1e9 * gpu.eff_bw)
    return {"flops": flops, "bytes": bytes_, "intensity": flops / bytes_,
            "bound": "compute" if t_c > t_m else "memory",
            "t_peak_s": max(t_c, t_m), "t_realistic_s": max(t_ce, t_me)}


def compare_fit(llm: LLM, vit: ViT, gpu: GPU, cost: dict) -> list[tuple[str, float, float, str]]:
    """(term, fitted seconds, roofline seconds at realistic efficiency, comment)."""
    rows = []
    w = llm.params * llm.bytes_per / (gpu.peak_gbps * 1e9 * gpu.eff_bw)
    rows.append(("decode step floor (read weights)", cost["base_s"], w, "memory-bound"))
    kv = llm.kv_bytes_per_token / (gpu.peak_gbps * 1e9 * gpu.eff_bw)
    rows.append(("per context token in decode (read KV)", cost["per_ctx_token_s"], kv, "memory-bound"))
    pf = 2 * llm.matmul_params / (gpu.peak_tflops * 1e12 * gpu.eff_flops)
    rows.append(("per prefill token", cost["per_prefill_token_s"], pf, "compute-bound"))
    enc = encoder(vit, gpu, 600)["t_realistic_s"] / 600
    rows.append(("encoder per image token (600-token image)", cost["encoder_per_image_token_s"], enc, "compute-bound"))
    flops_dec = 2 * llm.matmul_params / (gpu.peak_tflops * 1e12 * gpu.eff_flops)
    rows.append(("per extra sequence in decode", cost["per_decode_s"], flops_dec,
                 "fit >> roofline: per-sequence overhead (sampling, scheduling, eager launches)"))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-config")
    ap.add_argument("--cost", default="calibration/results/step_cost_t4.json")
    ap.add_argument("--out")
    a = ap.parse_args()
    gpu = GPU()
    llm, vit = from_hf_config(a.hf_config) if a.hf_config else QWEN2_VL_2B
    ridge = gpu.peak_tflops * 1e12 / (gpu.peak_gbps * 1e9)
    print(f"{gpu.name}: {gpu.peak_tflops} TFLOP/s fp16, {gpu.peak_gbps} GB/s -> ridge {ridge:.0f} FLOP/byte")
    print(f"{llm.name}: {llm.params / 1e9:.2f} B params, KV {llm.kv_bytes_per_token / 1024:.1f} KiB/token"
          + (f"; vision {vit.params / 1e6:.0f} M params" if vit else ""))
    print("\nphase                                  intensity  bound    t@peak   t@realistic")
    cases = [(f"decode B={b} ctx=1500", decode_step(llm, gpu, b, 1500)) for b in (1, 8, 32, 128)]
    cases += [(f"prefill {n} tokens", prefill(llm, gpu, n)) for n in (64, 512, 2048)]
    if vit:
        cases += [(f"encoder image {t} tokens", encoder(vit, gpu, t)) for t in (256, 756, 1600)]
    for name, r in cases:
        print(f"{name:<38} {r['intensity']:9.1f}  {r['bound']:<7} {r['t_peak_s'] * 1e3:7.1f}ms {r['t_realistic_s'] * 1e3:8.1f}ms")
    out = {"gpu": asdict(gpu), "ridge": ridge, "llm": asdict(llm), "params": llm.params,
           "cases": {n: r for n, r in cases}}
    if vit and Path(a.cost).exists() and not a.hf_config:
        cost = json.loads(Path(a.cost).read_text())
        print("\nfitted step cost vs roofline (realistic efficiency)")
        rows = compare_fit(llm, vit, gpu, cost)
        for term, fit, roof, note in rows:
            print(f"  {term:<44} fit {fit:9.2e}s  roofline {roof:9.2e}s  x{fit / roof:5.2f}  {note}")
        out["fit_vs_roofline"] = rows
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
