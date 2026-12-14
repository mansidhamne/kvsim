from kvsim.engine import EngineConfig, SimRequest, StepCost, fresh, simulate_engine

COST = StepCost(base_s=0.01, per_decode_s=0.0, per_ctx_token_s=0.0, per_prefill_token_s=1e-4,
                attn_s=0.0, encoder_per_image_token_s=1e-3, load_per_image_token_s=0.0,
                ttft_overhead_s=0.0)


def req(rid, t, prompt, out, img=0, cached=0):
    return SimRequest(rid, t, prompt, cached, img, out)


def test_chunked_prefill_takes_ceil_steps():
    r = req("a", 0.0, 5000, 1)
    stats = simulate_engine([r], COST, EngineConfig(max_num_batched_tokens=512))
    assert stats["steps"] == 10                       # ceil(5000 / 512)
    assert abs(r.ttft_s - (10 * 0.01 + 5000 * 1e-4)) < 1e-9


def test_cached_tokens_skip_prefill():
    a, b = req("a", 0.0, 1000, 1), req("b", 0.0, 1000, 1, cached=900)
    simulate_engine([a], COST, EngineConfig())
    simulate_engine([b], COST, EngineConfig())
    assert b.ttft_s < a.ttft_s


def test_colocated_encoder_stalls_decode_and_separate_encoder_does_not():
    decoder = req("d", 0.0, 100, 200)
    image = req("i", 0.5, 900, 1, img=800)            # 0.8 s of encoder work
    reqs = [decoder, image]
    simulate_engine(reqs, COST, EngineConfig(encoder="colocated"))
    assert max(decoder.itls()) > 0.8
    reqs2 = fresh(reqs)
    simulate_engine(reqs2, COST, EngineConfig(encoder="separate"))
    assert max(reqs2[0].itls()) < 0.2
    assert reqs2[1].ttft_s > 0.8                      # the image request still waits for its encoder


def test_encoder_own_step_splits_encoder_and_prefill():
    d1, i1 = req("d", 0.0, 100, 300), req("i", 0.5, 2000, 1, img=500)
    simulate_engine([d1, i1], COST, EngineConfig(max_num_batched_tokens=4096, encoder_own_step=True))
    d2, i2 = fresh([d1, i1])
    simulate_engine([d2, i2], COST, EngineConfig(max_num_batched_tokens=4096, encoder_own_step=False))
    assert max(d1.itls()) < max(d2.itls())            # two shorter stalls instead of one long one


def test_every_request_gets_all_tokens():
    reqs = [req(str(k), 0.05 * k, 300 + 10 * k, 20 + k, img=200 if k % 3 == 0 else 0) for k in range(30)]
    simulate_engine(reqs, COST, EngineConfig(max_num_batched_tokens=1024))
    assert all(len(r.token_times) == r.output_tokens for r in reqs)
    assert all(b >= a for r in reqs for a, b in zip(r.token_times, r.token_times[1:]))


def test_selective_offload_keeps_small_images_in_place():
    from kvsim.engine import EngineConfig, SimRequest, StepCost, simulate_engine
    mk = lambda: [SimRequest("small", 0.0, 300, 0, 200, 4), SimRequest("big", 0.0, 1300, 0, 1200, 4)]
    cost = StepCost(separate_encoder_per_image_token_s=1e-3)
    reqs = mk()
    simulate_engine(reqs, cost, EngineConfig(encoder="separate", offload_min_tokens=800))
    small, big = reqs
    assert big.ready_s > 1.1 and small.ready_s == 0.0      # only the big image went to the encoder
    reqs = mk()
    simulate_engine(reqs, cost, EngineConfig(encoder="separate"))
    assert reqs[0].ready_s > 0                                # default: everything offloaded


def test_cap_image_shrinks_prompt_and_encoder_work():
    from bench.sim_place import cap_image
    from kvsim.engine import SimRequest, StepCost, encoder_s
    r = SimRequest("1:0", 0.0, prompt_tokens=700, cached_tokens=0, image_tokens=626, output_tokens=10)
    assert cap_image(r, 626, 384) == 384
    assert (r.prompt_tokens, r.image_tokens) == (458, 384)
    c = StepCost(encoder_per_image_s=0.03, encoder_per_image_token_s=2.5e-4, encoder_per_image_token2_s=3.4e-7)
    assert encoder_s(c, 1024) > 4 * encoder_s(c, 256)     # superlinear, as profiled
    assert encoder_s(c, 0) == 0.0
