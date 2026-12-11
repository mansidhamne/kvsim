from bench.roofline import GPU, QWEN2_VL_2B, decode_step, encoder, prefill


def test_params_and_bounds():
    llm, vit = QWEN2_VL_2B
    assert 1.4e9 < llm.params < 1.7e9 and llm.kv_bytes_per_token == 28 * 2 * 2 * 128 * 2
    g = GPU()
    assert decode_step(llm, g, 8, 1500)["bound"] == "memory"
    assert prefill(llm, g, 2048)["bound"] == "compute"
    assert encoder(vit, g, 756)["bound"] == "compute"
    assert encoder(vit, g, 1600)["t_peak_s"] > 2 * encoder(vit, g, 756)["t_peak_s"]   # quadratic attention
