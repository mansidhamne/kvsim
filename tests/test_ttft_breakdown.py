import json

from bench.ttft_breakdown import cell_breakdown, hist_quantile, parse_hist

M = "vllm:request_queue_time_seconds"


def prom(n1, n2, s):
    return (f'{M}_bucket{{le="0.1",model="m"}} {n1}\n{M}_bucket{{le="1.0",model="m"}} {n2}\n'
            f'{M}_bucket{{le="+Inf",model="m"}} {n2}\n{M}_sum{{model="m"}} {s}\n{M}_count{{model="m"}} {n2}\n')


def test_parse_and_quantile():
    h = parse_hist(prom(5, 10, 3.0), M)
    assert h["count"] == 10 and h["sum"] == 3.0
    assert abs(hist_quantile(h, 0.5) - 0.1) < 1e-9
    assert 0.1 < hist_quantile(h, 0.9) < 1.0


def test_cell_breakdown(tmp_path):
    (tmp_path / "metrics_before.json").write_text(json.dumps({"u/metrics": prom(0, 0, 0)}))
    (tmp_path / "metrics_after.json").write_text(json.dumps({"u/metrics": prom(2, 4, 2.0)}))
    rows = [{"conv_id": i, "turn": 0, "ttft_s": 1.0, "error": None} for i in range(4)]
    (tmp_path / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    br = cell_breakdown(tmp_path)
    assert br["llm_queue"]["mean"] == 0.5
    assert br["parts_mean_s"]["queue"] == 0.5 and abs(br["parts_mean_s"]["other"] - 0.5) < 1e-9


def test_mirrored_encoder_route_is_ignored(tmp_path):
    D = "vllm:request_decode_time_seconds"
    txt = prom(2, 4, 2.0) + f'{D}_sum{{model="m"}} 5.0\n{D}_count{{model="m"}} 4\n'
    (tmp_path / "metrics_before.json").write_text(json.dumps({"u/metrics": "", "u/metrics_encoder": ""}))
    (tmp_path / "metrics_after.json").write_text(json.dumps({"u/metrics": txt, "u/metrics_encoder": txt}))
    (tmp_path / "requests.jsonl").write_text(json.dumps({"conv_id": 0, "turn": 0, "ttft_s": 1.0, "error": None}))
    br = cell_breakdown(tmp_path)
    assert "encoder_queue" not in br and br["parts_mean_s"]["encoder_instance"] == 0.0
