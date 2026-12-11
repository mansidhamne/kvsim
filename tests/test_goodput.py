import json

from bench.goodput import attainment, collect, curves, goodput, tpot_s


def rec(ttft, e2e, n, start=100.0, error=None):
    return {"conv_id": 0, "turn": 0, "conv_start_s": start, "scheduled_s": start,
            "ttft_s": ttft, "e2e_s": e2e, "completion_tokens": n, "error": error}


def test_tpot():
    assert abs(tpot_s(rec(1.0, 11.0, 101)) - 0.1) < 1e-9
    assert tpot_s(rec(1.0, 1.0, 1)) is None


def test_attainment_counts_errors_and_warmup():
    rs = [rec(1.0, 5.0, 100), rec(3.0, 5.0, 100), rec(1.0, 30.0, 100),
          rec(None, None, 0, error="boom"), rec(9.0, 9.0, 10, start=10.0)]
    a = attainment(rs, 2.0, 0.1, warmup_s=60)
    assert a["n"] == 4 and a["attain"] == 0.25
    assert a["attain_ttft"] == 0.5 and a["attain_tpot"] == 0.5


def test_goodput_interpolates_first_crossing():
    g = goodput([0.5, 1.0, 2.0, 3.0], [1.0, 0.95, 0.85, 0.95], 0.9)
    assert g["bound"] == "exact" and abs(g["value"] - 1.5) < 1e-9


def test_goodput_bounds():
    assert goodput([1, 2], [0.99, 0.95])["bound"] == "lower"
    assert goodput([1, 2], [0.5, 0.2])["value"] is None
    assert goodput([], [])["bound"] == "none"


def test_collect_reads_tree(tmp_path):
    for load, att in ((0.5, [1.0, 1.0]), (1.0, [1.0, 4.0])):
        d = tmp_path / f"load-{load}" / "seed-0" / "round_robin"
        d.mkdir(parents=True)
        lines = [json.dumps({"meta": {"policy": "round_robin"}})]
        lines += [json.dumps(rec(t, t + 5, 100)) for t in att]
        (d / "requests.jsonl").write_text("\n".join(lines))
    rows, raw = collect(tmp_path, 2.0, 0.1, 60.0, label="x")
    cs = curves(rows)
    assert len(cs) == 1 and cs[0]["attain_mean"] == [1.0, 0.5]
    assert abs(cs[0]["goodput"] - 0.6) < 1e-9 and len(raw) == 2
