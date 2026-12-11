import time

import pytest

from router.index.events import (EventIndex, EventSubscriber, decode_batch, encode_batch,
                                 removed_event, stored_event, wait_for)

BS = 4
TOK = list(range(100, 112))          # 3 blocks of 4


def test_decode_array_and_map_forms():
    p = encode_batch([stored_event([1, 2], None, TOK[:8], BS), removed_event([1]),
                      ["AllBlocksCleared"], {"type": "BlockRemoved", "block_hashes": [9], "medium": "GPU"}])
    _, evs, _ = decode_batch(p)
    assert [e["type"] for e in evs] == ["BlockStored", "BlockRemoved", "AllBlocksCleared", "BlockRemoved"]
    assert evs[0]["token_ids"] == TOK[:8] and evs[3]["block_hashes"] == [9]


def test_store_match_remove_clear():
    ix = EventIndex(2, block_size=BS)
    ix.apply_batch(0, 0, encode_batch([stored_event([b"a", b"b"], None, TOK[:8], BS)]))
    ix.apply_batch(0, 1, encode_batch([stored_event([b"c"], b"b", TOK[8:12], BS)]))
    assert ix.match_tokens(0, TOK + [1, 2]) == 12
    assert ix.match_tokens(1, TOK) == 0
    assert ix.match_tokens(0, TOK[:4] + [0, 0, 0, 0]) == 4        # diverges in block 2
    ix.apply_batch(0, 2, encode_batch([removed_event([b"b"])]))
    assert ix.match_tokens(0, TOK) == 4                           # prefix stops at the hole
    ix.apply_batch(0, 3, encode_batch([["AllBlocksCleared"]]))
    assert ix.match_tokens(0, TOK) == 0 and ix.resident_blocks(0) == 0


def test_extra_keys_separate_same_placeholder_tokens():
    ix = EventIndex(1, block_size=BS)
    img = [7] * 4
    ix.apply_batch(0, 0, encode_batch([stored_event([b"x"], None, img, BS, extra_keys=[["imgA"]])]))
    assert ix.match_tokens(0, img, extra_keys=[["imgA"]]) == 4
    assert ix.match_tokens(0, img, extra_keys=[["imgB"]]) == 0
    assert ix.match_tokens(0, img) == 0          # router without the image hash can't claim it


def test_medium_filter_and_gaps_and_unknown_parent():
    ix = EventIndex(1, block_size=BS)
    ix.apply_batch(0, 0, encode_batch([stored_event([b"a"], None, TOK[:4], BS, medium="CPU")]))
    assert ix.resident_blocks(0) == 0
    ix.apply_batch(0, 2, encode_batch([stored_event([b"z"], b"missing", TOK[4:8], BS)]))
    s = ix.stats()[0]
    assert s["gaps"] == 1 and s["unknown_parent"] == 1 and s["resident"] == 0


def test_zmq_roundtrip_with_replay():
    zmq = pytest.importorskip("zmq")
    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    rep = ctx.socket(zmq.ROUTER)
    rport = rep.bind_to_random_port("tcp://127.0.0.1")
    msgs = {0: encode_batch([stored_event([b"a", b"b"], None, TOK[:8], BS)]),
            1: encode_batch([stored_event([b"c"], b"b", TOK[8:12], BS)]),
            2: encode_batch([removed_event([b"a"])])}
    ix = EventIndex(1, block_size=BS)
    sub = EventSubscriber(ix, [f"tcp://127.0.0.1:{port}"], [f"tcp://127.0.0.1:{rport}"]).start()
    seq = lambda i: i.to_bytes(8, "big")
    # slow joiner: keep sending seq 0 until the subscriber has it
    assert wait_for(lambda: (pub.send_multipart([b"kv-events", seq(0), msgs[0]]) or True)
                    and ix.resident_blocks(0) == 2, timeout=5, every=0.05)
    # seq 1 is "lost"; seq 2 arrives -> subscriber asks replay for 1..
    pub.send_multipart([b"kv-events", seq(2), msgs[2]])
    assert rep.poll(3000)
    cid, empty, start = rep.recv_multipart()
    assert int.from_bytes(start, "big") == 1
    for i in (1, 2):
        rep.send_multipart([cid, b"", b"kv-events", seq(i), msgs[i]])
    rep.send_multipart([cid, b"", b"", (-1).to_bytes(8, "big", signed=True), b""])
    assert wait_for(lambda: ix.stats()[0]["last_seq"] == 2 and ix.resident_blocks(0) == 2, timeout=5)
    assert ix.match_tokens(0, TOK) == 0        # block a (root) removed -> no prefix
    sub.stop(); pub.close(); rep.close()
