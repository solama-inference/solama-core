"""Independently exercise signed attention boundary frames across a 64-position job."""

import json
import random
import struct
from pathlib import Path
import argparse

import check67 as m
from session67 import COMMAND, sha, word, extra_calls, MAX
from solders.transaction_metadata import FailedTransactionMetadata
from pins67 import HERE


def block(rng, count):
    return struct.pack(f"<{count}f", *(rng.uniform(-1, 1) for _ in range(count)))


def case(mode, prior):
    test = m.SignedProtocol()
    test.setUp()
    test.begin((198,), False)
    state = bytearray(test.data)
    struct.pack_into("<I", state, m.PREVIOUS, prior)
    struct.pack_into("<I", state, m.CURSOR, 1)
    struct.pack_into("<I", state, 21504, prior)
    current = 21504 + 18448
    start = m.CACHE + 28 * m.CONTEXT * 32
    if mode == "mixed":
        rng = random.Random(prior + 701)
        state[current - 6144 : current] = block(rng, 1536)
        state[start : start + prior * 2048] = block(rng, 512 * prior)
        state[current : current + 2048] = block(rng, 512)
    elif mode == "uniform":
        pair = bytes(1024) + struct.pack("<f", 1.0) * 256
        state[start : start + prior * 2048] = pair * prior
        state[current : current + 2048] = pair
    page = bytes(32) + COMMAND.pack(27, 9, 0, 1, 10, 2, 0)
    state[40:72] = sha(page)
    test.seed(state)
    seen = []
    for i in range(1 + extra_calls(prior)):
        tx = test.c.frame(i + 1, b"ATT" if i else page, test.block)
        test.assertTrue(all(tx.verify_with_results()))
        r = test.vm.send_transaction(tx)
        if isinstance(r, FailedTransactionMetadata):
            raise ValueError((mode, prior, i, str(r)[:500]))
        test.fees += r.fee()
        test.assertEqual(r.return_data().program_id, test.pid)
        ret = r.return_data().data
        last = i == extra_calls(prior)
        test.assertEqual(ret[:8], word(i + 1) + bytes([27, 9, 0, int(last)]))
        test.assertEqual(len(ret), 41 if last else 9)
        test.assertEqual(ret[-1], 1)
        if last:
            if mode != "mixed":
                scale = struct.unpack("<f", struct.pack("<f", 1.0 / (prior + 1)))[0]
                expected = (
                    bytes(1280 * 4)
                    + struct.pack(
                        "<f", (prior + 1) * scale if mode == "uniform" else 0.0
                    )
                    * 256
                )
                test.assertEqual(ret[8:-1], sha(expected), (mode, prior))
        seen.append(r.compute_units_consumed())
    test.assertTrue(0 < min(seen) <= max(seen) <= MAX)
    test.abort()
    return seen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    m.RUN = args.run
    expected = json.loads((HERE / "evidence/attention.json").read_bytes())
    for mode in ("zero", "mixed", "uniform"):
        series = [case(mode, i) for i in range(64)]
        if series != expected[mode]:
            raise ValueError(f"Attention CU differs for {mode}")
        peak, pos = max((max(v), i) for i, v in enumerate(series))
        print(
            f"{mode}   {sum(map(len, series))} frames   peak {peak:,} CU at position {pos}"
        )
