"""Signed protocol checks in disposable LiteSVM instances.

The boundary tests explicitly seed intermediate state for short runs. They
check the transitions only. The dialogue runner uses no seeded checkpoints.
"""

import json
from pathlib import Path
import struct
import sys
import unittest

from solders.account import Account
from solders.compute_budget import ComputeBudget
from solders.keypair import Keypair
from solders.litesvm import LiteSVM
from solders.pubkey import Pubkey
from solders.transaction_metadata import FailedTransactionMetadata

from constants import HERE
from session66 import (
    CAPACITY,
    COMMAND,
    CONTEXT,
    FUNDING,
    MAX,
    PREFILL_SKIP,
    TAG,
    WINDOW,
    Conversation,
    extra_calls,
    sha,
    word,
    words,
)

RUN: Path
PINS = json.loads((HERE / "pins.json").read_bytes())
CACHE = 21_504 + CAPACITY * 28_400
CURSOR, END, SEEN, BEST, DONE, N, IDS = 72, 76, 80, 84, 92, 96, 112
PREVIOUS, MODE, RESTORE, LAYER = 368, 372, 373, 374


def read(data, offset):
    return struct.unpack_from("<I", data, offset)[0]


class SignedProtocol(unittest.TestCase):
    def setUp(self):
        binary = (RUN / "build/solama_stream66.so").read_bytes()
        self.assertEqual(sha(binary).hex(), PINS["program"])
        self.pid = Pubkey.from_bytes(sha(binary))
        budget = ComputeBudget(True)
        budget.compute_unit_limit = MAX
        self.vm = LiteSVM().with_compute_budget(budget).with_sigverify(True)
        self.vm.add_program(self.pid, binary)
        self.c = Conversation(self.pid, Keypair())
        self.vm.set_account(self.c.owner, Account(FUNDING, b"", Pubkey.default()))
        self.deposit = self.vm.minimum_balance_for_rent_exemption(self.c.size)
        self.fees = 0

    @property
    def block(self):
        return self.vm.latest_blockhash()

    @property
    def data(self):
        return self.vm.get_account(self.c.addr).data

    def seed(self, data):
        """Place a synthetic boundary snapshot in this test's isolated ledger."""
        self.vm.set_account(self.c.addr, Account(self.deposit, bytes(data), self.pid))

    def send(self, tx, error=None):
        before = self.vm.get_account(self.c.addr)
        self.assertLessEqual(len(bytes(tx)), 4096)
        self.assertTrue(all(tx.verify_with_results()))
        result = self.vm.send_transaction(tx)
        self.vm.expire_blockhash()
        self.fees += 5000 * len(tx.signatures)
        if error is not None:
            self.assertIsInstance(result, FailedTransactionMetadata)
            self.assertEqual(json.loads(result.err().to_json()), [0, error])
            self.assertEqual(self.vm.get_account(self.c.addr), before)
            return
        self.assertNotIsInstance(result, FailedTransactionMetadata)
        self.assertTrue(0 < result.compute_units_consumed() <= MAX)
        self.assertEqual(result.return_data().program_id, self.pid)
        return result.return_data().data

    def begin(self, ids=(151644,), prefill=True):
        opened = self.send(self.c.start(ids, self.block, self.deposit, prefill))
        schedule = PINS["schedules"][len(ids) - 1]
        self.assertEqual(opened.hex(), schedule["root"])
        data = self.data
        self.assertEqual(data[:8], TAG)
        self.assertEqual(data[MODE], int(prefill))
        self.assertEqual(read(data, CURSOR), 0)
        self.assertEqual(
            read(data, END),
            schedule["records"]
            + len(ids)
            - PREFILL_SKIP * prefill
            + 168 * sum(extra_calls(t) for t in range(len(ids))),
        )
        self.assertEqual(self.vm.get_balance(self.c.addr), self.deposit)

    def abort(self):
        self.assertEqual(self.send(self.c.close(False, self.block)), b"ABORT\x01")
        self.assertFalse(self.vm.get_balance(self.c.addr))
        self.assertEqual(self.vm.get_balance(self.c.owner), FUNDING - self.fees)

    def seed_tail(self, cut):
        """Set up the final residual update for a one-lane prefill pass."""
        data = bytearray(self.data)
        cursor = read(data, END) - 1
        page = cut + COMMAND.pack(27, 20, 0, 1, 0, 1536, 0)
        data[40:72] = sha(page)
        struct.pack_into("<I", data, CURSOR, cursor)
        self.seed(data)
        return self.c.frame(cursor, page, self.block)

    def test_seventeen_positions_use_the_wide_schedule(self):
        self.begin([198] * 17, False)
        self.assertEqual(read(self.data, N), 17)
        self.assertEqual(read(self.data, END), 290037)
        self.abort()

    def test_nineteen_positions_consuming_the_prior_turn_marker(self):
        # Seed the end of pass two. Only the continuation and its allocation
        # are under test here. The full runner computes this state itself.
        self.begin((3925,), False)
        state = bytearray(self.data)
        state[40:72] = bytes(32)
        cursor = read(state, END)
        struct.pack_into("<I", state, CURSOR, cursor)
        struct.pack_into("<I", state, PREVIOUS, 17)
        struct.pack_into("<IIII", state, SEEN, 151936, 151645, 0, 1)
        self.seed(state)
        self.send(self.c.advance(cursor, [198] * 19, False, self.block), 22)
        self.send(self.c.advance(cursor, [198] * 18, False, self.block))
        self.assertEqual(read(self.data, N), 19)
        self.assertEqual(read(self.data, PREVIOUS), 18)
        self.assertEqual(read(self.data, IDS + 18 * 4), 151645)
        self.assertEqual(read(self.data, END) - cursor, 316919)
        self.abort()

    def test_open_and_early_continuation(self):
        self.begin((151644, 872, 198))
        self.send(self.c.advance(0, [13], False, self.block), 21)
        self.send(self.c.close(True, self.block), 8)
        self.abort()

    def test_wrong_output_cut(self):
        self.begin()
        self.send(self.seed_tail(bytes(32)), 37)
        self.abort()

    def test_completed_prefill_has_no_winner_and_can_abort(self):
        self.begin()
        self.send(self.seed_tail(bytes.fromhex(PINS["cut"])))
        data = self.data
        self.assertEqual(read(data, DONE), 1)
        self.assertEqual(read(data, SEEN), 0)
        self.assertEqual(read(data, CURSOR), read(data, END))
        self.send(self.c.close(True, self.block), 8)
        self.abort()

    def test_continue_from_prefill_uses_only_supplied_ids(self):
        self.begin()
        self.send(self.seed_tail(bytes.fromhex(PINS["cut"])))
        cursor = read(self.data, CURSOR)
        self.send(self.c.advance(cursor, [], False, self.block), 24)
        self.send(self.c.advance(cursor, [151936], False, self.block), 23)
        self.send(self.c.advance(cursor, [872], 2, self.block), 20)
        self.send(self.c.advance(cursor, [872, 198], False, self.block))
        data = self.data
        self.assertEqual(read(data, N), 2)
        self.assertEqual(read(data, PREVIOUS), 1)
        self.assertEqual(data[IDS : IDS + 12], words([151644, 872, 198]))
        self.assertEqual(data[MODE], 0)
        self.abort()

    def test_predict_to_prefill_inserts_previous_winner_once(self):
        self.begin((198,), False)
        data = bytearray(self.data)
        data[40:72] = bytes(32)
        cursor = read(data, END)
        struct.pack_into("<I", data, CURSOR, cursor)
        struct.pack_into("<IIII", data, SEEN, 151936, 3925, 0, 1)
        self.seed(data)
        self.send(self.c.advance(cursor, [13] * CAPACITY, True, self.block), 22)
        self.send(self.c.advance(cursor, [151645, 198], True, self.block))
        self.assertEqual(read(self.data, N), 3)
        self.assertEqual(self.data[IDS : IDS + 16], words([198, 3925, 151645, 198]))
        self.assertEqual(self.data[MODE], 1)
        self.abort()

    def test_last_position_reserved_for_prediction(self):
        self.begin()
        self.send(self.seed_tail(bytes.fromhex(PINS["cut"])))
        data = bytearray(self.data)
        struct.pack_into("<I", data, PREVIOUS, 62)
        self.seed(data)
        cursor = read(data, CURSOR)
        self.send(self.c.advance(cursor, [22], True, self.block), 22)
        self.send(self.c.advance(cursor, [22], False, self.block))
        self.assertEqual(read(self.data, PREVIOUS), 63)
        self.assertEqual(read(self.data, IDS + 63 * 4), 22)
        self.assertEqual(read(self.data, END) - cursor, 264988 + 1 + 28 * 63 + 168 * 15)
        self.abort()

    def test_restore_beyond_sixteen_positions(self):
        self.begin()
        data = bytearray(self.data)
        layer, position = 27, 35
        struct.pack_into("<I", data, PREVIOUS, position + 1)
        data[RESTORE] = 1
        data[LAYER] = layer
        start = CACHE + 32 * (layer * CONTEXT + position)
        pair = struct.pack("<ff", 0.25, -0.5) * 256
        data[start : start + 32] = sha(pair)
        self.seed(data)
        payload = b"KV" + pair
        self.send(self.c.frame(0, payload[:-1], self.block), 50)
        self.send(self.c.frame(0, b"KV" + bytes(2048), self.block), 51)
        result = self.send(self.c.frame(0, payload, self.block))
        self.assertEqual(result, word(0) + bytes([layer, 23, position, 0, 1]))
        self.assertEqual(self.data[RESTORE], 0)
        offset = CACHE + 28 * CONTEXT * 32 + position * 2048
        self.assertEqual(self.data[offset : offset + 2048], pair)
        self.abort()

    def test_queue_reset_preserves_cursor(self):
        self.begin()
        self.send(self.c.frame(WINDOW, b"ATT", self.block), 41)
        self.assertEqual(self.send(self.c.frame(1, b"ATT", self.block)), b"QUEUED")
        self.send(self.c.frame(1, b"ATT", self.block), 42)
        self.assertEqual(self.send(self.c.tx(b"\x06" + word(0), self.block)), b"RESET")
        self.assertEqual(self.send(self.c.frame(1, b"ATT", self.block)), b"QUEUED")
        self.assertEqual(read(self.data, CURSOR), 0)
        self.abort()

    def test_attention_frame_bands(self):
        expected = [0] * 10 + [1] * 6 + [7] * 16 + [11] * 16 + [15] * 16
        self.assertEqual([extra_calls(p) for p in range(CONTEXT)], expected)

    def test_final_head_pair_at_position_63(self):
        """Zero queries give uniform attention to 64 unit value vectors."""
        self.begin((198,), False)
        data = bytearray(self.data)
        struct.pack_into("<I", data, PREVIOUS, 63)
        struct.pack_into("<I", data, CURSOR, 1)
        struct.pack_into("<I", data, 21504, 63)
        ones = struct.pack("<f", 1.0) * 256
        pair = bytes(1024) + ones
        history = CACHE + 28 * CONTEXT * 32
        data[history : history + 63 * 2048] = pair * 63
        current = 21504 + 18448
        data[current : current + 2048] = pair
        page = bytes(32) + COMMAND.pack(27, 9, 0, 1, 10, 2, 0)
        data[40:72] = sha(page)
        self.seed(data)
        for i in range(16):
            if i == 1:
                self.send(self.c.frame(2, b"KV", self.block), 52)
            body = b"ATT" if i else page
            ack = self.send(self.c.frame(i + 1, body, self.block))
            header = word(i + 1) + bytes([27, 9, 0, i == 15])
            checkpoint = sha(bytes(1280 * 4) + ones) if i == 15 else b""
            self.assertEqual(ack, header + checkpoint + b"\x01")
        self.assertEqual(read(self.data, CURSOR), 17)
        self.abort()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 check66.py RUN [-v]")
    RUN = Path(sys.argv.pop(1))
    unittest.main()
