"""Small signed K/V tests with a synthetic restore checkpoint in an isolated VM.

Only the tests in this module seed a checkpoint. session63.py obtains every
pair and commitment by executing actual signed model instructions.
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

from session63 import (
    CAPACITY,
    FUNDING,
    JOB_BYTES,
    JOB_START,
    MAX,
    PAIR,
    POSITIONS,
    WINDOW,
    Client,
    Frames,
    reference,
    sha,
)

RUN: Path
LAYER = 3
PREFIX = 2
CACHE_START = JOB_START + CAPACITY * JOB_BYTES


def pair(layer, position):
    """Deterministic placeholder vectors for the restore check only."""
    return struct.pack("<ff", layer + 0.25, position + 0.5) * (PAIR // 8)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.pins, _ = reference()
        binary = (RUN / "build/solama_stream63.so").read_bytes()
        self.assertEqual(sha(binary).hex(), self.pins["program"])
        program = Pubkey.from_bytes(sha(binary))
        budget = ComputeBudget(True)
        budget.compute_unit_limit = MAX
        self.vm = LiteSVM().with_compute_budget(budget).with_sigverify(True)
        self.vm.add_program(program, binary)
        self.key = Keypair()
        self.vm.set_account(self.key.pubkey(), Account(FUNDING, b"", Pubkey.default()))

        self.client = Client(program, self.key, CAPACITY, WINDOW)
        self.client.size = 66_560 + CAPACITY * JOB_BYTES + WINDOW * 3840
        deposit = self.vm.minimum_balance_for_rent_exemption(self.client.size)
        opening = self.client.start([785], self.vm.latest_blockhash(), deposit)
        self.assertNotIsInstance(
            self.vm.send_transaction(opening), FailedTransactionMetadata
        )

        # Seed two cached positions so each unit test can start at a restore
        # instruction without re-running the complete first model pass.
        account = self.vm.get_account(self.client.addr)
        data = bytearray(account.data)
        self.assertEqual(data[:8], b"SLMA0063")
        struct.pack_into("<IBB", data, 176, PREFIX, PREFIX, LAYER)
        for layer in (LAYER, LAYER + 1):
            for position in range(PREFIX):
                start = CACHE_START + 32 * (layer * POSITIONS + position)
                data[start : start + 32] = sha(pair(layer, position))
        self.vm.set_account(
            self.client.addr, Account(account.lamports, bytes(data), program)
        )

    def restore(self, cursor, payload, expected_error=None):
        before = self.vm.get_account(self.client.addr)
        tx = self.client.frame(cursor, payload, self.vm.latest_blockhash())
        self.assertTrue(all(tx.verify_with_results()))
        result = self.vm.send_transaction(tx)
        self.vm.expire_blockhash()
        after = self.vm.get_account(self.client.addr)
        if expected_error is not None:
            self.assertIsInstance(result, FailedTransactionMetadata)
            self.assertEqual(json.loads(result.err().to_json()), [0, expected_error])
            self.assertEqual(after, before, "Rejected restore altered job state")
            return
        self.assertNotIsInstance(result, FailedTransactionMetadata)
        self.assertEqual(
            result.return_data().data,
            struct.pack("<IBBBBB", cursor, LAYER, 23, cursor, 0, 1),
        )
        start = CACHE_START + 28 * POSITIONS * 32 + cursor * PAIR
        self.assertEqual(after.data[start : start + PAIR], pair(LAYER, cursor))
        self.assertEqual(after.data[180], PREFIX - cursor - 1)

    def test_one_bit_change_rejected(self):
        block = bytearray(pair(LAYER, 0))
        block[-1] ^= 1
        self.restore(0, b"KV" + bytes(block), 51)

    def test_wrong_position_rejected(self):
        self.restore(0, b"KV" + pair(LAYER, 1), 51)

    def test_wrong_layer_rejected(self):
        self.restore(0, b"KV" + pair(LAYER + 1, 0), 51)

    def test_length_and_marker_required(self):
        self.restore(0, b"KV" + pair(LAYER, 0)[:-1], 50)
        self.restore(0, b"XY" + pair(LAYER, 0), 50)

    def test_two_correct_restores_with_stale_retry(self):
        self.restore(0, b"KV" + pair(LAYER, 0))
        self.restore(1, b"KV" + pair(LAYER, 0), 51)
        self.restore(1, b"KV" + pair(LAYER, 1))

    def test_attention_split_boundary(self):
        schedule = self.pins["schedules"][0]
        for previous in (9, 10, 15):
            frames = Frames([785], previous, schedule)
            split = 6 * 28 if previous >= 10 else 0
            self.assertEqual(
                frames.total, 1 + schedule["records"] + 28 * previous + split
            )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 check63.py RUN [-v]")
    RUN = Path(sys.argv.pop(1))
    unittest.main()
