"""Exercise signed CORE 64 boundaries in a fresh LiteSVM per test.

Uses the prepared embeddings and first page. No seeded program state or RPC.
The full session harness tests rejection of an incorrect K/V pair.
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

from session64 import Batch, FUNDING, HERE, MAX, PROMPTS, TAG, sha

RUN: Path


class SignedBatchTests(unittest.TestCase):
    def setUp(self):
        pins = json.loads((HERE / "pins.json").read_bytes())
        code = (RUN / "build/solama_stream64.so").read_bytes()
        self.assertEqual(sha(code).hex(), pins["program"])
        self.schedule = pins["schedules"][7]
        self.pid = Pubkey.from_bytes(sha(code))
        self.client = Batch(self.pid, Keypair())
        budget = ComputeBudget(True)
        budget.compute_unit_limit = MAX
        self.vm = LiteSVM().with_compute_budget(budget).with_sigverify(True)
        self.vm.add_program(self.pid, code)
        self.vm.set_account(self.client.owner, Account(FUNDING, b"", Pubkey.default()))
        self.rent = self.vm.minimum_balance_for_rent_exemption(self.client.size)
        self.fees = 0

    def job(self):
        return self.vm.get_account(self.client.addr)

    def send(self, tx, error=None):
        before = self.job()
        self.assertTrue(all(tx.verify_with_results()))
        receipt = self.vm.send_transaction(tx)
        self.vm.expire_blockhash()
        if error is not None:
            self.assertIsInstance(receipt, FailedTransactionMetadata)
            self.assertEqual(json.loads(receipt.err().to_json()), error)
            self.assertEqual(self.job(), before, "Rejected operation changed job")
            self.fees += receipt.meta().fee()
            return
        self.assertNotIsInstance(receipt, FailedTransactionMetadata)
        self.assertEqual(receipt.return_data().program_id, self.pid)
        self.fees += receipt.fee()
        return receipt.return_data().data

    def start(self, prompts=PROMPTS, error=None):
        tx = self.client.start(prompts, self.vm.latest_blockhash(), self.rent)
        result = self.send(tx, [1, error] if error else None)
        if error is None:
            self.assertEqual(result.hex(), self.schedule["root"])
            self.assertEqual(self.job().data[:8], TAG)
            self.assertEqual(self.job().lamports, self.rent)

    def frame(self, cursor, payload, error=None):
        tx = self.client.frame(cursor, payload, self.vm.latest_blockhash())
        return self.send(tx, [0, error] if error else None)

    def proof(self, token):
        return (RUN / f"emb-{token}.bin").read_bytes()

    def test_bad_openings_are_atomic(self):
        self.start([[785], []], 20)
        self.start([[151936], [785]], 23)
        self.start([[785] * 8, [374]], 20)
        self.assertIsNone(self.job())
        self.start()

    def test_duplicate_prompts_still_have_separate_positions(self):
        self.start(PROMPTS[:3] + [PROMPTS[0]])
        data = self.job().data
        self.assertEqual(data[248:256], bytes([0, 0, 1, 1, 2, 2, 3, 3]))
        self.assertEqual(data[264:272], bytes([0, 1] * 4))
        self.assertEqual(data[280:288], bytes(8))

    def test_early_continuation_and_close_then_abort(self):
        self.start()
        self.send(self.client.advance(0, [[]] * 4, self.vm.latest_blockhash()), [0, 21])
        self.send(self.client.close(True, self.vm.latest_blockhash()), [0, 8])
        out = self.send(self.client.close(False, self.vm.latest_blockhash()))
        self.assertEqual(out, b"ABORT\x01")
        self.assertFalse(self.vm.get_balance(self.client.addr))
        self.assertEqual(self.vm.get_balance(self.client.owner), FUNDING - self.fees)

    def test_embedding_must_match_slot_and_merkle_path(self):
        self.start()
        valid = self.proof(PROMPTS[0][0])
        self.frame(0, self.proof(PROMPTS[1][0]), 31)
        self.frame(0, valid[:-1] + bytes([valid[-1] ^ 1]), 31)
        self.assertEqual(
            self.frame(0, valid)[:8], struct.pack("<IBBBB", 0, 255, 0, 0, 1)
        )
        self.frame(0, valid, 41)

    def test_first_shared_page_is_authenticated(self):
        self.start()
        for i, token in enumerate(t for prompt in PROMPTS for t in prompt):
            self.frame(i, self.proof(token))
        with (RUN / "stream-8.idx").open("rb") as index:
            start, end = struct.unpack("<II", index.read(8))
        self.assertEqual(start, 0)
        with (RUN / "stream-8.bin").open("rb") as stream:
            page = stream.read(end)
        self.assertEqual(sha(page).hex(), self.schedule["root"])
        self.frame(8, page[:-1] + bytes([page[-1] ^ 1]), 32)
        self.assertEqual(self.frame(8, page)[:4], struct.pack("<I", 8))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 check64.py RUN [-v]")
    RUN = Path(sys.argv.pop(1))
    unittest.main()
