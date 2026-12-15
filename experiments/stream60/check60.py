"""Short CORE 60 regression tests using only disposable, signed LiteSVM jobs.

Usage: python3 check60.py <local fixture directory> [-v]

No validator, wallet, network, live ledger, or full model run is required.
The fixtures are the local stream, WASM checkpoints and compiled program.
"""

import json
from pathlib import Path
import struct
import sys
import unittest

from solders.account import Account
from solders.compute_budget import ComputeBudget
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.litesvm import LiteSVM
from solders.message import MessageV1
from solders.pubkey import Pubkey
from solders.transaction import VersionedTransaction
from solders.transaction_metadata import FailedTransactionMetadata

from session60 import Audit, Client, MAX, PROMPTS, SALT, sha, word


FUNDING = 30_000_000_000
RUN: Path


def changed(page):
    """Flip a bit of data, leaving its length unchanged."""
    return page[:-1] + bytes([page[-1] ^ 1])


class LocalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.program = (RUN / "build/solama_stream60.so").read_bytes()
        cls.pid = Pubkey.from_bytes(sha(cls.program))

    def setUp(self):
        self.assertEqual(MAX, 1_400_000)
        meter = ComputeBudget(True)
        meter.compute_unit_limit = MAX
        self.vm = (
            LiteSVM()
            .with_compute_budget(meter)
            .with_sigverify(True)
            .with_transaction_history(96)
        )
        self.vm.add_program(self.pid, self.program)
        self.payer = self.fund_test_signer()
        self.paid = 0
        self.peak = 0
        self.longest = 0

    def fund_test_signer(self):
        signer = Keypair()
        self.vm.set_account(signer.pubkey(), Account(FUNDING, b"", Pubkey.default()))
        return signer

    @property
    def block(self):
        return self.vm.latest_blockhash()

    def send(self, tx, error=None):
        """Check the actual program verdict and rollback on every rejection."""
        v1 = isinstance(tx.message, MessageV1)
        if v1:
            self.assertEqual(tx.message.config.compute_unit_limit, MAX)
            self.assertEqual(tx.message.config.loaded_accounts_data_size_limit, 8 << 20)
        else:
            self.assertEqual(len(tx.signatures), 2)  # create and open only
        self.assertTrue(all(tx.verify_with_results()))
        size = len(bytes(tx))
        self.assertLessEqual(size, 4096 if v1 else 1232)
        self.longest = max(self.longest, size)
        before = self.vm.get_account(self.client.addr) if error is not None else None
        result = self.vm.send_transaction(tx)
        # Identical retries must reach the program instead of the replay cache.
        self.vm.expire_blockhash()
        if error is None:
            self.assertNotIsInstance(result, FailedTransactionMetadata)
            meta = result
            self.assertEqual(meta.return_data().program_id, self.pid)
        else:
            self.assertIsInstance(result, FailedTransactionMetadata)
            self.assertEqual(
                json.loads(result.err().to_json()), [0 if v1 else 1, error]
            )
            self.assertEqual(self.vm.get_account(self.client.addr), before)
            meta = result.meta()
        self.assertEqual(meta.fee(), 5000 * len(tx.signatures))
        if tx.message.account_keys[0] == self.payer.pubkey():
            self.paid += meta.fee()
        cu = meta.compute_units_consumed()
        self.assertTrue(0 < cu <= MAX)
        self.peak = max(self.peak, cu)
        return meta.return_data().data if error is None else None

    def open(self, n=1, capacity=None, window=4):
        ids = PROMPTS[n]
        self.client = Client(self.pid, self.payer, capacity or n, window)
        self.audit = Audit(RUN, ids, RUN / f"ref{n}")
        self.addCleanup(self.audit.s.source.close)
        self.rent = self.vm.minimum_balance_for_rent_exemption(self.client.size)
        data = self.send(self.client.start(ids, self.block, self.rent))
        self.assertEqual(data, self.audit.s.digest)
        self.assertEqual(self.vm.get_balance(self.client.addr), self.rent)
        self.assertEqual(
            self.vm.get_balance(self.payer.pubkey()), FUNDING - self.paid - self.rent
        )
        self.check_cursor()

    def check_cursor(self):
        account = self.vm.get_account(self.client.addr)
        self.assertEqual(account.owner, self.pid)
        self.assertEqual(account.data[:40], SALT + bytes(self.payer.pubkey()))
        self.assertEqual(
            struct.unpack_from("<II", account.data, 72),
            (self.audit.i, self.audit.s.total),
        )

    def frame(self, index, body=None, error=None):
        page = self.audit.s.body(index) if body is None else body
        returned = self.send(self.client.frame(index, page, self.block), error)
        if error is None:
            progress = self.audit.read(returned)
            self.check_cursor()
            return progress

    def drain(self):
        self.assertTrue(
            self.audit.read(self.send(self.client.drain(self.audit.i, self.block)))
        )
        self.check_cursor()

    def abort(self):
        self.assertEqual(self.send(self.client.close(False, self.block)), b"ABORT\x01")
        self.assertFalse(self.vm.get_balance(self.client.addr))
        self.assertEqual(self.vm.get_balance(self.payer.pubkey()), FUNDING - self.paid)

    def test_embedding_must_match_the_requested_id(self):
        self.open()
        self.frame(0, changed(self.audit.s.body(0)), 31)
        self.frame(0, (RUN / "emb-9867.bin").read_bytes(), 31)
        self.assertTrue(self.frame(0))
        self.assertEqual(self.audit.ck, 1)
        self.abort()

    def test_changed_authenticated_page(self):
        self.open()
        self.frame(0)
        self.frame(1, changed(self.audit.s.body(1)), 32)
        self.assertTrue(self.frame(1))
        self.abort()

    def test_frame_lengths(self):
        self.open()
        self.frame(0, b"", 42)
        self.frame(0, bytes(3841), 4)
        self.frame(0, self.audit.s.body(0)[:-1], 31)
        self.frame(0)
        self.frame(1, self.audit.s.body(1)[:-1], 32)
        self.frame(1)
        self.abort()

    def test_reordering_across_the_ring_boundary(self):
        self.open()
        for start in (0, 4, 8, 12):
            for i in range(start + 3, start, -1):
                self.assertFalse(self.frame(i))
            self.assertTrue(self.frame(start))
            for _ in range(3):
                self.drain()
        self.assertEqual(self.audit.i, 16)
        self.abort()

    def test_stale_and_duplicate_frames(self):
        self.open()
        self.assertFalse(self.frame(1))
        self.frame(1, error=42)
        self.assertTrue(self.frame(0))
        self.frame(0, error=41)
        self.drain()
        self.frame(1, error=41)
        self.abort()

    def test_admission_window_and_empty_drain(self):
        self.open(window=4)
        self.assertFalse(self.frame(3))
        self.frame(4, error=41)
        self.send(self.client.drain(0, self.block), 45)
        self.send(self.client.drain(3, self.block), 43)
        self.frame(0)
        self.assertFalse(self.frame(4))
        self.abort()

    def test_bad_queued_page_is_rejected_when_consumed_and_can_be_reset(self):
        self.open()
        self.assertFalse(self.frame(1, changed(self.audit.s.body(1))))
        self.frame(0)
        self.send(self.client.drain(1, self.block), 32)
        self.send(self.client.tx(b"\x06" + word(0), self.block), 41)
        self.assertEqual(
            self.send(self.client.tx(b"\x06" + word(1), self.block)), b"RESET"
        )
        self.check_cursor()
        self.send(self.client.drain(1, self.block), 45)
        self.assertTrue(self.frame(1))
        self.abort()

    def test_non_owner_cannot_progress_reset_or_abort(self):
        self.open()
        second = self.fund_test_signer()
        accounts = [
            AccountMeta(self.client.addr, False, True),
            AccountMeta(second.pubkey(), True, True),
        ]
        for data in [
            b"\x01" + word(0) + self.audit.s.body(0),
            b"\x06" + word(0),
            b"\x05",
        ]:
            ix = Instruction(self.pid, data, accounts)
            msg = MessageV1.try_compile(
                second.pubkey(), [ix], self.block, self.client.config
            )
            self.send(VersionedTransaction(msg, [second]), 7)
        self.assertEqual(self.vm.get_balance(second.pubkey()), FUNDING - 15_000)
        self.assertTrue(self.frame(0))
        self.abort()

    def test_completion_required_for_close_and_continue(self):
        self.open(capacity=2)
        self.send(self.client.close(True, self.block), 8)
        self.frame(0)
        self.send(self.client.tx(b"\x04" + word(1), self.block), 21)
        self.send(self.client.close(True, self.block), 8)
        self.abort()

    def test_minimum_job(self):
        self.open(window=1)
        self.frame(1, error=41)
        for i in range(3):
            self.assertTrue(self.frame(i))
        self.abort()

    def test_maximum_job_and_large_refund(self):
        self.open(n=7, capacity=8, window=128)
        self.assertGreater(self.rent, 10_000_000_000)
        self.assertFalse(self.frame(127))
        self.frame(128, error=41)
        for i in range(40):
            self.assertTrue(self.frame(i))
        self.assertGreaterEqual(self.audit.ck, 21)
        self.assertGreater(self.longest, 4000)
        self.abort()

    def test_open_rejections_are_atomic(self):
        for ids, capacity, window, error in [
            ([785], 1, 0, 6),
            ([785], 1, 129, 6),
            ([785, 9867], 1, 1, 22),
            ([151_936], 1, 1, 23),
        ]:
            self.client = Client(self.pid, self.payer, capacity, window)
            rent = self.vm.minimum_balance_for_rent_exemption(self.client.size)
            self.send(self.client.start(ids, self.block, rent), error)
            self.assertFalse(self.vm.get_balance(self.client.addr))
        self.assertEqual(self.vm.get_balance(self.payer.pubkey()), FUNDING - self.paid)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 check60.py <local fixture directory> [-v]")
    RUN = Path(sys.argv.pop(1))
    unittest.main()
