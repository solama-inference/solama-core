"""Run isolated checks of the signed prompt/draft boundary and stream protocol."""

import json
from pathlib import Path
import sys
import unittest

from solders.account import Account
from solders.compute_budget import ComputeBudget
from solders.keypair import Keypair
from solders.litesvm import LiteSVM
from solders.pubkey import Pubkey
from solders.transaction_metadata import FailedTransactionMetadata

from repeat62 import repeat_suffix, request
from session62 import Audit, Client, MAX, NO_STOP, sha


class Cases(unittest.TestCase):
    def setUp(self):
        binary = (RUN / "build/solama_stream62.so").read_bytes()
        pins = json.loads(Path(__file__).with_name("pins.json").read_bytes())
        self.assertEqual(sha(binary).hex(), pins["program"])
        self.pid = Pubkey.from_bytes(sha(binary))
        budget = ComputeBudget(True)
        budget.compute_unit_limit = MAX
        self.vm = LiteSVM().with_compute_budget(budget).with_sigverify(True)
        self.vm.add_program(self.pid, binary)
        self.signer = Keypair()
        self.owner = self.signer.pubkey()
        self.initial_balance = 10_000_000_000
        self.vm.set_account(
            self.owner, Account(self.initial_balance, b"", Pubkey.default())
        )
        self.job = Client(self.pid, self.signer, 2, 16)
        self.rent = self.vm.minimum_balance_for_rent_exemption(self.job.size)
        self.fees = 0

    def send(self, tx, code=None):
        self.assertTrue(all(tx.verify_with_results()))
        old = self.vm.get_account(self.job.addr)
        result = self.vm.send_transaction(tx)
        self.vm.expire_blockhash()
        if code is not None:
            self.assertIsInstance(result, FailedTransactionMetadata)
            self.assertEqual(json.loads(result.err().to_json())[-1], code)
            self.assertEqual(old, self.vm.get_account(self.job.addr))
            self.fees += result.meta().fee()
            return None
        self.assertNotIsInstance(result, FailedTransactionMetadata)
        self.assertEqual(result.return_data().program_id, self.pid)
        self.assertLessEqual(result.compute_units_consumed(), MAX)
        self.fees += result.fee()
        return result.return_data().data

    def start(self, prompt, draft, stop=NO_STOP, error=None):
        tx = self.job.start(prompt, draft, self.vm.latest_blockhash(), self.rent, stop)
        return self.send(tx, error)

    def open_match(self):
        self.audit = Audit(RUN, [785], [2701], NO_STOP, RUN / "refnext")
        self.addCleanup(self.audit.s.source.close)
        self.assertEqual(self.start([785], [2701]), self.audit.s.digest)

    def abort(self):
        self.assertEqual(
            self.send(self.job.close(False, self.vm.latest_blockhash())), b"ABORT\1"
        )
        self.assertFalse(self.vm.get_balance(self.job.addr))
        self.assertEqual(
            self.vm.get_balance(self.owner), self.initial_balance - self.fees
        )

    def test_user_prefix_required(self):
        self.start([], [785], error=22)

    def test_out_of_range_stop_and_proposals(self):
        self.start([785], [2701], stop=151936, error=6)
        self.start([785], [151936], error=23)
        self.start([785], [2701, 374], error=22)

    def test_signed_boundary_distinguishes_same_ids(self):
        block = self.vm.latest_blockhash()
        a = self.job.start([785], [2701], block, self.rent)
        b = self.job.start([785, 2701], [], block, self.rent)
        self.assertNotEqual(bytes(a.message), bytes(b.message))
        self.assertNotEqual(a.signatures[0], b.signatures[0])

    def test_no_early_finalization_or_continuation(self):
        self.open_match()
        self.send(self.job.close(True, self.vm.latest_blockhash()), 8)
        self.send(self.job.more(0, [], [], self.vm.latest_blockhash()), 21)
        self.abort()

    def test_causal_prefix_and_ordering(self):
        self.open_match()
        frame = self.job.frame
        block = self.vm.latest_blockhash
        real = self.audit.s.body
        self.send(frame(0, real(1), block()), 31)
        self.assertFalse(self.audit.read(self.send(frame(1, real(1), block()))))
        self.send(frame(1, real(1), block()), 42)
        self.assertTrue(self.audit.read(self.send(frame(0, real(0), block()))))
        self.assertTrue(self.audit.read(self.send(self.job.drain(1, block()))))
        self.send(frame(2, b"RMS", block()), 32)
        for i in range(2, 50):
            self.assertTrue(self.audit.read(self.send(frame(i, real(i), block()))))
        self.assertEqual(self.audit.i, 50)
        self.abort()

    def test_rule_uses_only_suffix(self):
        self.assertEqual(request(), ([16, 11, 16, 11, 16, 11], [16, 11]))
        self.assertEqual(repeat_suffix([1, 2, 3], 2), [])
        self.assertEqual(repeat_suffix([8, 8, 8], 2), [8])
        self.assertEqual(repeat_suffix([0, 1, 0, 1], 1), [])


if __name__ == "__main__":
    RUN = Path(sys.argv.pop(1))
    unittest.main()
