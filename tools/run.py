"""Reproduce the two-turn V3 benchmark on a signed, in-memory LiteSVM ledger.

Only prompt IDs, output budgets and page selections enter the decoder. The
reference file is used for comparisons, never to choose an input or output.
Weight accounts are local fixtures. Their setup is outside the job totals.
"""

import argparse
import json
import math
import struct
import sys
import time
from hashlib import sha256
from pathlib import Path

from solders.account import Account
from solders.compute_budget import set_compute_unit_limit
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.litesvm import LiteSVM
from solders.pubkey import Pubkey
from solders.system_program import create_account
from solders.transaction import Transaction
from solders.transaction_metadata import FailedTransactionMetadata

from layout import prepare


FIXTURES = Path(__file__).resolve().parents[1] / "benchmarks"
POSITIONS = 27
VOCAB = 151_936
STOP = 151_643
CU_LIMIT = 1_400_000
FUNDING = 50_000_000_000
SPACE = 272_304 + 57_344 * POSITIONS
TAG = b"SLMA0051"
OPEN, STEP, CLOSE, APPEND, ABORT = range(5)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def page_key(raw):
    return Pubkey.from_bytes(sha256(b"SLMA51" + sha256(raw).digest()).digest())


def word(data, offset):
    return struct.unpack_from("<I", data, offset)[0]


class Ledger:
    """Hold disposable signers, submit instructions and meter successful jobs."""

    def __init__(self, binary, embeddings, groups):
        self.vm = LiteSVM().with_sigverify(True).with_transaction_history(96)
        self.program = Pubkey.from_bytes(sha256(binary).digest())
        self.vm.add_program(self.program, binary)
        self.block = self.vm.latest_blockhash()
        self.payer, self.job = Keypair(), Keypair()
        self.owner, self.state = self.payer.pubkey(), self.job.pubkey()
        self.vm.set_account(self.owner, Account(FUNDING, b"", Pubkey.default()))
        self.deposit = self.vm.minimum_balance_for_rent_exemption(SPACE)
        require(len(embeddings) == VOCAB // 128, "incomplete embedding table")
        self.embeddings = [(page_key(raw), raw) for raw in embeddings]
        self.groups = []
        step = 1
        for raw, ops in groups:
            require(0 < len(raw) <= 524_288 and 0 < len(ops) <= 96, "bad page size")
            for index, layer, stage in ops:
                require(index == step, "non-contiguous weight schedule")
                require((layer == 28) == (ops[0][1] == 28), "projection boundary")
                step += 1
            self.groups.append((page_key(raw), raw, ops))
        self.budget = set_compute_unit_limit(CU_LIMIT)
        self.transactions = self.signatures = self.instructions = self.pulses = 0
        self.units = self.peak = self.fees = self.wire_bytes = 0
        self.control, raw = self.embeddings[0]
        self.load(self.control, raw)

    def load(self, key, raw):
        rent = self.vm.minimum_balance_for_rent_exemption(len(raw))
        self.vm.set_account(key, Account(rent, raw, Pubkey.default()))

    def send(self, payload, page=None):
        opening = payload[0] == OPEN
        accounts = [
            AccountMeta(self.state, opening, True),
            AccountMeta(self.owner, True, True),
            AccountMeta(self.control if page is None else page, False, False),
        ]
        instructions = []
        signers = [self.payer]
        if opening:
            signers.append(self.job)
            instructions.append(create_account(dict(
                from_pubkey=self.owner, to_pubkey=self.state, lamports=self.deposit,
                space=SPACE, owner=self.program,
            )))
        elif payload[0] == STEP:
            instructions.append(self.budget)
        instructions.append(Instruction(self.program, payload, accounts))
        tx = Transaction.new_signed_with_payer(instructions, self.owner, signers, self.block)
        size = len(bytes(tx))
        require(size <= 1232, "transaction exceeds the legacy wire limit")
        result = self.vm.send_transaction(tx)
        if isinstance(result, FailedTransactionMetadata):
            raise RuntimeError(f"transaction {self.transactions + 1} failed: {result.err()}")
        returned = result.return_data()
        require(returned.program_id == self.program, "unexpected return program")
        cu = result.compute_units_consumed()
        require(0 < cu <= CU_LIMIT, "compute budget exceeded")
        self.transactions += 1
        self.instructions += len(instructions)
        self.signatures += len(tx.signatures)
        self.wire_bytes += size
        self.fees += result.fee()
        self.units += cu
        self.peak = max(self.peak, cu)
        return returned.data

    def check_state(self, pos, transcript, generated, done):
        account = self.vm.get_account(self.state)
        require(account and account.owner == self.program, "invalid decoder account")
        data = account.data
        require(data[:8] == TAG and data[8:40] == bytes(self.owner), "invalid owner")
        require(word(data, 72) == pos and word(data, 76) == 0, "position boundary")
        require(word(data, 96) == int(done), "unexpected end-of-turn flag")
        require(word(data, 100) == generated, "generated count")
        for k, (source, token) in enumerate(transcript):
            require(data[376 + k] == source and word(data, 116 + 4*k) == token,
                    f"transcript mismatch at index {k}")

    def schedule(self, pos, token, predict):
        key, raw = self.embeddings[token // 128]
        self.load(key, raw)
        yield key, 0, 255, 0, 0
        # Attention is split more finely as the context grows.
        phases = 1 if pos < 10 else 2 if pos < 20 else 4 * (1 + pos // 32)
        for key, raw, ops in self.groups:
            if not predict and ops[0][1] == 28:
                break
            self.load(key, raw)
            for step, layer, stage in ops:
                for phase in range(phases if stage == 9 else 1):
                    yield key, step, layer, stage, phase

    def evaluate(self, pos, source, token, predict, expected):
        """Check one embedding, 28 layers and the optional vocabulary sweep."""
        checks = bytearray()
        scores = bytearray()
        for page, step, layer, stage, phase in self.schedule(pos, token, predict):
            self.pulses += 1
            data = self.send(struct.pack("<BBI", STEP, pos, self.pulses), page)
            require(data[:4] == bytes([51, pos, layer, stage]) and data[-1] == 1
                    and data[5:7] == bytes([phase, source])
                    and word(data, 8) == step and word(data, 12) == token,
                    f"unexpected receipt at position {pos}, step {step}")
            if data[4] == 1:
                require(len(data) == 49, "invalid checkpoint length")
                checks.extend(data[16:48])
            if stage == 22:
                require(len(scores) == 4 * word(data, 16), "score offset")
                scores.extend(data[28:-1])
        require(len(checks) == 561 * 32 and sha256(checks).hexdigest() == expected["checkpoints"],
                f"checkpoint mismatch at position {pos}")
        require(token == expected["token"], f"input mismatch at position {pos}")
        if not predict:
            require(not scores and expected["logits"] is None and expected["winner"] is None,
                    "unexpected scores during prefill")
            return None
        require(len(scores) == VOCAB * 4 and sha256(scores).hexdigest() == expected["logits"],
                f"score mismatch at position {pos}")
        values = struct.unpack(f"<{VOCAB}f", scores)
        require(all(map(math.isfinite, values)), "nonfinite score")
        winner = max(range(VOCAB), key=values.__getitem__)
        require(data[4] == 2 and word(data, 20) == winner == expected["winner"]
                and data[24:28] == scores[4*winner:4*winner+4], "greedy winner mismatch")
        return winner

    def close(self, pos, transcript, generated, done):
        op = CLOSE if done else ABORT
        returned = self.send(bytes([op]))
        header = TAG + bytes([op, pos, generated])
        rows = b"".join(struct.pack("<BI", s, t) for s, t in transcript[:pos+1])
        require(returned == header + rows + b"\x01", "closure transcript")
        require(not self.vm.get_balance(self.state), "job account still funded")
        require(self.vm.get_balance(self.owner) == FUNDING - self.fees, "deposit refund")
        require(self.fees == self.signatures * 5000, "unexpected test fee schedule")


def run(model, program, limit):
    request = json.loads((FIXTURES / "dialog.json").read_bytes())
    reference = json.loads((FIXTURES / "reference.json").read_bytes())["positions"]
    turns = [(request["prompt"], request["count"])]
    turns.extend((item["suffix"], item["count"]) for item in request["turns"])
    require(len(reference) == POSITIONS and len(turns) == 2, "wrong benchmark")
    binary = program.read_bytes()
    ledger = Ledger(binary, *prepare(model))
    pos = 0
    transcript = []
    generated = []
    start = time.monotonic()
    for turn, (tokens, count) in enumerate(turns):
        header = bytes([APPEND, pos, count]) if turn else bytes([OPEN, count])
        payload = header + struct.pack(f"<{len(tokens)}I", *tokens)
        require(ledger.send(payload) == payload, "turn acknowledgement")
        transcript.extend((0, token) for token in tokens)
        first = len(transcript) - 1
        ledger.check_state(pos, transcript, len(generated), False)
        while pos < limit:
            source, token = transcript[pos]
            winner = ledger.evaluate(pos, source, token, pos >= first, reference[pos])
            if winner is not None:
                transcript.append((1, winner))
                generated.append(winner)
            pos += 1
            done = pos == first + count or (winner is not None and winner >= STOP)
            ledger.check_state(pos, transcript, len(generated), done)
            print(f"{pos}/{limit} positions checked, {ledger.transactions:,} transactions",
                  file=sys.stderr, flush=True)
            if done:
                break
        if pos == limit:
            break
    require(pos == limit, "incomplete run")
    if limit == POSITIONS:
        require(done and len(generated) == 6 and turn == 1, "incomplete dialogue")
    ledger.close(pos, transcript, len(generated), done)
    return {
        "environment": "LiteSVM, paged local weights",
        "program_sha256": sha256(binary).hexdigest(),
        "complete": pos == POSITIONS,
        "positions": pos,
        "checkpoints": 561 * pos,
        "scores": VOCAB * len(generated),
        "generated": generated,
        "transactions": ledger.transactions,
        "signatures": ledger.signatures,
        "instructions": ledger.instructions,
        "decoder_steps": ledger.pulses,
        "wire_bytes": ledger.wire_bytes,
        "compute_units": ledger.units,
        "peak_compute_units": ledger.peak,
        "fee_test_lamports": ledger.fees,
        "job_refund_test_lamports": ledger.deposit,
        "seconds_excluding_setup": round(time.monotonic() - start, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="pinned V3 GGUF file")
    parser.add_argument("program", type=Path, help="compiled sBPF decoder")
    parser.add_argument("--positions", type=int, default=POSITIONS,
                        help="check only the first N positions, then refund the job")
    args = parser.parse_args()
    if not 1 <= args.positions <= POSITIONS:
        parser.error(f"--positions must be between 1 and {POSITIONS}")
    print(json.dumps(run(args.model, args.program, args.positions), indent=2))


if __name__ == "__main__":
    main()
