"""Offline CORE 61 restart regression. Exercise a prefix of the two-ID fixture."""

import argparse
import hashlib
import json
import random
import struct
from dataclasses import dataclass
from pathlib import Path

from solders.account import Account
from solders.compute_budget import ComputeBudget
from solders.keypair import Keypair
from solders.litesvm import LiteSVM
from solders.pubkey import Pubkey
from solders.transaction import VersionedTransaction
from solders.transaction_metadata import FailedTransactionMetadata

from session61 import MAX, POSITION_BYTES, PROMPTS, ROOT, SALT, Audit, Client, sha, word

N, WINDOW, LIMIT, BREAK = 2, 16, 912, 451
HOLES = {BREAK + i for i in (0, 3, 7, 11)}
# If the receive window is full except for a withheld tail, a drain can free
# the head. At the end of the fixture no new frames remain to push it forward.
DRAINS = {index - WINDOW + 1 for index in HOLES} | set(range(LIMIT - WINDOW + 1, LIMIT))
SLOT_BYTES = 3840
SLOT_START = 21_504 + N * POSITION_BYTES
SIZE = SLOT_START + WINDOW * SLOT_BYTES
SIGNATURE_FEE = 5_000
# Two opening signatures, each frame once, limited drains and a reserved abort.
FEE_CAP = (LIMIT + len(DRAINS) + 3) * SIGNATURE_FEE


def check(condition, reason):
    if not condition:
        raise AssertionError(reason)


def signed(wire):
    tx = VersionedTransaction.from_bytes(wire)
    check(bytes(tx) == wire and all(tx.verify_with_results()), "signed wire")
    return tx


@dataclass(frozen=True)
class Plan:
    """Only public, signed transaction bytes survive the signing phase."""

    opening: bytes
    frames: tuple[bytes, ...]
    drains: tuple[bytes, ...]
    abort: bytes

    @classmethod
    def sign(cls, vm, program, stream):
        client = Client(program, Keypair(), N, WINDOW)
        check(client.size == SIZE, "account layout")
        block = vm.latest_blockhash()
        rent = vm.minimum_balance_for_rent_exemption(SIZE)
        return cls(
            bytes(client.start(stream.ids, block, rent)),
            tuple(bytes(client.frame(i, stream.body(i), block)) for i in range(LIMIT)),
            tuple(
                bytes(client.drain(i, block)) if i in DRAINS else b""
                for i in range(LIMIT)
            ),
            bytes(client.close(False, block)),
        )


def new_vm(program, code):
    budget = ComputeBudget(True)
    budget.compute_unit_limit = MAX
    vm = LiteSVM().with_compute_budget(budget).with_sigverify(True)
    vm.with_transaction_history(2 * LIMIT + 4)
    vm.add_program(program, code)
    return vm


class Ledger:
    """Test instrumentation is kept outside the simulated client."""

    def __init__(self, vm, program, plan):
        self.vm = vm
        self.program = program
        opening = signed(plan.opening)
        self.owner, self.job = opening.message.account_keys[:2]
        self.rent = vm.minimum_balance_for_rent_exemption(SIZE)
        self.funding = self.rent + FEE_CAP + vm.minimum_balance_for_rent_exemption(0)
        vm.set_account(self.owner, Account(self.funding, b"", Pubkey.default()))
        self.fees = self.tx_count = self.peak = self.queued = self.drains = 0
        self.records = []
        self.root = self.send(plan.opening)

    def account(self):
        return self.vm.get_account(self.job)

    def send(self, wire):
        tx = signed(wire)
        is_open = len(tx.signatures) == 2
        check(len(wire) <= (1232 if is_open else 4096), "wire limit")
        ix = tx.message.instructions[-1]
        op = ix.data[0]
        check(
            tx.message.account_keys[ix.program_id_index] == self.program,
            "program identity",
        )
        if not is_open:
            check(tx.message.config.compute_unit_limit == MAX, "signed compute budget")
        fee = SIGNATURE_FEE * len(tx.signatures)
        reserve = 0 if op == 5 else SIGNATURE_FEE
        check(self.fees + fee + reserve <= FEE_CAP, "fee cap")
        result = self.vm.send_transaction(tx)
        if isinstance(result, FailedTransactionMetadata):
            raise AssertionError(result.err())
        check(
            result.fee() == fee and result.return_data().program_id == self.program,
            "fee or program",
        )
        check(0 < result.compute_units_consumed() <= MAX, "execution budget")
        self.peak = max(self.peak, result.compute_units_consumed())
        self.tx_count += 1
        self.fees += fee
        out = result.return_data().data
        if op in (1, 2):
            self.drains += int(op == 2)
            if out == b"QUEUED":
                self.queued += 1
            else:
                index = struct.unpack_from("<I", out)[0]
                check(index == len(self.records), "skipped or repeated transition")
                self.records.append(out)
        return out

    def abort(self, plan):
        check(self.send(plan.abort) == b"ABORT\x01", "signed abort acknowledgement")
        check(not self.vm.get_balance(self.job), "job still funded")
        check(
            self.vm.get_balance(self.owner) == self.funding - self.fees,
            "incomplete refund",
        )


def snapshot(account, plan, program, stream):
    """Convert the modulo ring to absolute indices using the program cursor."""
    data = account.data
    owner, job = signed(plan.opening).message.account_keys[:2]
    check(account.owner == program and len(data) == SIZE, "job account")
    check(data[:40] == SALT + bytes(owner), "owner or tag")
    cursor, end, _, _, _, done, n, capacity, window, first = struct.unpack_from(
        "<10I", data, 72
    )
    check(
        (end, done, n, capacity, window, first) == (stream.total, 0, N, N, WINDOW, 0),
        "header",
    )
    check(cursor <= LIMIT, "unexpected cursor")
    check(data[40:72] == sha(stream.body(max(cursor, N))), "schedule commitment")
    lengths = struct.unpack_from("<128H", data, 144)
    check(not any(lengths[WINDOW:]), "inactive slots")
    pending = set()
    for slot, size in enumerate(lengths[:WINDOW]):
        if not size:
            continue
        index = cursor + (slot - cursor) % WINDOW
        check(index < LIMIT and size <= SLOT_BYTES, "slot bounds")
        offset = SLOT_START + slot * SLOT_BYTES
        page = data[offset : offset + size]
        tx = signed(plan.frames[index])
        check(tx.message.account_keys[:2] == [owner, job], "queued job identity")
        check(
            bytes(tx.message.instructions[0].data) == b"\x01" + word(index) + page,
            "queued bytes differ from signed packet",
        )
        check(page == stream.body(index), "queued bytes differ from fixture")
        pending.add(index)
    return cursor, pending


def restore(folder, plan, account, program, code):
    """Reconstruct the discarded client auditor without its original send order."""
    audit = Audit(folder, PROMPTS[N], folder / "ref2")
    cursor, pending = snapshot(account, plan, program, audit.s)
    reference = Ledger(new_vm(program, code), program, plan)
    check(reference.root == audit.s.digest, "initial schedule commitment")
    for wire in plan.frames[:cursor]:
        check(audit.read(reference.send(wire)), "reference queue")
    expected = reference.account().data
    # The queue and its old slot contents can differ after out-of-order arrival.
    # The owner, cursor, chain link, parameters and decoder bytes must all agree.
    check(account.data[:144] == expected[:144], "header differs on restart")
    check(account.data[1024:SLOT_START] == expected[1024:SLOT_START], "replay differs")
    return audit, reference, pending


def run(folder):
    code = (folder / "build/solama_stream61.so").read_bytes()
    check(
        sha(code).hex() == json.loads((ROOT / "pins.json").read_bytes())["program"],
        "ELF pin",
    )
    program = Pubkey.from_bytes(sha(code))
    vm = new_vm(program, code)
    initial = Audit(folder, PROMPTS[N], folder / "ref2")
    plan = Plan.sign(vm, program, initial.s)
    live = Ledger(vm, program, plan)
    check(live.root == initial.s.digest, "signed opening")

    # An incoming frame can also advance the queued head. Favor that option
    # over spending another signature on an explicit drain.
    def advance(audit, rng, withheld=()):
        cursor, occupied = snapshot(live.account(), plan, program, audit.s)
        check(cursor == audit.i, "cursor divergence")
        missing = [
            i
            for i in range(cursor, min(cursor + WINDOW, LIMIT))
            if i not in occupied and i not in withheld
        ]
        if missing:
            return live.send(plan.frames[rng.choice(missing)])
        check(cursor in occupied and cursor in DRAINS, "unscheduled drain")
        return live.send(plan.drains[cursor])

    rng = random.Random(6101)
    while initial.i < BREAK:
        response = advance(initial, rng, HOLES)
        # Simulate a lost acknowledgement. Discard all in-memory client state.
        if response != b"QUEUED" and initial.i == BREAK - 1:
            break
        initial.read(response)
    initial.s.source.close()
    del initial, response, rng

    audit, baseline, pending = restore(folder, plan, live.account(), program, code)
    restart = audit.i
    check(restart == BREAK, "unexpected restart boundary")
    # The last slot became eligible only after the lost acknowledgement.
    check(set(range(restart, BREAK + WINDOW - 1)) - pending == HOLES, "lost packet map")
    check(live.records == baseline.records, "receipt history before restart")
    restored = len(pending)
    duplicates = 0

    def deliver(index):
        nonlocal duplicates
        cursor, occupied = snapshot(live.account(), plan, program, audit.s)
        check(cursor == audit.i, "cursor divergence")
        if index < cursor or index in occupied:
            duplicates += 1
            return
        check(index < cursor + WINDOW, "packet too far ahead")
        audit.read(live.send(plan.frames[index]))

    # A delayed delivery, retries of consumed and queued packets, then repairs.
    for index in [BREAK + 3, BREAK - 1, BREAK + 5, BREAK + 3, BREAK - 2]:
        deliver(index)
    resumed_rng = random.Random(6102)
    while audit.i < LIMIT:
        audit.read(advance(audit, resumed_rng))
    for wire in plan.frames[restart:]:
        baseline.send(wire)
    check(
        live.records == baseline.records and len(live.records) == LIMIT,
        "ordered receipts",
    )
    check(
        snapshot(live.account(), plan, program, audit.s) == (LIMIT, set()),
        "final queue",
    )
    check(live.account().data[:144] == baseline.account().data[:144], "final header")
    check(
        live.account().data[1024:SLOT_START]
        == baseline.account().data[1024:SLOT_START],
        "final model state",
    )
    check(audit.ck == 30 and audit.segments == [15, 15], "checkpoint coverage")
    check(
        duplicates == 4 and live.drains == live.queued, "duplicate and drain accounting"
    )
    check(live.tx_count == 1 + LIMIT + live.drains, "unplanned transmission")
    receipt_hash = hashlib.sha256(b"".join(map(sha, live.records))).hexdigest()
    check(
        receipt_hash
        == "61c83e53f520e7141f06ba318fee0393ce70439094505234b3c2fe7751cf444b",
        "receipt digest changed",
    )
    audit.s.source.close()
    live.abort(plan)
    baseline.abort(plan)
    return dict(
        program=sha(code).hex(),
        records=LIMIT,
        restartCursor=restart,
        queuedAtRestart=restored,
        holes=len(HOLES),
        duplicatesSkipped=duplicates,
        checkpointMatches=audit.ck,
        orderedReceiptSHA256=receipt_hash,
        drains=live.drains,
        peakCU=live.peak,
        transactions=live.tx_count,
        testFees=live.fees,
        testFeeCap=FEE_CAP,
        jobRefund=live.rent,
        controlTransactions=baseline.tx_count,
        controlTestFees=baseline.fees,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="Prepared CORE 61 fixture directory"
    )
    args = parser.parse_args()
    print(json.dumps(run(args.run), indent=2))
