"""Run four independent V3 prefixes through a single sequence of signed weight pages."""

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import time
from hashlib import sha256

from solders.account import Account
from solders.compute_budget import ComputeBudget
from solders.instruction import Instruction, AccountMeta
from solders.keypair import Keypair
from solders.litesvm import LiteSVM
from solders.pubkey import Pubkey
from solders.system_program import create_account
from solders.transaction import Transaction
from solders.transaction_metadata import FailedTransactionMetadata

from fixtures64 import HERE, ORDERS, PROMPTS, PINS, reference

sys.path.insert(0, str(HERE.parent / "context63"))
from session63 import (  # noqa: E402
    Frames,
    capture,
    COMMAND,
    FUNDING,
    CAPACITY,
    WINDOW,
    MAX,
    Client,
    Audit,
    PIN,
    require,
    sha,
    word,
    words,
)

TAG = b"SLMA0064"
WIRE_LIMIT = 4096
VOCAB = 151936


class Batch(Client):
    def __init__(self, pid, payer, window=WINDOW):
        super().__init__(pid, payer, CAPACITY, window)
        self.size = 66560 + CAPACITY * 28400 + window * 3840

    def start(self, sessions, block, rent):
        create = create_account(
            dict(
                from_pubkey=self.owner,
                to_pubkey=self.addr,
                lamports=rent,
                space=self.size,
                owner=self.pid,
            )
        )
        data = bytes([0, CAPACITY, self.window, len(sessions)]) + suffix(sessions)
        init = Instruction(
            self.pid, data, [AccountMeta(self.addr, True, True), self.meta[1]]
        )
        return Transaction.new_signed_with_payer(
            [create, init], self.owner, [self.payer, self.job], block
        )

    def advance(self, base, extras, block):
        return self.tx(bytes([4]) + word(base) + suffix(extras), block)


def suffix(sessions):
    return bytes(map(len, sessions)) + b"".join(words(ids) for ids in sessions)


class BatchAudit(Audit):
    def __init__(self, sessions, old, refs, base, pins):
        self.base = base
        self.previous = sum(old)
        self.clock = [
            p + j for ids, p in zip(sessions, old, strict=True) for j in range(len(ids))
        ]
        flat = [t for ids in sessions for t in ids]
        self.lanes = []
        positions = []
        for ids, prev, ref in zip(sessions, old, refs, strict=True):
            require(ids and ids == ref["ids"][prev : prev + len(ids)], "wrong prefix")
            positions.extend(ref["positions"][prev : prev + len(ids)])
            self.lanes.append(len(positions) - 1)
        self.refs = {"positions": positions}
        self.s = Frames(flat, self.previous, pins["schedules"][len(flat) - 1])
        self.s.total = (
            pins["schedules"][len(flat) - 1]["records"]
            + len(flat)
            + len(sessions)
            - 1
            + 28 * self.previous
            + 168 * sum(t >= 10 for t in self.clock)
        )
        self.i = self.ck = 0
        self.segments = [0] * len(flat)
        self.buffers = [bytearray() for _ in sessions]
        self.best = [None] * len(sessions)
        self.winners = [None] * len(sessions)

    def consume(self, header, data):
        self.s.expect(self.i, header)
        if len(data) < 9 or data[5] != 22:
            require(super().read(data), "queue")
            return
        require(
            struct.unpack_from("<IBBBB", data)
            == (self.base + self.i, 28, 22, 0, header[35])
            and data[-1] == 1
            and header[32:34] == bytes([28, 22]),
            "projection receipt",
        )
        count = int.from_bytes(header[40:42], "little")
        width = 16 + 4 * count
        require(len(data) == 9 + width * len(self.buffers), "projection width")
        for s, scores in enumerate(self.buffers):
            start = 8 + s * width
            session, offset, winner, bits = struct.unpack_from("<IIII", data, start)
            require(s == session and offset * 4 == len(scores), "out-of-order scores")
            part = data[start + 16 : start + width]
            scores.extend(part)
            for k, (score,) in enumerate(struct.iter_unpack("<f", part)):
                require(math.isfinite(score), "nonfinite prediction score")
                if self.best[s] is None or score > self.best[s]:
                    self.best[s] = score
                    self.winners[s] = offset + k
            require(
                self.winners[s] == winner
                and struct.pack("<f", self.best[s]) == word(bits),
                "greedy choice",
            )
        self.i += 1

    def complete(self):
        require(
            self.s.total == self.i and self.segments == [449] * self.s.n,
            "incomplete pass",
        )
        hashes = []
        for s, lane in enumerate(self.lanes):
            expected = self.refs["positions"][lane]
            digest = sha(self.buffers[s]).hex()
            require(
                len(self.buffers[s]) == 4 * VOCAB and expected["logits"] == digest,
                "score buffer mismatch",
            )
            require(self.winners[s] == expected["top"], "reference prediction")
            hashes.append(digest)
        return dict(
            records=self.i,
            checkpointHashes=self.ck,
            predictionScores=len(self.lanes) * VOCAB,
            outputIds=self.winners,
            scoreSHA256=hashes,
            scheduleRoot=self.s.digest.hex(),
            restoredPairs=self.previous * 28,
            positions=self.s.n,
        )

    def frames(self, folder, cache):
        for idx, page in enumerate(self.s.packets(folder)):
            if idx < self.s.n:
                yield page, page
                continue
            layer, stage, _, last, _, _, lane = COMMAND.unpack_from(page, 32)
            if stage == 9 and self.clock[lane] >= 10:
                yield page, page[:35] + bytes(1) + page[36:]
                yield b"ATT", page
            else:
                yield page, page
            if stage == 8 and last and lane + 1 == self.s.n:
                for t in range(self.previous):
                    yield (
                        b"KV" + cache[layer, t],
                        bytes(32) + COMMAND.pack(layer, 23, 0, 0, 0, 1, t),
                    )
            elif stage == 21 and last:
                for lane in self.lanes[1:]:
                    yield b"RMS", bytes(32) + COMMAND.pack(28, 24, 0, 1, 0, 1, lane)

    def close_receipt(self, trace):
        return (
            TAG
            + word(self.base + self.i)
            + bytes([len(self.lanes)])
            + b"".join(
                struct.pack("<If", k, v)
                for k, v in zip(self.winners, self.best, strict=True)
            )
            + sha(trace)
            + bytes([1])
        )


def execute(run, order=ORDERS["primary"], steps=3, smoke=False):
    code = (run / "build/solama_stream64.so").read_bytes()
    pins = PINS
    require(pins["model"] == PIN, "model digest")
    require(sha(code).hex() == pins["program"], "executable")
    require(
        1 <= steps <= 3 and len(order) == 4 and all(i in range(4) for i in order),
        "schedule",
    )
    pid = Pubkey.from_bytes(sha(code))
    payer = Keypair()
    client = Batch(pid, payer)
    budget = ComputeBudget(True)
    budget.compute_unit_limit = MAX

    def fresh():
        vm = (
            LiteSVM()
            .with_compute_budget(budget)
            .with_sigverify(True)
            .with_transaction_history(96)
        )
        vm.add_program(pid, code)
        return vm

    vm = fresh()
    vm.set_account(client.owner, Account(FUNDING, b"", Pubkey.default()))
    bh = vm.latest_blockhash()
    deposit = vm.minimum_balance_for_rent_exemption(client.size)
    result = dict(
        mode="LiteSVM",
        version=64,
        model=PIN,
        program=sha(code).hex(),
        window=client.window,
        jobBytes=client.size,
        deposit=deposit,
        order=list(order),
        total=0,
        peak=0,
        units=0,
        fees=0,
        wireBytes=0,
        maxWire=0,
        results=[],
        controls=[],
    )
    digest = sha256()

    def send(tx):
        wire = bytes(tx)
        require(len(wire) <= WIRE_LIMIT, "wire")
        res = vm.send_transaction(tx)
        if isinstance(res, FailedTransactionMetadata):
            raise RuntimeError((result["total"], str(res)[:640]))
        used = res.compute_units_consumed()
        ret = res.return_data()
        require(ret.program_id == pid and used <= MAX, "execution")
        result["peak"] = max(result["peak"], used)
        result["maxWire"] = max(result["maxWire"], len(wire))
        result["total"] += 1
        result["units"] += used
        result["fees"] += res.fee()
        result["wireBytes"] += len(wire)
        digest.update(sha(wire))
        return ret.data

    def reject_cross_session(cursor, pair):
        test = fresh()
        before = vm.get_account(client.addr)
        test.set_account(client.addr, before)
        test.set_account(client.owner, vm.get_account(client.owner))
        tx = client.frame(cursor, b"KV" + pair, test.latest_blockhash())
        res = test.send_transaction(tx)
        require(
            isinstance(res, FailedTransactionMetadata)
            and json.loads(res.err().to_json()) == [0, 51],
            "cross-session state",
        )
        require(test.get_account(client.addr) == before, "state changed")
        result["controls"].append("wrong session")

    refs = [reference(i) for i in order]
    sessions = [PROMPTS[i] for i in order]
    trace = bytearray(TAG + bytes([len(order)]))
    cache = {}
    base = 0
    old = [0] * len(order)
    started = time.monotonic()
    for turn in range(steps):
        if turn:
            sessions = [[k] for k in result["results"][-1]["outputIds"]]
            opening = client.advance(base, [[] for _ in order], bh)
        else:
            opening = client.start(sessions, bh, deposit)
        for s, ids in enumerate(sessions):
            for t in ids:
                trace.extend(struct.pack("<BBI", s, int(turn > 0), t))
        a = BatchAudit(sessions, old, refs, base, pins)
        require(send(opening) == a.s.digest, "opening")
        for payload, header in a.frames(run, cache):
            raw = send(client.frame(base + a.i, payload, bh))
            a.consume(header, raw)
            if raw[5] == 8 and raw[7] and raw[6] + 1 == a.s.n:
                capture(
                    cache,
                    vm.get_account(client.addr).data,
                    a.refs["positions"],
                    raw[4],
                    a.previous,
                )
                if turn == 1 and raw[4] == 0 and cache[0, 0] != cache[0, 2]:
                    reject_cross_session(base + a.i, cache[0, 2])
            if a.i % 25000 == 0:
                print(
                    "pass",
                    turn + 1,
                    "frames",
                    a.i,
                    "hashes",
                    a.ck,
                    "peak",
                    result["peak"],
                    "s",
                    round(time.monotonic() - started, 2),
                    flush=True,
                )
            if smoke and a.i == 10000:
                require(send(client.close(False, bh)) == b"ABORT\x01", "abort")
                require(
                    vm.get_balance(client.owner) == FUNDING - result["fees"]
                    and not vm.get_balance(client.addr),
                    "refund",
                )
                return dict(
                    complete=False,
                    checkpoints=a.ck,
                    restored=len(cache),
                    peak=result["peak"],
                )
        entry = a.complete()
        result["results"].append(entry)
        print(
            "verified",
            turn + 1,
            entry["outputIds"],
            entry["predictionScores"],
            flush=True,
        )
        base += a.i
        old = [p + len(seq) for p, seq in zip(old, sessions, strict=True)]
    closed = send(client.close(True, bh))
    require(closed == a.close_receipt(trace), "closing receipt")
    require(
        vm.get_balance(client.owner) == FUNDING - result["fees"]
        and not vm.get_balance(client.addr),
        "refund",
    )
    require(
        result["total"] == base + steps + 1
        and result["fees"] == 5000 * (result["total"] + 1),
        "fee totals",
    )
    result.update(
        complete=True,
        elapsed=round(time.monotonic() - started, 3),
        jobRefund=deposit,
        wireRoot=digest.hexdigest(),
        terminal=closed.hex(),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.set_defaults(case="primary")
    control = parser.add_mutually_exclusive_group()
    control.add_argument(
        "--reverse",
        action="store_const",
        dest="case",
        const="reverse",
        help="Reverse the order of the four prompts",
    )
    control.add_argument(
        "--replace",
        action="store_const",
        dest="case",
        const="replace",
        help="Substitute a second copy of the first prompt for the fourth",
    )
    parser.add_argument("--steps", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    print(json.dumps(execute(args.folder, ORDERS[args.case], args.steps, args.smoke)))
