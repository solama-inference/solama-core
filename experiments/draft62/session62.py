"""Run CORE 62 locally with signed packets and check every candidate prefix."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time

from solders.account import Account
from solders.compute_budget import ComputeBudget
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.litesvm import LiteSVM
from solders.pubkey import Pubkey
from solders.system_program import create_account
from solders.transaction import Transaction
from solders.transaction_metadata import FailedTransactionMetadata

from repeat62 import request as repeat_request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "compact61"))
from session61 import (  # noqa: E402
    Audit as CompactAudit,
    Client as CompactClient,
    Stream as CompactStream,
)
from session61 import MAX, PIN, require, sha, word, words  # noqa: E402

SALT = b"SLMA0062"
NO_STOP = 0xFFFFFFFF
# A single signed request identifies the prompt length and the proposed suffix.
# No model weights, activations, or private network credentials are bundled.
CASES = {
    "repeat": (*repeat_request(), NO_STOP, "refrepeat"),
    "match": ([785], [2701], NO_STOP, "refnext"),
    "miss": ([785], [9867], NO_STOP, "ref2"),
    "stop": ([785], [2701], 2701, "refnext"),
    "control": ([785, 9867], [], NO_STOP, "ref2"),
    "solo": ([785], [], NO_STOP, "ref1"),
    "phrase": ([32, 17944], [374, 264, 4237, 46933, 429, 7424], NO_STOP, "ref8"),
}


class Stream(CompactStream):
    """Insert one normalization marker for each additional score vector."""

    def __init__(self, folder, ids, prefix):
        self.extra = 0
        super().__init__(folder, ids)
        self.norm = self.total - ((151936 + 2) // 3)
        self.extra = self.n - prefix
        require(
            self.body(self.norm - 1)[33:36] == bytes([21, 0, 1]), "final norm boundary"
        )
        self.total += self.extra

    def body(self, index):
        if self.extra and index >= self.norm:
            if index < self.norm + self.extra:
                return b"RMS"
            index -= self.extra
        return super().body(index)


class Client(CompactClient):
    """CORE 62 adds the prompt boundary and a signed optional stop ID."""

    def start(self, prompt, draft, block, rent, stop=NO_STOP):
        create = create_account(
            dict(
                from_pubkey=self.owner,
                to_pubkey=self.addr,
                lamports=rent,
                space=self.size,
                owner=self.pid,
            )
        )
        data = (
            bytes([0, self.capacity, self.window])
            + word(stop)
            + bytes([len(prompt)])
            + words(prompt + draft)
        )
        init = Instruction(
            self.pid, data, [AccountMeta(self.addr, True, True), self.meta[1]]
        )
        return Transaction.new_signed_with_payer(
            [create, init], self.owner, [self.payer, self.job], block
        )

    def more(self, base, user, draft, block):
        return self.tx(
            b"\4" + word(base) + bytes([len(user)]) + words(user + draft), block
        )


class Audit(CompactAudit):
    def __init__(self, run, prompt, draft, stop, refdir, base=0):
        ids = prompt + draft
        self.prompt = prompt
        self.draft = draft
        self.stop = stop
        self.heads = len(draft) + 1
        self.s = Stream(run, ids, len(prompt))
        self.base = base
        self.i = self.ck = self.seen = 0
        self.scores = [bytearray() for _ in range(self.heads)]
        refroot = (
            ROOT if refdir.name in ("ref8", "refrepeat") else ROOT.parent / "stream60"
        )
        self.refs = json.loads(
            (refroot / "evidence" / (refdir.name + ".json")).read_bytes()
        )
        require(
            self.refs["model"] == PIN and self.refs["ids"][: len(ids)] == ids,
            "wrong reference",
        )
        self.segments = [0] * len(ids)
        self.targets = [
            self.refs["positions"][i]["logits"]
            for i in range(len(prompt) - 1, len(ids))
        ]
        self.winners = [None] * self.heads
        self.best = [None] * self.heads

    def read(self, d):
        if d == b"QUEUED":
            return False
        require(len(d) >= 9 and d[-1] == 1, "truncated return data")
        idx, layer, stage, t, flag = struct.unpack_from("<IBBBB", d)
        require(idx == self.base + self.i, ("unexpected cursor", idx, self.i))
        p = self.s.body(self.i)
        if p == b"RMS":
            require(
                (layer, stage, t, flag)
                == (28, 23, len(self.prompt) + self.i - self.s.norm, 1)
                and len(d) == 9,
                "extra norm",
            )
            self.i += 1
            return True
        if self.i < self.s.n or p[33] != 22:
            return super().read(d)
        require((layer, stage, t, flag) == (28, 22, 0, p[35]), "projection receipt")
        out = d[8:-1]
        size = 16 + 4 * int.from_bytes(p[40:42], "little")
        require(len(out) == size * self.heads, "vocabulary receipt size")
        for head, scores in enumerate(self.scores):
            row = out[head * size : (head + 1) * size]
            lane, start, best, bits = struct.unpack_from("<IIII", row)
            require(lane == head and start * 4 == len(scores), "score offset")
            scores.extend(row[16:])
            for k, (value,) in enumerate(struct.iter_unpack("<f", row[16:])):
                require(math.isfinite(value), "non-finite logit")
                if self.best[head] is None or value > self.best[head]:
                    self.best[head], self.winners[head] = value, start + k
            require(
                self.winners[head] == best
                and struct.pack("<f", self.best[head]) == word(bits),
                "program winner disagrees",
            )
        self.i += 1
        return True

    def complete(self):
        require(self.i == self.s.total, "incomplete stream")
        self.outputs = []
        for i, (raw, target) in enumerate(zip(self.scores, self.targets, strict=True)):
            require(
                len(raw) == 151936 * 4 and sha(raw).hex() == target,
                ("score mismatch", i),
            )
            winner = self.winners[i]
            require(
                winner == self.refs["positions"][len(self.prompt) - 1 + i]["top"],
                "reference winner",
            )
            if (
                i == len(self.outputs)
                and self.outputs == self.draft[:i]
                and not any(t >= 151643 or t == self.stop for t in self.outputs)
            ):
                self.outputs.append(winner)
        require(self.segments == [449] * self.s.n, "checkpoint coverage")
        return {
            "prompt": self.prompt,
            "proposals": self.draft,
            "extraStop": self.stop if self.stop != NO_STOP else None,
            "checkpointHashes": self.ck,
            "predictionScores": 151936 * self.heads,
            "prefixWinners": self.winners,
            "outputIds": self.outputs,
            "scoreSHA256": [sha(raw).hex() for raw in self.scores],
            "scheduleRoot": self.s.digest.hex(),
            "records": self.i,
        }

    def check_close(self, out):
        committed = self.prompt + self.outputs[:-1]
        expect = (
            SALT
            + word(self.outputs[-1])
            + struct.pack("<f", self.best[len(self.outputs) - 1])
            + word(self.base + self.i)
        )
        expect += (
            sha(words(committed))
            + bytes([len(self.outputs)])
            + words(self.outputs)
            + b"\1"
        )
        require(out == expect, "signed close result")


def execute(run, case, window, limit, reorder, recover=False):
    require(
        not recover or (case == "miss" and not limit),
        "recovery requires the full miss case",
    )
    prompt, draft, stop, reference = CASES[case]
    n = len(prompt) + len(draft)
    code = (run / "build/solama_stream62.so").read_bytes()
    require(1 <= window <= 128 and (limit is None or limit > 0), "benchmark arguments")
    pins = json.loads((ROOT / "pins.json").read_bytes())
    require(
        sha(code).hex() == pins["program"] and pins["model"] == PIN,
        "mismatched build or model",
    )
    pid = Pubkey.from_bytes(sha(code))
    payer = Keypair()
    owner = payer.pubkey()
    funding = 30_000_000_000
    # This LiteSVM build otherwise uses 200,000 for v1. Set the same cap
    # explicitly here and in every signed v1 message. Check stock Agave separately.
    meter = ComputeBudget(True)
    meter.compute_unit_limit = MAX
    vm = (
        LiteSVM()
        .with_compute_budget(meter)
        .with_sigverify(True)
        .with_transaction_history(96)
    )
    vm.add_program(pid, code)
    vm.set_account(owner, Account(funding, b"", Pubkey.default()))
    block = vm.latest_blockhash()
    client = Client(pid, payer, n, window)
    rent = vm.minimum_balance_for_rent_exemption(client.size)
    audit = Audit(run, prompt, draft, stop, run / reference)
    result = dict(
        program=sha(code).hex(),
        model=PIN,
        window=window,
        jobBytes=client.size,
        deposit=rent,
        total=0,
        peak=0,
        units=0,
        fees=0,
        wireBytes=0,
        maxWire=0,
        queued=0,
        results=[],
        mode="LiteSVM",
    )
    digest = hashlib.sha256()
    started = time.monotonic()

    def send(tx):
        data = bytes(tx)
        require(len(data) <= 4096, "tx size")
        r = vm.send_transaction(tx)
        if isinstance(r, FailedTransactionMetadata):
            raise RuntimeError(
                (
                    audit.i,
                    audit.s.body(audit.i)[32:44].hex()
                    if audit.i < audit.s.total
                    else None,
                    str(r)[:900],
                )
            )
        ret = r.return_data()
        require(ret.program_id == pid, "program")
        cu = r.compute_units_consumed()
        require(0 < cu <= MAX, "compute")
        result["total"] += 1
        result["units"] += cu
        result["peak"] = max(cu, result["peak"])
        result["fees"] += r.fee()
        result["wireBytes"] += len(data)
        result["maxWire"] = max(result["maxWire"], len(data))
        digest.update(sha(data))
        return ret.data

    require(
        send(client.start(prompt, draft, block, rent, stop)) == audit.s.digest, "start"
    )

    def report():
        print(
            result["total"],
            audit.i,
            audit.ck,
            result["peak"],
            round(time.monotonic() - started, 2),
            flush=True,
        )

    goal = min(audit.s.total, limit or audit.s.total)
    for i in range(goal):
        index = (i ^ 1) if reorder and (i ^ 1) < goal else i
        d = send(client.frame(audit.base + index, audit.s.body(index), block))
        if not audit.read(d):
            result["queued"] += 1
        if (i + 1) % 10000 == 0:
            report()
    while audit.i < goal:
        require(audit.read(send(client.drain(audit.base + audit.i, block))), "unfilled")
    if goal == audit.s.total:
        result["results"].append(audit.complete())
    if recover:
        # Submit an empty continuation: the program must append its true winner,
        # not the rejected draft. Authenticate the resulting two embedding rows.
        expected = prompt + audit.outputs
        require(expected == [785, 2701], "unexpected recovery prefix")
        base = audit.base + audit.i
        audit = Audit(run, expected, [], NO_STOP, run / "refnext", base)
        require(
            send(client.more(base, [], [], block)) == audit.s.digest, "continuation"
        )
        for i in range(audit.s.total):
            d = send(client.frame(base + i, audit.s.body(i), block))
            require(audit.read(d), "continuation must advance")
            if (i + 1) % 10000 == 0:
                report()
        result["results"].append(audit.complete())
    complete = audit.i == audit.s.total
    terminal = send(client.close(complete, block))
    if complete:
        audit.check_close(terminal)
    else:
        require(terminal == b"ABORT\1", "abort")
    require(
        not vm.get_balance(client.addr)
        and vm.get_balance(owner) == funding - result["fees"],
        "refund",
    )
    result.update(
        complete=complete,
        elapsed=round(time.monotonic() - started, 3),
        wireRoot=digest.hexdigest(),
        jobRefund=rent,
    )
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reorder", action="store_true")
    parser.add_argument(
        "--recover", action="store_true", help="continue after the wrong draft"
    )
    args = parser.parse_args()
    execute(args.run, args.case, args.window, args.limit, args.reorder, args.recover)
