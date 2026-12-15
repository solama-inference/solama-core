"""Local laboratory. Generate signed input packets and check every receipt."""

from pathlib import Path
import argparse
import hashlib
import json
import math
import mmap
import struct
import sys
import time
from solders.keypair import Keypair
from solders.pubkey import Pubkey
from solders.compute_budget import ComputeBudget
from solders.transaction_metadata import FailedTransactionMetadata
from solders.litesvm import LiteSVM
from solders.account import Account

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "stream60"
sys.path.insert(0, str(SHARED))
from session60 import Client as StreamClient  # noqa: E402
from session60 import MAX, PIN, PROMPTS, require, sha, word, words  # noqa: E402

SALT = b"SLMA0061"
POSITION_BYTES = 28_400


class Stream:
    def __init__(self, folder, ids):
        self.ids = ids
        self.n = n = len(ids)
        self.emb = [(folder / f"emb-{t}.bin").read_bytes() for t in ids]
        with (folder / f"stream-{n}.bin").open("rb") as f:
            self.source = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.offsets = memoryview((folder / f"stream-{n}.idx").read_bytes()).cast("I")
        self.total = len(self.offsets) - 1 + n
        root = (ROOT / "generated/roots.bin").read_bytes()[36 * (n - 1) : 36 * n]
        require(
            root[32:] == word(self.total - n) and sha(self.body(n)) == root[:32],
            "schedule header",
        )
        self.digest = root[:32]

    def body(self, i):
        if i < self.n:
            return self.emb[i]
        i -= self.n
        return self.source[self.offsets[i] : self.offsets[i + 1]]


class Client(StreamClient):
    """Use CORE 60 instructions with the compact account allocation."""

    def __init__(self, pid, payer, capacity, window=32):
        super().__init__(pid, payer, capacity, window)
        self.size = 1024 + 20480 + POSITION_BYTES * capacity + 3840 * window


class Audit:
    def __init__(self, run, ids, refdir, base=0):
        self.s = Stream(run, ids)
        self.base = base
        self.i = self.ck = self.seen = 0
        self.scores = bytearray()
        self.refs = json.loads(
            (SHARED / "evidence" / (refdir.name + ".json")).read_bytes()
        )
        require(
            self.refs["model"] == PIN and self.refs["ids"][: len(ids)] == ids,
            "wrong reference",
        )
        self.segments = [0] * len(ids)
        self.target = self.refs["positions"][len(ids) - 1]["logits"]
        self.winner = None
        self.best = None

    def checkpoint(self, t, l, stage, value):
        i = 0 if l == 255 else 16 * l + stage - (4 if stage >= 19 else 0)
        require(i == self.segments[t], ("checkpoint order", t, l, stage))
        require(
            self.refs["positions"][t]["layers"][0 if l == 255 else l][stage]
            == value.hex(),
            ("checkpoint mismatch", t, l, stage),
        )
        self.segments[t] += 1
        self.ck += 1

    def read(self, d):
        if d == b"QUEUED":
            return False
        require(len(d) >= 9 and d[-1] == 1, "truncated return data")
        idx, l, stage, t, flag = struct.unpack_from("<IBBBB", d)
        require(idx == self.base + self.i, ("unexpected cursor", idx, self.i))
        p = self.s.body(self.i)
        if self.i < self.s.n:
            require((l, stage, t, flag) == (255, 0, self.i, 1), "embedding")
        else:
            require(
                p[32:34] == bytes([l, stage])
                and p[35] == flag
                and int.from_bytes(p[42:44], "little") == t,
                "stage receipt",
            )
        out = d[8:-1]
        if stage == 22:
            start, best, bits = struct.unpack_from("<III", out, 4)
            require(
                start * 4 == len(self.scores)
                and len(out) == 16 + 4 * int.from_bytes(p[40:42], "little"),
                "score offset",
            )
            self.scores.extend(out[16:])
            for k, (value,) in enumerate(struct.iter_unpack("<f", out[16:])):
                require(math.isfinite(value), "non-finite logit")
                if self.best is None or value > self.best:
                    self.best, self.winner = value, start + k
            require(
                self.winner == best and struct.pack("<f", self.best) == word(bits),
                "program winner disagrees",
            )
        elif l == 255 or (1 <= stage <= 20 and stage not in (15, 16, 17, 18) and flag):
            if stage in (3, 4, 5, 11, 19):
                require(len(out) == 32 * self.s.n, "multi-lane checkpoint")
                for k in range(self.s.n):
                    self.checkpoint(k, l, stage, out[k * 32 : k * 32 + 32])
            else:
                self.checkpoint(t, l, stage, out)
        else:
            require(len(out) == 0, "unexpected payload")
        self.i += 1
        return True

    def complete(self):
        require(
            self.i == self.s.total and len(self.scores) == 151936 * 4,
            "incomplete prediction",
        )
        require(
            sha(self.scores).hex() == self.target
            and self.winner == self.refs["positions"][self.s.n - 1]["top"],
            "score mismatch",
        )
        require(self.segments == [449] * self.s.n, "checkpoint coverage")
        return {
            "inputs": self.s.ids,
            "checkpointHashes": self.ck,
            "predictionScores": len(self.scores) // 4,
            "outputId": self.winner,
            "scoreSHA256": sha(self.scores).hex(),
            "scheduleRoot": self.s.digest.hex(),
            "records": self.i,
        }

    def check_close(self, out):
        expect = (
            SALT
            + word(self.winner)
            + struct.pack("<f", self.best)
            + word(self.base + self.i)
            + sha(words(self.s.ids))
            + b"\1"
        )
        require(out == expect, "signed close result")


def execute(run, n, window, extra, limit, reorder):
    ids = PROMPTS[n]
    code = (run / "build/solama_stream61.so").read_bytes()
    require(
        1 <= window <= 128
        and (not extra or (n == 1 and extra == 1))
        and (limit is None or limit > 0),
        "benchmark arguments",
    )
    pins = json.loads((ROOT / "pins.json").read_bytes())
    require(sha(code).hex() == pins["program"], "program hash differs from recorded build")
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
    client = Client(pid, payer, n + extra, window)
    rent = vm.minimum_balance_for_rent_exemption(client.size)
    audit = Audit(run, ids, run / f"ref{n}")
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

    require(send(client.start(ids, block, rent)) == audit.s.digest, "start")
    def report():
        print(
            result["total"], audit.i, audit.ck, result["peak"],
            round(time.monotonic() - started, 2), flush=True,
        )

    for turn in range(1 + extra):
        goal = min(audit.s.total, limit or audit.s.total)
        for i in range(goal):
            index = (i ^ 1) if reorder and (i ^ 1) < goal else i
            d = send(client.frame(audit.base + index, audit.s.body(index), block))
            if not audit.read(d):
                result["queued"] += 1
            if (i + 1) % 10000 == 0:
                report()
        while audit.i < goal:
            require(
                audit.read(send(client.drain(audit.base + audit.i, block))), "unfilled"
            )
        if goal < audit.s.total:
            break
        result["results"].append(audit.complete())
        if turn < extra:
            base = audit.base + audit.i
            ids = ids + [audit.winner]
            audit = Audit(run, ids, run / "refnext", base)
            require(
                send(client.tx(b"\4" + word(base), block)) == audit.s.digest, "continue"
            )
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
    parser.add_argument("n", type=int, choices=[1, 2, 7])
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--extra", type=int, default=0)
    parser.add_argument("--reorder", action="store_true")
    args = parser.parse_args()
    execute(args.run, args.n, args.window, args.extra, args.limit, args.reorder)
