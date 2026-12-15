"""Evaluate a recorded two-turn context in a local LiteSVM with signature checks."""

import argparse
from hashlib import sha256
import json
import mmap
from pathlib import Path
import struct
import sys
import time

from solders.account import Account
from solders.compute_budget import ComputeBudget
from solders.keypair import Keypair
from solders.litesvm import LiteSVM
from solders.pubkey import Pubkey
from solders.transaction_metadata import FailedTransactionMetadata

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "compact61"))
from session61 import Audit, Client, MAX, PIN, require, sha, word, words  # noqa: E402

LAYERS, POSITIONS = 28, 16
CAPACITY, WINDOW = 8, 16
JOB_BYTES = 28_400
JOB_START = 21_504
KV_OFFSET = 18_448
PAIR = 2_048
FUNDING = 30_000_000_000
COMMAND = struct.Struct("<BBBBIHH")


def reference(case="conversation"):
    pins = json.loads((ROOT / "pins.json").read_bytes())
    name = "reference.json" if case == "conversation" else f"{case}-reference.json"
    raw = (ROOT / "evidence" / name).read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw).hex() == pins["references"][case], "Reference digest mismatch")
    ref = json.loads(raw)
    require(ref["model"] == PIN == pins["model"], "Model mismatch")
    return pins, ref


class Frames:
    """Bind the current expected receipt to a logical index, including extra calls."""

    def __init__(self, ids, previous, schedule):
        self.ids = ids
        self.n = len(ids)
        self.digest = bytes.fromhex(schedule["root"])
        split = max(0, previous + self.n - max(previous, 10))
        self.total = schedule["records"] + self.n + LAYERS * (previous + 6 * split)
        self.cursor = -1
        self.header = None

    def expect(self, index, header):
        require(index == self.cursor + 1 and index < self.total, "Frame order")
        self.cursor, self.header = index, header

    def body(self, index):
        require(index == self.cursor, "Receipt order")
        return self.header

    def packets(self, folder):
        for token in self.ids:
            yield (folder / f"emb-{token}.bin").read_bytes()
        path = folder / f"stream-{self.n}.bin"
        offsets = memoryview(path.with_suffix(".idx").read_bytes()).cast("I")
        with (
            path.open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as pages,
        ):
            require(offsets[0] == 0 and offsets[-1] == len(pages), "Stream bounds")
            link = self.digest
            for start, end in zip(offsets[:-1], offsets[1:], strict=True):
                require(44 <= end - start <= 3824, "Frame length")
                page = pages[start:end]
                require(sha(page) == link, "Unauthenticated stream fragment")
                link = page[:32]
                yield page
            require(link == bytes(32), "Incomplete stream")


class Turn(Audit):
    """Reuse the compact decoder's stage, score and checkpoint validation."""

    def __init__(self, ids, previous, base, pins, ref):
        self.s = Frames(ids, previous, pins["schedules"][len(ids) - 1])
        self.base = base
        self.i = self.ck = 0
        self.refs = {"positions": ref["positions"][previous : previous + len(ids)]}
        self.target = self.refs["positions"][-1]["logits"]
        self.scores = bytearray()
        self.segments = [0] * len(ids)
        self.winner = self.best = None


def capture(cache, data, refs, layer, previous):
    """Export K/V pairs only from the account after stage 8 of this layer."""
    for lane, row in enumerate(refs):
        start = JOB_START + JOB_BYTES * lane + KV_OFFSET
        pair = data[start : start + PAIR]
        position = previous + lane
        digest = JOB_START + JOB_BYTES * CAPACITY + 32 * (layer * POSITIONS + position)
        require(
            len(pair) == PAIR and sha(pair) == data[digest : digest + 32],
            "K/V commitment",
        )
        stages = row["layers"][layer]
        require(
            sha(pair[:1024]).hex() == stages[7] and sha(pair[1024:]).hex() == stages[8],
            "K/V reference mismatch",
        )
        cache[layer, position] = pair


def execute(folder, smoke=False, case="conversation"):
    pins, ref = reference(case)
    code = (folder / "build/solama_stream63.so").read_bytes()
    require(sha(code).hex() == pins["program"], "Executable digest mismatch")
    program = Pubkey.from_bytes(sha(code))
    payer = Keypair()
    owner = payer.pubkey()
    client = Client(program, payer, CAPACITY, WINDOW)
    client.size = 66_560 + CAPACITY * JOB_BYTES + WINDOW * 3840

    def fresh():
        meter = ComputeBudget(True)
        meter.compute_unit_limit = MAX
        vm = (
            LiteSVM()
            .with_compute_budget(meter)
            .with_sigverify(True)
            .with_transaction_history(96)
        )
        vm.add_program(program, code)
        return vm

    vm = fresh()
    vm.set_account(owner, Account(FUNDING, b"", Pubkey.default()))
    block = vm.latest_blockhash()
    deposit = vm.minimum_balance_for_rent_exemption(client.size)
    result = dict(
        mode="LiteSVM",
        version=63,
        model=PIN,
        program=pins["program"],
        jobBytes=client.size,
        window=WINDOW,
        capacity=CAPACITY,
        deposit=deposit,
        total=0,
        peak=0,
        fees=0,
        units=0,
        wireBytes=0,
        maxWire=0,
        maxAttention=0,
        restoreCount=0,
        splitCount=0,
        results=[],
        controls=[],
    )
    wire_hash = sha256()

    def send(tx):
        wire = bytes(tx)
        require(len(wire) <= 4096, "Oversize transaction")
        reply = vm.send_transaction(tx)
        if isinstance(reply, FailedTransactionMetadata):
            raise RuntimeError((result["total"], reply.err().to_json()))
        ret = reply.return_data()
        used = reply.compute_units_consumed()
        require(ret.program_id == program and 0 < used <= MAX, "Invalid receipt")
        result["peak"] = max(result["peak"], used)
        result["maxWire"] = max(result["maxWire"], len(wire))
        result["total"] += 1
        result["units"] += used
        result["fees"] += reply.fee()
        result["wireBytes"] += len(wire)
        wire_hash.update(sha(wire))
        return ret.data, used

    def reject(cursor, pair, name):
        # Each negative control starts on an isolated copy of the real state.
        test = fresh()
        before = vm.get_account(client.addr)
        test.set_account(client.addr, before)
        test.set_account(owner, vm.get_account(owner))
        tx = client.frame(cursor, b"KV" + pair, test.latest_blockhash())
        reply = test.send_transaction(tx)
        require(isinstance(reply, FailedTransactionMetadata), "Bad K/V was accepted")
        require(
            json.loads(reply.err().to_json()) == [0, 51], "Unexpected K/V rejection"
        )
        require(test.get_account(client.addr) == before, "Failed call changed account")
        result["controls"].append(name)

    def frame(audit, body, expected):
        audit.s.expect(audit.i, expected)
        data, used = send(client.frame(audit.base + audit.i, body, block))
        require(audit.read(data), "Unexpected queue")
        if data[5] == 9:
            result["maxAttention"] = max(result["maxAttention"], used)

    start = time.monotonic()
    context, cache, base = [], {}, 0
    winner = None
    # The country controls use a two-prediction sequential reference. Make
    # the second call empty so only the previous winner enters the next pass.
    requests = [turn["ids"] for turn in ref["turns"]]
    if case != "conversation":
        requests.append([])
    require(len(requests) == 2, "Expected a pair of signed calls")
    for turn, suffix in enumerate(requests):
        previous = len(context)
        ids = [winner] + suffix if turn else suffix[:]
        context.extend(ids)
        require(context == ref["ids"][: len(context)], "Context mismatch")
        audit = Turn(ids, previous, base, pins, ref)
        opening = (
            client.tx(b"\x04" + word(base) + words(suffix), block)
            if turn
            else client.start(ids, block, deposit)
        )
        require(send(opening)[0] == audit.s.digest, "Start root")
        for index, page in enumerate(audit.s.packets(folder)):
            if index < len(ids):
                frame(audit, page, page)
                continue
            layer, stage, _, final, _, _, lane = COMMAND.unpack_from(page, 32)
            if stage == 9 and previous + lane >= 10:
                frame(audit, page, page[:35] + b"\0" + page[36:])
                frame(audit, b"ATT", page)
                result["splitCount"] += 1
            else:
                frame(audit, page, page)
            if stage == 8 and final and lane + 1 == len(ids):
                capture(
                    cache,
                    vm.get_account(client.addr).data,
                    audit.refs["positions"],
                    layer,
                    previous,
                )
                for old in range(previous):
                    pair = cache[layer, old]
                    if layer == 0 and old == 0:
                        cursor = base + audit.i
                        reject(cursor, bytes([pair[0] ^ 1]) + pair[1:], "changed byte")
                        reject(cursor, cache[0, 1], "wrong position")
                        reject(cursor, cache[1, 0], "wrong layer")
                    expected = bytes(32) + COMMAND.pack(layer, 23, 0, 0, 0, 1, old)
                    frame(audit, b"KV" + pair, expected)
                    result["restoreCount"] += 1
            if smoke and layer == 1:
                require(
                    send(client.close(False, block))[0] == b"ABORT\x01", "Abort failed"
                )
                require(
                    vm.get_balance(owner) + result["fees"] == FUNDING, "Abort refund"
                )
                return dict(
                    complete=False,
                    checkpoints=audit.ck,
                    pairs=len(cache),
                    total=result["total"],
                )
            if index % 50_000 == 0:
                print(
                    f"Turn {turn + 1}  {base + audit.i:,} frames  {audit.ck:,} checkpoints",
                    flush=True,
                )
        entry = audit.complete()
        winner = audit.winner
        base += audit.i
        entry.update(
            context=len(context), additionalUserIds=suffix, committedKV=len(cache)
        )
        result["results"].append(entry)

    closed, _ = send(client.close(True, block))
    expected = (
        b"SLMA0063"
        + word(winner)
        + struct.pack("<f", audit.best)
        + word(base)
        + sha(words(context))
        + b"\x01"
    )
    require(closed == expected, "Terminal receipt")
    require(
        vm.get_balance(owner) + result["fees"] == FUNDING
        and not vm.get_balance(client.addr),
        "Refund mismatch",
    )
    require(
        result["total"] == base + 3 and result["fees"] == 5000 * (result["total"] + 1),
        "Transaction or fee count mismatch",
    )
    result.update(
        complete=True,
        elapsed=round(time.monotonic() - start, 3),
        jobRefund=deposit,
        wireRoot=wire_hash.hexdigest(),
        context=context,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--case", choices=("conversation", "france", "japan"), default="conversation"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Check one layer and abort"
    )
    args = parser.parse_args()
    print(json.dumps(execute(args.run, args.smoke, args.case)), flush=True)
