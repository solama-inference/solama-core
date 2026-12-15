"""Offline signed ChatML execution with authenticated attention history."""

from pathlib import Path
from hashlib import sha256
import argparse
import json
import time
import sys
import struct
from solders.account import Account
from solders.compute_budget import ComputeBudget
from solders.instruction import Instruction, AccountMeta
from solders.keypair import Keypair
from solders.litesvm import LiteSVM
from solders.pubkey import Pubkey
from solders.system_program import create_account
from solders.transaction import Transaction
from solders.transaction_metadata import FailedTransactionMetadata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "context63"))
from session63 import (  # noqa: E402
    Turn,
    Client,
    MAX,
    PIN,
    CAPACITY,
    WINDOW,
    FUNDING,
    COMMAND,
    require,
    words,
    word,
    sha,
)

TAG = b"SLMA0065"
PREFILL_SKIP = 50648
SPLIT_AT = 10
CONTEXT = 64
END = 151645
USER1 = [
    151644,
    872,
    198,
    5050,
    1372,
    374,
    220,
    22,
    13,
    17841,
    10402,
    13,
    151645,
    198,
    151644,
    77091,
    198,
]
USER2 = [
    198,
    151644,
    872,
    198,
    3838,
    572,
    847,
    1372,
    30,
    422,
    18667,
    1172,
    13,
    151645,
    198,
    151644,
    77091,
    198,
]


def extra_calls(pos):
    """Count attention continuation frames per pair of heads at one position."""
    if pos < SPLIT_AT:
        return 0
    if pos < 16:
        return 1
    return 4 * ((pos + 16) // 16) - 1


class Conversation(Client):
    def __init__(self, pid, payer):
        super().__init__(pid, payer, CAPACITY, WINDOW)
        self.size = 207872 + CAPACITY * 28400 + WINDOW * 3840

    def start(self, ids, block, rent, prefill):
        create = create_account(
            dict(
                from_pubkey=self.owner,
                to_pubkey=self.addr,
                lamports=rent,
                space=self.size,
                owner=self.pid,
            )
        )
        data = bytes([0, self.capacity, self.window, int(prefill)]) + words(ids)
        init = Instruction(
            self.pid, data, [AccountMeta(self.addr, True, True), self.meta[1]]
        )
        return Transaction.new_signed_with_payer(
            [create, init], self.owner, [self.payer, self.job], block
        )

    def advance(self, cursor, user, prefill, block):
        return self.tx(
            bytes([4]) + word(cursor) + bytes([int(prefill)]) + words(user), block
        )


def save(cache, data, refs, layer, prior):
    """Retain authenticated values emitted by this layer before lane reuse."""
    for lane, row in enumerate(refs):
        start = 21504 + 28400 * lane + 18448
        pair = data[start : start + 2048]
        pos = prior + lane
        off = 21504 + CAPACITY * 28400 + 32 * (layer * CONTEXT + pos)
        require(
            len(pair) == 2048 and sha(pair) == data[off : off + 32],
            ("pair digest", layer, pos),
        )
        stage = row["layers"][layer]
        require(
            sha(pair[:1024]).hex() == stage[7] and sha(pair[1024:]).hex() == stage[8],
            "attention reference",
        )
        cache[layer, pos] = pair


def execute(run, number, smoke=False):
    pins = json.loads((HERE / "pins.json").read_bytes())
    raw = (
        (HERE / "evidence" / f"dialog{number}.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(sha(raw).hex() == pins["references"][str(number)], "reference digest")
    ref = json.loads(raw)
    code = (run / "build/solama_stream65.so").read_bytes()
    require(
        ref["model"] == pins["model"] == PIN and sha(code).hex() == pins["program"],
        "program pins",
    )
    pid = Pubkey.from_bytes(sha(code))
    payer = Keypair()
    owner = payer.pubkey()
    c = Conversation(pid, payer)
    budget = ComputeBudget(True)
    budget.compute_unit_limit = MAX
    vm = (
        LiteSVM()
        .with_compute_budget(budget)
        .with_sigverify(True)
        .with_transaction_history(96)
    )
    vm.add_program(pid, code)
    vm.set_account(owner, Account(FUNDING, b"", Pubkey.default()))
    deposit = vm.minimum_balance_for_rent_exemption(c.size)
    bh = vm.latest_blockhash()
    result = dict(
        version=65,
        mode="LiteSVM",
        program=pins["program"],
        model=PIN,
        number=number,
        capacity=CAPACITY,
        window=WINDOW,
        jobBytes=c.size,
        deposit=deposit,
        total=0,
        fees=0,
        units=0,
        peak=0,
        maxWire=0,
        wireBytes=0,
        passes=[],
        generated=[],
    )
    digest = sha256()
    histories = {}
    context = []
    start = time.monotonic()

    def send(tx):
        wire = bytes(tx)
        require(len(wire) <= 4096, "wire")
        r = vm.send_transaction(tx)
        if isinstance(r, FailedTransactionMetadata):
            raise RuntimeError((result["total"], str(r)[:640]))
        units = r.compute_units_consumed()
        ret = r.return_data()
        require(0 < units <= MAX and ret.program_id == pid, "CU limit or program")
        result["total"] += 1
        result["peak"] = max(result["peak"], units)
        result["units"] += units
        result["fees"] += r.fee()
        result["maxWire"] = max(result["maxWire"], len(wire))
        result["wireBytes"] += len(wire)
        digest.update(sha(wire))
        return ret.data

    def frame(a, body, expected):
        a.s.expect(a.i, expected)
        try:
            reply = send(c.frame(a.base + a.i, body, bh))
            require(a.read(reply), "unexpected queue")
        except Exception:
            print("frame", a.base, a.i, expected[32:44].hex(), flush=True)
            raise

    previous_winner = None
    base = 0
    prompts = [USER1.copy(), USER2.copy()]
    prompts[0][7] = {7: 22, 9: 24}[number]
    for turn, user in enumerate(prompts):
        answers = []
        result["generated"].append(answers)
        while True:
            previous = len(context)
            auto = [] if previous_winner is None else [previous_winner]
            supplied = user[: CAPACITY - len(auto)]
            user = user[len(supplied) :]
            ids = auto + supplied
            prefill = bool(user)
            require(ids and previous + len(ids) <= CONTEXT, "capacity")
            context.extend(ids)
            require(
                ref["ids"][: len(context)] == context,
                "context disagrees with reference",
            )
            audit = Turn(ids, previous, base, pins, ref)
            extra = 168 * sum(extra_calls(pos) for pos in range(previous, len(context)))
            records = pins["schedules"][len(ids) - 1]["records"]
            if prefill:
                records -= PREFILL_SKIP
            audit.s.total = records + len(ids) + 28 * previous + extra
            tx = (
                c.start(supplied, bh, deposit, prefill)
                if not base
                else c.advance(base, supplied, prefill, bh)
            )
            require(send(tx) == audit.s.digest, "pass root")
            print(
                "start",
                len(result["passes"]) + 1,
                "context",
                len(context),
                "prefix only",
                prefill,
                "frames",
                audit.s.total,
                flush=True,
            )
            for i, page in enumerate(audit.s.packets(run)):
                if i < len(ids):
                    frame(audit, page, page)
                    continue
                layer, stage, unit, last, lo, count, lane = COMMAND.unpack_from(
                    page, 32
                )
                split = extra_calls(previous + lane) if stage == 9 else 0
                if split:
                    pending = page[:35] + bytes(1) + page[36:]
                    frame(audit, page, pending)
                    for part in range(split):
                        frame(audit, b"ATT", page if part + 1 == split else pending)
                else:
                    frame(audit, page, page)
                if stage == 8 and last and lane + 1 == len(ids):
                    save(
                        histories,
                        vm.get_account(c.addr).data,
                        audit.refs["positions"],
                        layer,
                        previous,
                    )
                    for t in range(previous):
                        kv = histories[layer, t]
                        frame(
                            audit,
                            b"KV" + kv,
                            bytes(32) + COMMAND.pack(layer, 23, 0, 0, 0, 1, t),
                        )
                if i % 50000 == 0:
                    print(
                        "cursor",
                        base + audit.i,
                        "peak",
                        result["peak"],
                        "seconds",
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
                if smoke and i >= 10000:
                    require(send(c.close(False, bh)) == b"ABORT\x01", "abort")
                    require(
                        vm.get_balance(owner) == FUNDING - result["fees"]
                        and not vm.get_balance(c.addr),
                        "smoke refund",
                    )
                    return dict(
                        complete=False, checkpoints=audit.ck, cached=len(histories)
                    )
                if i + 1 == len(ids) + records:
                    if prefill:
                        require(
                            (layer, stage, last, lane) == (27, 20, 1, len(ids) - 1)
                            and page[:32].hex() == pins["cut"],
                            "prefill tail",
                        )
                    break
            require(
                audit.i == audit.s.total and audit.segments == [449] * len(ids),
                "frame coverage",
            )
            if prefill:
                require(
                    not audit.scores and audit.winner is None,
                    "unexpected prefill prediction",
                )
                entry = dict(
                    inputs=ids,
                    outputId=None,
                    checkpointHashes=audit.ck,
                    predictionScores=0,
                    records=audit.i,
                    scheduleRoot=audit.s.digest.hex(),
                )
                previous_winner = None
            else:
                entry = audit.complete()
                answers.append(audit.winner)
                previous_winner = audit.winner
            entry.update(
                turn=turn,
                context=len(context),
                supplied=supplied,
                restores=28 * previous,
                extraAttentionFrames=extra,
                prefill=prefill,
            )
            result["passes"].append(entry)
            base += audit.i
            print(
                "matched",
                base,
                "output",
                previous_winner,
                "elapsed",
                round(time.monotonic() - start, 2),
                flush=True,
            )
            if prefill:
                continue
            if previous_winner == END:
                break
            require(
                len(answers) < 6 and previous_winner < 151643,
                "no end-of-turn marker within limit",
            )
        require(answers == ref["turns"][turn]["generated"], "different response")
    closing = send(c.close(True, bh))
    expected = (
        TAG
        + word(audit.winner)
        + struct.pack("<f", audit.best)
        + word(base)
        + sha(words(context))
        + b"\x01"
    )
    require(closing == expected, "closing commitment")
    require(
        not vm.get_balance(c.addr)
        and vm.get_balance(owner) + result["fees"] == FUNDING,
        "deposit",
    )
    require(
        result["total"] == base + len(result["passes"]) + 1
        and result["fees"] == 5000 * (result["total"] + 1),
        "accounting",
    )
    result.update(
        complete=True,
        elapsed=round(time.monotonic() - start, 3),
        jobRefund=deposit,
        wireRoot=digest.hexdigest(),
        terminal=closing.hex(),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("number", type=int, choices=(7, 9))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    print(json.dumps(execute(args.run, args.number, args.smoke)))
