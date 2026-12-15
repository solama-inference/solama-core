"""Independent signed CORE 63 baseline for the four CORE 64 prefixes."""

import argparse
from hashlib import sha256
import json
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

from fixtures64 import HERE as ROOT, PREFIXES as PROMPTS, reference

SIBLING = ROOT.parent / "context63"
sys.path.insert(0, str(SIBLING))
from session63 import (  # noqa: E402
    CAPACITY,
    WINDOW,
    JOB_BYTES,
    FUNDING,
    PIN,
    MAX,
    COMMAND,
    Client,
    Turn,
    capture,
    require,
    sha,
    word,
    words,
)


def execute(folder, case):
    pins = json.loads((SIBLING / "pins.json").read_bytes())
    ref = reference(case)
    require(ref["model"] == PIN and ref["prompt"] == PROMPTS[case], "Wrong reference")
    prompt = ref["turns"][0]["ids"]
    require(
        len(prompt) == 2 and len(ref["ids"]) == 4,
        "Expected two input positions and three predictions",
    )
    code = (folder / "build/solama_stream63.so").read_bytes()
    require(sha(code).hex() == pins["program"], "Mismatched CORE 63 program")
    pid = Pubkey.from_bytes(sha(code))
    meter = ComputeBudget(True)
    meter.compute_unit_limit = MAX
    vm = (
        LiteSVM()
        .with_compute_budget(meter)
        .with_sigverify(True)
        .with_transaction_history(96)
    )
    vm.add_program(pid, code)
    signer = Keypair()
    vm.set_account(signer.pubkey(), Account(FUNDING, b"", Pubkey.default()))
    client = Client(pid, signer, CAPACITY, WINDOW)
    client.size = 66_560 + CAPACITY * JOB_BYTES + WINDOW * 3840
    block = vm.latest_blockhash()
    rent = vm.minimum_balance_for_rent_exemption(client.size)
    report = dict(
        mode="LiteSVM",
        version=63,
        model=PIN,
        program=pins["program"],
        case=case,
        prompt=PROMPTS[case],
        capacity=CAPACITY,
        window=WINDOW,
        jobBytes=client.size,
        deposit=rent,
        total=0,
        units=0,
        peak=0,
        fees=0,
        wireBytes=0,
        maxWire=0,
        restoreCount=0,
        results=[],
    )
    wires = sha256()

    def send(tx):
        wire = bytes(tx)
        require(len(wire) <= 4096, "Oversize message")
        receipt = vm.send_transaction(tx)
        if isinstance(receipt, FailedTransactionMetadata):
            raise RuntimeError((report["total"], receipt.err().to_json()))
        out = receipt.return_data()
        used = receipt.compute_units_consumed()
        require(out.program_id == pid and 0 < used <= MAX, "Invalid receipt")
        report["total"] += 1
        report["fees"] += receipt.fee()
        report["units"] += used
        report["peak"] = max(report["peak"], used)
        report["maxWire"] = max(report["maxWire"], len(wire))
        report["wireBytes"] += len(wire)
        wires.update(sha(wire))
        return out.data

    def frame(audit, body, expected):
        audit.s.expect(audit.i, expected)
        data = send(client.frame(audit.base + audit.i, body, block))
        require(audit.read(data), "Unexpected queue")

    cache, context, cursor = {}, [], 0
    winner = None
    started = time.monotonic()
    for turn in range(3):
        # No prompt suffix, proposed tokens, or expected result on continuation.
        # The program appends its own previous prediction. Only its embedding
        # opening and the new model pass follow the cursor instruction.
        if turn == 0:
            ids = prompt
            opening = client.start(prompt, block, rent)
        else:
            ids = [winner]
            opening = client.tx(b"\x04" + word(cursor), block)
        previous = len(context)
        context.extend(ids)
        require(context == ref["ids"][: len(context)], "Prefix diverged")
        audit = Turn(ids, previous, cursor, pins, ref)
        require(send(opening) == audit.s.digest, "Wrong schedule root")
        for index, page in enumerate(audit.s.packets(folder)):
            frame(audit, page, page)
            if index < len(ids):
                continue
            layer, stage, _, final, _, _, lane = COMMAND.unpack_from(page, 32)
            if stage == 8 and final and lane + 1 == len(ids):
                capture(
                    cache,
                    vm.get_account(client.addr).data,
                    audit.refs["positions"],
                    layer,
                    previous,
                )
                for old in range(previous):
                    expected = bytes(32) + COMMAND.pack(layer, 23, 0, 0, 0, 1, old)
                    frame(audit, b"KV" + cache[layer, old], expected)
                    report["restoreCount"] += 1
            if index % 50000 == 0:
                print(
                    f"Case {case}  pass {turn + 1}  {report['total']:,} signed transactions",
                    flush=True,
                )
        result = audit.complete()
        winner = result["outputId"]
        result.update(
            context=len(context),
            additionalUserIds=prompt if turn == 0 else [],
            committedKV=len(cache),
        )
        cursor += audit.i
        report["results"].append(result)
        print(f"Pass {turn + 1} matched prediction {audit.winner}", flush=True)

    closed = send(client.close(True, block))
    expected = (
        b"SLMA0063"
        + word(audit.winner)
        + struct.pack("<f", audit.best)
        + word(cursor)
        + sha(words(context))
        + b"\x01"
    )
    require(closed == expected, "Wrong terminal receipt")
    require(
        vm.get_balance(signer.pubkey()) + report["fees"] == FUNDING
        and not vm.get_balance(client.addr),
        "Refund mismatch",
    )
    require(
        report["total"] == cursor + 4
        and report["fees"] == 5000 * (report["total"] + 1),
        "Transaction or fee mismatch",
    )
    report.update(
        complete=True,
        elapsed=round(time.monotonic() - started, 3),
        jobRefund=rent,
        wireRoot=wires.hexdigest(),
        context=context,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--case", type=int, choices=range(4), required=True)
    args = parser.parse_args()
    print(json.dumps(execute(args.run, args.case)), flush=True)
