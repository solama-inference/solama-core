"""Verify the compressed receipt log without a private key or a network.

The script rebuilds every signed wire from its blockhash, public addresses,
model bytes and schedule. Optional independent sBPF replay disables blockhash
freshness because the private chain itself has already been closed.
"""

import argparse
import base64
import gzip
import json
import time
from hashlib import file_digest, sha256
from itertools import groupby
from pathlib import Path

from solders.account import Account
from solders.compute_budget import ComputeBudget
from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.litesvm import LiteSVM
from solders.message import Message, MessageV1, TransactionConfig
from solders.pubkey import Pubkey
from solders.signature import Signature
from solders.system_program import create_account
from solders.transaction import VersionedTransaction
from solders.transaction_metadata import FailedTransactionMetadata

from session60 import MAX, PROMPTS, Audit, require, sha, words

HERE = Path(__file__).resolve().parent


def run(
    folder,
    capture,
    replay=False,
    *,
    experiment=HERE,
    version=60,
    decoder=Audit,
    position_bytes=136112,
    prepare_job=None,
):
    """Check the release capture and optionally execute each signed instruction."""
    started = time.monotonic()
    package = json.loads((experiment / "evidence/agave.json").read_bytes())
    manifest = package["capture"]
    summary = package["summary"]
    phases = package["events"]
    require(
        summary["complete"]
        and summary["version"] == version
        and summary["modelBytesPreloaded"] == 0,
        "wrong experiment",
    )
    require(
        manifest["rows"] == summary["txs"]
        and capture.stat().st_size == manifest["bytes"],
        "capture size",
    )
    with capture.open("rb") as f:
        require(
            file_digest(f, "sha256").hexdigest() == manifest["sha256"], "capture digest"
        )
    pins = json.loads((experiment / "pins.json").read_bytes())
    require(summary["programSHA256"] == pins["program"], "wrong program")
    code = (folder / f"build/solama_stream{version}.so").read_bytes()
    h = sha(code).hex()
    require(
        h
        == summary["programSHA256"]
        == phases["deployed"]["sha256"]
        == phases["deployed"]["dump_sha256"],
        "executable",
    )
    require(
        phases["start"]["program_absent"]
        and phases["start"]["genesis"] == summary["genesis"],
        "initial deployment",
    )
    require(
        phases["closed"]["programdata_closed"] and phases["test"]["status"] == 0,
        "test or closure",
    )
    require(phases["deployed"]["program"] == summary["program"], "different address")
    require(phases["closed"]["test_delta_lamports"] == summary["fees"], "funding")
    owner = Pubkey.from_string(phases["start"]["payer"])
    program = Pubkey.from_string(summary["program"])
    job = Pubkey.from_string(summary["job"])
    require(
        owner == Pubkey.from_string(phases["deployed"]["upgrade_authority"]),
        "authority",
    )
    window = summary["window"]
    if prepare_job is None:
        n = 7
        ids = PROMPTS[n]
        audit = decoder(folder, ids, folder / f"ref{n}")
        size = 21504 + position_bytes * n + 3840 * window
        opening = bytes([0, n, window]) + words(ids)
    else:
        audit, size, opening = prepare_job(folder, pins, window)
    require(size == summary["jobBytes"] and 1 <= window <= 128, "size")
    meta = [AccountMeta(job, False, True), AccountMeta(owner, True, True)]
    config = TransactionConfig(
        compute_unit_limit=MAX, loaded_accounts_data_size_limit=8 * 1024 * 1024
    )
    seen = set()
    root = sha256()
    queued = drains = total = cu = fee = peak = wires = submitted = largest = 0
    if replay:
        budget = ComputeBudget(True)
        budget.compute_unit_limit = MAX
        vm = (
            LiteSVM()
            .with_compute_budget(budget)
            .with_sigverify(True)
            .with_blockhash_check(False)
            .with_transaction_history(96)
        )
        vm.add_program(program, code)
        vm.set_account(owner, Account(summary["start"], b"", Pubkey.default()))
        require(
            vm.minimum_balance_for_rent_exemption(size) == summary["rent"], "job rent"
        )
    buffered = set()

    def ordered(rows):
        # Slot boundaries are preserved. Independent queued inserts may be
        # reordered inside a slot. The authenticated cursor orders execution.
        for row in rows:
            if row["kind"] == 0:
                yield row
        pending = [r for r in rows if r["out"] == b"QUEUED"]

        def admit():
            if audit.i in buffered:
                return
            for row in pending[:]:
                idx = int.from_bytes(bytes.fromhex(row["ix"])[1:], "little")
                if audit.i < idx < audit.i + window:
                    require(idx not in buffered, "duplicate queue entry")
                    buffered.add(idx)
                    pending.remove(row)
                    yield row

        actions = (r for r in rows if r["kind"] in (1, 2) and r["out"] != b"QUEUED")
        for row in sorted(
            actions, key=lambda r: int.from_bytes(r["out"][:4], "little")
        ):
            yield from admit()
            k = int.from_bytes(bytes.fromhex(row["ix"])[1:], "little")
            if row["kind"] == 1:
                require(k not in buffered and audit.i <= k < audit.i + window, "window")
                buffered.add(k)
            else:
                require(k == audit.i, "drain")
            require(audit.i in buffered, "missing record")
            buffered.remove(audit.i)
            yield row
        yield from admit()
        require(not pending, "unresolved queued insert")
        for row in rows:
            if row["kind"] in (3, 5):
                yield row

    last_slot = 0
    with gzip.open(capture, "rt", encoding="ascii") as file:
        # Preserve the submission-order digest, then replay in ledger order.
        # Every wire digest in the original sequence is verified below.
        submitted_rows = [json.loads(line) for line in file]
        require(len(submitted_rows) == manifest["rows"], "row count")
        for row in submitted_rows:
            root.update(bytes.fromhex(row["wireDigest"]))
        submitted_rows.sort(key=lambda r: r["slot"])
        require(
            submitted_rows[0]["slot"] == summary["firstSlot"]
            and submitted_rows[-1]["slot"] == summary["lastSlot"],
            "slot range",
        )
        for slot, group in groupby(submitted_rows, key=lambda r: r["slot"]):
            require(slot >= last_slot, "slot order")
            last_slot = slot
            rows = []
            for row in group:
                sigs = [Signature.from_string(s) for s in row["s"]]
                require(sigs[0] not in seen, "duplicate signature")
                seen.add(sigs[0])
                block = Hash.from_string(row["hash"])
                prefix_ix = bytes.fromhex(row["ix"])
                kind = prefix_ix[0]
                if kind == 0:
                    require(
                        total == 0 and str(sigs[0]) == summary["openSignature"], "open"
                    )
                    create = create_account(
                        dict(
                            from_pubkey=owner,
                            to_pubkey=job,
                            space=size,
                            lamports=summary["rent"],
                            owner=program,
                        )
                    )
                    data = opening
                    init = Instruction(
                        program, data, [AccountMeta(job, True, True), meta[1]]
                    )
                    msg = Message.new_with_blockhash([create, init], owner, block)
                else:
                    require(kind in (1, 2, 3, 5) and total > 0, "operation")
                    data = prefix_ix
                    if kind == 1:
                        k = int.from_bytes(prefix_ix[1:], "little")
                        require(0 <= k < audit.s.total, "frame")
                        data += audit.s.body(k)
                        submitted += 1
                    elif kind == 2:
                        drains += 1
                    else:
                        require(
                            str(sigs[0]) == summary["closeSignature"]
                            and kind == (3 if summary["complete"] else 5),
                            "close",
                        )
                    msg = MessageV1.try_compile(
                        owner, [Instruction(program, data, meta)], block, config
                    )
                require(data[:5] == prefix_ix, "instruction")
                tx = VersionedTransaction.populate(msg, sigs)
                tx.verify_and_hash_message()
                raw = bytes(tx)
                require(sha(raw).hex() == row["wireDigest"], "wire hash")
                require(len(raw) <= (4096 if kind else 1232), "wire size")
                require(row["fee"] == 5000 * len(sigs) and 0 < row["cu"] <= MAX, "cost")
                row["tx"] = tx
                row["kind"] = kind
                row["out"] = base64.b64decode(row["out"], validate=True)
                wires += len(raw)
                largest = max(largest, len(raw))
                cu += row["cu"]
                peak = max(peak, row["cu"])
                fee += row["fee"]
                total += 1
                rows.append(row)
            for row in ordered(rows):
                kind, out = row["kind"], row["out"]
                if replay:
                    r = vm.send_transaction(row["tx"])
                    require(
                        not isinstance(r, FailedTransactionMetadata),
                        ("replay tx failed", audit.i, str(r)[:340]),
                    )
                    require(
                        r.return_data().program_id == program
                        and r.return_data().data == out
                        and r.fee() == row["fee"],
                        ("replay result mismatch", audit.i),
                    )
                    require(
                        r.compute_units_consumed() == row["cu"],
                        (
                            "meter mismatch",
                            audit.i,
                            r.compute_units_consumed(),
                            row["cu"],
                        ),
                    )
                if kind == 0:
                    require(out == audit.s.digest, "root")
                elif kind == 3:
                    require(out.hex() == summary["terminalHex"], "terminal receipt")
                    audit.check_close(out)
                elif kind == 5:
                    require(out == b"ABORT\1", "abort")
                elif not audit.read(out):
                    queued += 1
            if total % 25000 < len(rows):
                print(
                    "signed messages checked",
                    total,
                    "elapsed",
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
            for row in rows:
                del row["tx"]
    observed = dict(
        txs=total,
        wireRoot=root.hexdigest(),
        fees=fee,
        units=cu,
        maxCU=peak,
        queued=queued,
        drains=drains,
        cursor=audit.i,
        checkpoints=audit.ck,
        wireBytes=wires,
        maxWire=largest,
    )
    for key, value in observed.items():
        require(summary[key] == value, ("disagreement", key, value, summary[key]))
    require(not buffered, "unconsumed queue entries")
    require(
        queued == drains
        and submitted == audit.i
        and total == summary["finalized"] == submitted + drains + 2,
        "coverage",
    )
    require(summary["end"] + fee == summary["start"], "receipt balance")
    if summary["complete"]:
        require(audit.complete() == summary["prediction"], "prediction")
    if replay:
        require(
            vm.get_balance(owner) == summary["end"] and not vm.get_balance(job),
            "simulated refund",
        )
    observed.update(
        signatures=total + 1,
        complete=summary["complete"],
        replayed=replay,
        programHash=h,
    )
    return observed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)

    parser.add_argument(
        "capture", type=Path, help="Compressed job receipts from the release"
    )
    parser.add_argument(
        "--replay", action="store_true", help="Also execute the program in LiteSVM"
    )
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.capture, args.replay), sort_keys=True))
