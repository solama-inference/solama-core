"""Measure how much of a signed seven-position prediction actually carries weights.

Use only the local inputs from prepare.py. The packing floor assumes all current
parameter payload bytes must cross the wire once. A change in model representation,
storage or reuse can change that assumption.
"""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from struct import Struct
import argparse
import json
import mmap

HERE = Path(__file__).resolve().parent
HEADER = Struct("<BBBBIHH")
LIMIT = 4096


def require(value, detail):
    if not value:
        raise ValueError(detail)


def measure(folder):
    run = json.loads((HERE / "evidence/agave.json").read_bytes())["summary"]
    prediction = run["prediction"]
    n = len(prediction["inputs"])
    cursor = bytes.fromhex(prediction["scheduleRoot"])
    raw = memoryview((folder / f"stream-{n}.idx").read_bytes()).cast("I")
    require(len(raw) == prediction["records"] - n + 1, "Record count")
    groups, seen = Counter(), set()
    with (folder / f"stream-{n}.bin").open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            require(raw[0] == 0 and raw[-1] == len(buf), "Index boundaries")
            for i in range(len(raw) - 1):
                start, end = raw[i], raw[i + 1]
                require(44 <= end - start <= 3840, "Invalid frame")
                frame = buf[start:end]
                require(sha256(frame).digest() == cursor, "Schedule digest")
                cursor = frame[:32]
                layer, stage, *_ = HEADER.unpack_from(frame, 32)
                count = len(frame) - 32 - HEADER.size
                if stage in (0, 21):
                    group = "normalizationAndBias"
                elif stage in (3, 4, 5, 11):
                    group = "attention"
                elif stage in (15, 16, 19):
                    group = "feedForward"
                elif stage == 22:
                    group = "outputProjection"
                else:
                    require(count == 0, "Unknown payload")
                    continue
                if layer < 28:
                    seen.add(layer)
                groups[group] += count
    require(cursor == bytes(32) and seen == set(range(28)), "Incomplete stream")
    require(groups["outputProjection"] == 151936 * 1260, "Vocabulary shape")
    # Exclude the seven embedding inputs and Merkle proofs entirely.
    # Ignoring those bytes makes this a conservative packing bound.
    payload = sum(groups.values())
    minimum = (payload + LIMIT - 1) // LIMIT
    require(minimum <= run["txs"], "Inconsistent bound")
    return dict(
        program=run["programSHA256"],
        scheduleRoot=prediction["scheduleRoot"],
        scope="Same quantized parameter payload, excluding embeddings, commands and transaction overhead",
        bytesByGroup=dict(sorted(groups.items())),
        parameterBytes=payload,
        signedBytes=run["wireBytes"],
        actualJobTransactions=run["txs"],
        wireLimitAssumed=LIMIT,
        minimumTransactionsForPayloadAlone=minimum,
        maximumTransactionReductionPercent=round((1 - minimum / run["txs"]) * 100, 4),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.folder), indent=2))
