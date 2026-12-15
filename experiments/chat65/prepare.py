"""Regenerate local packet streams and just the openings used in the two dialogues."""

import argparse
from array import array
from filecmp import cmp
from hashlib import sha256
import mmap
from pathlib import Path
from struct import Struct
import sys
from tempfile import TemporaryDirectory

from constants import HERE, SHARED, commitments, digest, reference

sys.path.insert(0, str(SHARED))
from plan61 import records  # noqa: E402

U32 = Struct("<I")
VOCAB, DEPTH, ROW, EMBED_OFFSET = 151_936, 18, 864, 197_389_856
SCHEDULES = (1, 3, 8)
OUTPUT_FRAMES = 50_648


def stream(model, folder, positions, pins):
    """Link each record backwards and verify the prefill boundary and full root."""
    if positions not in SCHEDULES:
        raise ValueError("Unsupported dialogue schedule")
    schedule = pins["schedules"][positions - 1]
    offsets = array("I", [0])
    if offsets.itemsize != 4:
        raise RuntimeError("A 32-bit unsigned integer index is required")
    path = folder / f"stream-{positions}.bin"
    with path.open("x+b") as dest:
        for body in records(model, positions):
            if not 12 <= len(body) <= 3792:
                raise ValueError("Unexpected record length")
            dest.write(bytes(32) + body)
            offsets.append(dest.tell())
        count = len(offsets) - 1
        if count != schedule["records"] or count <= OUTPUT_FRAMES:
            raise ValueError("Record count differs from commitment")
        dest.flush()
        link = bytes(32)
        with mmap.mmap(dest.fileno(), 0) as data:
            for i in reversed(range(count)):
                start = offsets[i]
                data[start : start + 32] = link
                link = sha256(data[start : offsets[i + 1]]).digest()
                if i == count - OUTPUT_FRAMES and (
                    link != digest(pins["cut"]) or data[start + 33] != 21
                ):
                    raise ValueError("Output normalization boundary mismatch")
    if link != digest(schedule["root"]):
        raise ValueError("Stream root mismatch")
    if sys.byteorder == "big":
        offsets.byteswap()
    path.with_suffix(".idx").write_bytes(offsets.tobytes())
    return count


def embeddings(model, folder, tokens, expected):
    """Construct the tree in memory and retain proofs only for consumed IDs."""
    with model.open("rb") as source:
        source.seek(EMBED_OFFSET)
        table = source.read(ROW * VOCAB)
    if len(table) != ROW * VOCAB or any(not 0 <= t < VOCAB for t in tokens):
        raise ValueError("Incomplete table or invalid token")

    def row(t):
        return table[t * ROW : (t + 1) * ROW]

    proofs = {t: bytearray(row(t)) for t in tokens}
    nodes = [sha256(U32.pack(t) + row(t)).digest() for t in range(VOCAB)]
    nodes.extend([bytes(32)] * ((1 << DEPTH) - VOCAB))
    for depth in range(DEPTH):
        for token, proof in proofs.items():
            proof.extend(nodes[(token >> depth) ^ 1])
        nodes = [
            sha256(b"\x01" + nodes[i] + nodes[i + 1]).digest()
            for i in range(0, len(nodes), 2)
        ]
    if nodes != [expected]:
        raise ValueError("Embedding commitment mismatch")
    for token, proof in proofs.items():
        (folder / f"emb-{token}.bin").write_bytes(proof)


def prepare(model, output, positions):
    output = output.resolve()
    if output.is_relative_to(HERE.parents[1]):
        raise ValueError("Place reconstructed files outside the checkout")
    selected = tuple(dict.fromkeys(positions))
    if not selected:
        raise ValueError("Select at least one schedule")
    pins, _, root = commitments()
    tokens = sorted({t for n in (7, 9) for t in reference(n, pins)["ids"]})
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        folder = Path(temp)
        for n in selected:
            count = stream(model, folder, n, pins)
            print(f"Verified {count:,} records for {n} position(s)", flush=True)
        embeddings(model, folder, tokens, root)
        pending = []
        for source in folder.iterdir():
            target = output / source.name
            if target.is_symlink() or (
                target.exists() and not cmp(source, target, shallow=False)
            ):
                raise FileExistsError(f"Refusing to replace {source.name}")
            if not target.exists():
                pending.append((source, target))
        for source, target in pending:
            target.hardlink_to(source)
    print(f"Verified {len(tokens)} distinct dialogue embedding proofs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Pinned local Q4_K_M GGUF")
    parser.add_argument("output", type=Path, help="Directory outside this checkout")
    parser.add_argument("--positions", type=int, nargs="+", choices=SCHEDULES)
    args = parser.parse_args()
    prepare(args.model, args.output, args.positions or SCHEDULES)
