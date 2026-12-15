"""Rebuild the eight-position schedule and the two long examples' embedding proofs."""

import argparse
from array import array
from filecmp import cmp
from hashlib import sha256
import mmap
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

SHARED = Path(__file__).resolve().parents[1] / "compact61"
sys.path.insert(0, str(SHARED))
from plan61 import records  # noqa: E402
from prepare import DEPTH, EMBED_OFFSET, ROW, U32, VOCAB  # noqa: E402

TOKENS = (32, 17944, 374, 264, 4237, 46933, 429, 7424, 16, 11)


def build_stream(model, directory):
    """Use the compact decoder's schedule. Draft normalization markers are inserted at runtime."""
    pins = (SHARED / "generated/roots.bin").read_bytes()
    offsets = array("I", [0])
    if offsets.itemsize != 4:
        raise RuntimeError("Requires 32-bit unsigned integer offsets")
    with (directory / "stream-8.bin").open("x+b") as stream:
        for body in records(model, 8):
            if not 12 <= len(body) <= 3792:
                raise ValueError("Invalid command length")
            stream.write(bytes(32) + body)
            offsets.append(stream.tell())
        stream.flush()
        link = bytes(32)
        with mmap.mmap(stream.fileno(), 0) as data:
            for i in reversed(range(len(offsets) - 1)):
                start = offsets[i]
                data[start : start + 32] = link
                link = sha256(data[start : offsets[i + 1]]).digest()
    if len(pins) != 288 or pins[-36:] != link + struct.pack("<I", len(offsets) - 1):
        raise ValueError("Unexpected schedule root or length")
    if sys.byteorder == "big":
        offsets.byteswap()
    (directory / "stream-8.idx").write_bytes(offsets.tobytes())


def build_embeddings(model, directory):
    expected = (SHARED / "generated/embedding.bin").read_bytes()
    with model.open("rb") as source:
        source.seek(EMBED_OFFSET)
        rows = source.read(ROW * VOCAB)
    if len(rows) != ROW * VOCAB:
        raise ValueError("Incomplete embedding table")

    def row(token):
        return rows[token * ROW : (token + 1) * ROW]

    proofs = {token: bytearray(row(token)) for token in TOKENS}
    nodes = [sha256(U32.pack(i) + row(i)).digest() for i in range(VOCAB)]
    nodes.extend([bytes(32)] * ((1 << DEPTH) - VOCAB))
    for depth in range(DEPTH):
        for token, proof in proofs.items():
            proof.extend(nodes[(token >> depth) ^ 1])
        nodes = [
            sha256(b"\x01" + nodes[i] + nodes[i + 1]).digest()
            for i in range(0, len(nodes), 2)
        ]
    if nodes != [expected]:
        raise ValueError("Unexpected embedding root")
    for token, proof in proofs.items():
        (directory / f"emb-{token}.bin").write_bytes(proof)


def prepare(model, output):
    output = output.resolve()
    if output.is_relative_to(SHARED.parents[1]):
        raise ValueError("Choose an output directory outside the repository")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        directory = Path(temp)
        build_stream(model, directory)
        build_embeddings(model, directory)
        pending = []
        for source in directory.iterdir():
            target = output / source.name
            if target.is_symlink() or (
                target.exists() and not cmp(source, target, shallow=False)
            ):
                raise FileExistsError(f"Refusing to replace {source.name}")
            if not target.exists():
                pending.append((source, target))
        for source, target in pending:
            source.rename(target)
    print(f"Verified the eight-position stream and {len(TOKENS)} embedding proofs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.model, args.output)
