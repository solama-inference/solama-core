"""Rebuild CORE 64 packet streams and embedding proofs from a local, pinned GGUF.

Provide a directory outside the checkout. Each schedule uses about 1 GB.
No network access or wallet is required.
"""

from __future__ import annotations

import argparse
from array import array
from filecmp import cmp
from hashlib import sha256
import mmap
from pathlib import Path
from struct import Struct
import sys
from tempfile import TemporaryDirectory

from fixtures64 import reference

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compact61"))
from plan61 import records  # noqa: E402

HERE = Path(__file__).resolve().parent
PINS = HERE / "generated"
U32 = Struct("<I")
VOCAB = 151_936
DEPTH = 18
ROW = 864
EMBED_OFFSET = 197_389_856


def fixture_tokens():
    tokens = set()
    for index in range(4):
        ref = reference(index)
        tokens.update(ref["ids"])
        tokens.update(ref["generated"])
    return sorted(tokens)


TOKENS = fixture_tokens()


def stream(model: Path, directory: Path, positions: int) -> tuple[int, bytes]:
    """Prefix each body with the digest of its successor. The last link is zero."""
    roots = (PINS / "roots.bin").read_bytes()
    if len(roots) != 8 * 36 or positions not in (1, 2, 4, 8):
        raise ValueError("Invalid schedule or commitment table")
    expected = roots[36 * (positions - 1) : 36 * positions]
    offsets = array("I", [0])
    if offsets.itemsize != 4:
        raise RuntimeError("Index generation requires a 32-bit unsigned int")

    path = directory / f"stream-{positions}.bin"
    with path.open("x+b") as dest:
        for body in records(model, positions):
            if not 12 <= len(body) <= 3792:
                raise ValueError("Unexpected command length")
            dest.write(bytes(32) + body)
            offsets.append(dest.tell())
        dest.flush()
        link = bytes(32)
        with mmap.mmap(dest.fileno(), 0) as data:
            for i in reversed(range(len(offsets) - 1)):
                start = offsets[i]
                data[start : start + 32] = link
                link = sha256(data[start : offsets[i + 1]]).digest()
    count = len(offsets) - 1
    if link + U32.pack(count) != expected:
        raise ValueError(
            "Stream root or command count differs from the committed schedule"
        )
    if sys.byteorder == "big":
        offsets.byteswap()
    path.with_suffix(".idx").write_bytes(offsets.tobytes())
    return count, link


def embeddings(model: Path, directory: Path) -> None:
    """Build the fixed 18-level tree and keep only the example openings."""
    expected = (PINS / "embedding.bin").read_bytes()
    with model.open("rb") as source:
        source.seek(EMBED_OFFSET)
        table = source.read(ROW * VOCAB)
    if len(table) != ROW * VOCAB:
        raise ValueError("Incomplete embedding table")

    def row(token):
        return table[token * ROW : (token + 1) * ROW]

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
        raise ValueError("Embedding root differs from the committed tree")
    for token, proof in proofs.items():
        (directory / f"emb-{token}.bin").write_bytes(proof)


def prepare(model: Path, output: Path, positions: int) -> None:
    output = output.resolve()
    if output.is_relative_to(HERE.parents[1]):
        raise ValueError("Choose an output directory outside the checkout")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        count, root = stream(model, staging, positions)
        embeddings(model, staging)
        # Keep verified files from earlier runs, including shared proofs.
        pending = []
        for source in staging.iterdir():
            target = output / source.name
            if (
                target.is_symlink()
                or target.exists()
                and not cmp(source, target, shallow=False)
            ):
                raise FileExistsError(f"Refusing to replace {source.name}")
            if not target.exists():
                pending.append((source, target))
        for source, target in pending:
            source.rename(target)
    print(f"Verified {count:,} commands and {len(TOKENS)} embedding proofs")
    print(f"Stream SHA-256 root  {root.hex()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local V3 GGUF file")
    parser.add_argument("output", type=Path, help="Directory outside this checkout")
    parser.add_argument(
        "--positions",
        nargs="+",
        action="extend",
        type=int,
        choices=(1, 2, 4, 8),
        help="Default includes all schedules. Serial runs use 1 and 2. Batched runs use 4 and 8.",
    )
    args = parser.parse_args()
    for positions in dict.fromkeys(args.positions or (1, 2, 4, 8)):
        prepare(args.model, args.output, positions)
