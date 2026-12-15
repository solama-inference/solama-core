"""Stream unsigned CORE 60 command bodies from a local V3 GGUF, without embeddings.

The caller supplies the embedding proofs and chains these bodies in reverse.
Matrix stages 3…19 address quantization blocks. The output projection uses rows.
Stages 0 and 21 address bytes. Scalar stages retain CORE 59 split coordinates.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import groupby
import mmap
from pathlib import Path
from struct import Struct

_LAYOUT = Path(__file__).resolve().parents[2] / "tools/layout.py"
_spec = spec_from_file_location("core59_layout", _LAYOUT)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load {_LAYOUT}")
layout = module_from_spec(_spec)
_spec.loader.exec_module(layout)

HEADER = Struct("<BBBBIHH")
PAYLOAD = 3780
MATRICES = {3, 4, 5, 11, 15, 16, 19}
SCALAR = {1, 2, 6, 7, 8, 9, 10, 12, 13, 14, 17, 18, 20}


def _chunks(layer, stage, unit, data, base, size, stride, width):
    """Yield page fragments using coordinates relative to the entire stage."""
    layout.require(size > 0 and size % stride == 0, "invalid stage size")
    total = size // stride
    for start in range(0, total, width):
        count = min(width, total - start)
        offset = base + start * stride
        end = offset + count * stride
        final = start + count == total
        yield HEADER.pack(layer, stage, unit, final, start, count, 0) + data[offset:end]


def _schedule(model, positions):
    tensors = layout.tensor_index(model)
    pages = layout.pages(model, tensors)
    for (layer, stage), parts in groupby(pages, key=lambda page: page[0][:2]):
        batch = list(parts)
        if stage in SCALAR:
            for lane in range(positions):
                for header, span in batch:
                    layout.require(span == b"", "unexpected scalar payload")
                    yield header[:10] + lane.to_bytes(2, "little")
        elif stage in (0, 21):
            layout.require(len(batch) == 1, "unexpected parameter split")
            _, span = batch[0]
            if stage == 0:
                data, base, size = span, 0, len(span)
                layout.require(size == 20480, "bias length")
            else:
                data = model
                base, size = span
                layout.require(size == 4 * layout.D, "final normalization length")
            yield from _chunks(layer, stage, 0, data, base, size, 1, PAYLOAD)
        elif stage in MATRICES or stage == 22:
            # Coalesce the existing row-sized spans first. This lets a packed
            # block group cross old page boundaries without copying the tensor.
            unit = batch[0][0][2]
            base = batch[0][1][0]
            size = 0
            for header, (offset, length) in batch:
                layout.require(
                    header[2] == unit and offset == base + size, "noncontiguous matrix"
                )
                size += length
            layout.require(unit in (144, 210), "unsupported quantization")
            if stage == 22:
                stride = unit * (layout.D // 256)
                layout.require(size == layout.VOCAB * stride, "projection size")
                yield from _chunks(layer, stage, unit, model, base, size, stride, 3)
            else:
                yield from _chunks(
                    layer, stage, unit, model, base, size, unit, PAYLOAD // unit
                )
        else:
            raise ValueError(f"Unknown stage {stage}")


def records(model_path: str | Path, positions: int) -> Iterator[bytes]:
    """Yield 12-byte headers plus at most 3,780 payload bytes, in execution order."""
    layout.require(
        type(positions) is int and 1 <= positions <= 8, "expected 1 to 8 positions"
    )
    with Path(model_path).open("rb") as source:
        layout.require(source.seek(0, 2) == layout.MODEL_BYTES, "wrong GGUF size")
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as model:
            layout.require(
                sha256(model).hexdigest() == layout.MODEL_HASH, "wrong GGUF hash"
            )
            yield from _schedule(model, positions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("positions", type=int, choices=range(1, 9))
    args = parser.parse_args()
    count = size = largest = 0
    for body in records(args.model, args.positions):
        count += 1
        size += len(body)
        largest = max(largest, len(body))
    print(
        f"{args.positions} positions, {count:,} bodies, {size:,} bytes, {largest:,} largest"
    )
