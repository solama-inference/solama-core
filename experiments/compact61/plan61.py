"""Stream CORE 61 bodies in feed-forward block order without embedding proofs.

Each layer needs one 256-row gate/up pair per lane at a time. Consume these
activations immediately, then accumulate that column block into all output
rows before advancing. No second full-sized copy of the model is needed.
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
BLOCK = 256
D, F = layout.D, layout.F
COLUMNS = F // BLOCK


def _contiguous(layer, stage, unit, data, base, items, stride, start=0):
    """Pack consecutive bytes, quantization blocks or projection rows."""
    width = PAYLOAD // stride
    for i in range(0, items, width):
        count = min(width, items - i)
        offset = base + i * stride
        final = i + count == items
        yield HEADER.pack(layer, stage, unit, final, start + i, count, 0) + data[offset:offset + count * stride]


def _feed_forward(model, tensors, layer, positions):
    gate_up = []
    for name in ("gate", "up"):
        shape, kind, offset = tensors[f"blk.{layer}.ffn_{name}.weight"]
        layout.require(shape == (D, F) and kind == 12, "expected Q4_K input weights")
        gate_up.append(offset)
    shape, kind, down = tensors[f"blk.{layer}.ffn_down.weight"]
    layout.require(shape == (F, D) and kind in (12, 14), "unexpected output weights")
    unit = 144 if kind == 12 else 210
    width = PAYLOAD // unit
    column_stride = COLUMNS * unit
    group = BLOCK * (D // BLOCK)

    for b in range(COLUMNS):
        first = b * group
        for stage, base in enumerate(gate_up, 15):
            yield from _contiguous(layer, stage, 144, model, base + first * 144,
                                   group, 144, first)
        for lane in range(positions):
            yield HEADER.pack(layer, 17, 0, 1, b, BLOCK, lane)
        # GGUF stores output rows contiguously. Gather just column b.
        for row in range(0, D, width):
            count = min(width, D - row)
            final = b == COLUMNS - 1 and row + count == D
            header = HEADER.pack(layer, 19, unit, final, b * D + row, count, 0)
            start = down + row * column_stride + b * unit
            stop = start + count * column_stride
            yield header + b"".join(model[a:a + unit] for a in range(start, stop, column_stride))


def _schedule(model, positions):
    tensors = layout.tensor_index(model)
    pages = layout.pages(model, tensors)
    for (layer, stage), parts in groupby(pages, key=lambda page: page[0][:2]):
        if 15 <= stage <= 19:
            if stage == 15:
                yield from _feed_forward(model, tensors, layer, positions)
            continue
        batch = list(parts)
        if stage in (0, 21):
            layout.require(len(batch) == 1, "unexpected parameter split")
            _, span = batch[0]
            data, base, size = (span, 0, len(span)) if stage == 0 else (model, *span)
            layout.require(size == (20480 if stage == 0 else D * 4), "unexpected boundary")
            yield from _contiguous(layer, stage, 0, data, base, size, 1)
        elif stage in (3, 4, 5, 11, 22):
            unit = batch[0][0][2]
            base = batch[0][1][0]
            size = 0
            for header, (offset, length) in batch:
                layout.require(header[2] == unit and offset == base + size, "noncontiguous matrix")
                size += length
            stride = unit * (D // BLOCK) if stage == 22 else unit
            layout.require(unit in (144, 210) and size % stride == 0, "invalid matrix shape")
            if stage == 22:
                layout.require(unit == 210 and size == layout.VOCAB * stride, "projection shape")
            yield from _contiguous(layer, stage, unit, model, base, size // stride, stride)
        else:
            for lane in range(positions):
                for header, span in batch:
                    layout.require(span == b"", "unexpected scalar payload")
                    yield header[:10] + lane.to_bytes(2, "little")


def records(model_path: str | Path, positions: int) -> Iterator[bytes]:
    """Yield headers and payloads only, in execution order for 1 to 8 positions."""
    layout.require(type(positions) is int and 1 <= positions <= 8, "expected 1 to 8 positions")
    with Path(model_path).open("rb") as source:
        layout.require(source.seek(0, 2) == layout.MODEL_BYTES, "wrong GGUF size")
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as model:
            layout.require(sha256(model).hexdigest() == layout.MODEL_HASH, "wrong GGUF hash")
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
    print(f"{args.positions} positions, {count:,} bodies, {size:,} bytes, {largest:,} largest")
