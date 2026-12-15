"""Build the exact V3 page commitments using a local, hash-pinned GGUF v3 file.

Model tensors never enter the program binary. Read-only accounts contain the
tensor pages. The compiled roots constrain which page can be consumed next.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import mmap
from pathlib import Path
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MODEL_HASH = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
MODEL_BYTES = 1_117_320_736
VOCAB = 151_936
D, F = 1536, 8960
PAGE_LIMIT = 147_288
EMBED_HASH = "07c035c82e1d62813dda5e159c514ae3efdfb9f1ab3ab9d834751da2ff3ede8c"
PAGE_ROOT = "1bd2fafac4feded1c7a232d1426b18f01ab183c77c491b93f06aa3861c9551c4"
ROTARY_HASH = "144f30216279e9be2dd0f406c68cead86fdbe8bba34cd758531cf78f4cafe7fe"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def tensor_index(model):
    """Read only tensor descriptors from the already authenticated file."""
    model.seek(0)

    def integer(fmt="Q"):
        return struct.unpack("<" + fmt, model.read(struct.calcsize("<" + fmt)))[0]

    def string():
        return model.read(integer()).decode("utf-8")

    def skip(kind):
        if kind == 8:
            model.seek(integer(), 1)
        elif kind == 9:
            subtype, count = integer("I"), integer()
            for _ in range(count):
                skip(subtype)
        else:
            model.seek((1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)[kind], 1)

    require(model.read(4) == b"GGUF" and integer("I") == 3, "GGUF v3 required")
    count, metadata = integer(), integer()
    alignment = 32
    for _ in range(metadata):
        key, kind = string(), integer("I")
        if key == "general.alignment":
            require(kind == 4, "alignment type")
            alignment = integer("I")
        else:
            skip(kind)
    entries = {}
    for _ in range(count):
        name = string()
        dims = tuple(integer() for _ in range(integer("I")))
        entries[name] = (dims, integer("I"), integer())
    base = (model.tell() + alignment - 1) // alignment * alignment
    return {k: (shape, kind, base + offset) for k, (shape, kind, offset) in entries.items()}


def pages(model, tensors):
    """Return ordered stage descriptors. One page fits one decoder call.

    Values in the final tuple are either a small bias buffer or a (start,
    length) pair in the mapped model. Avoid making a second copy of V3.
    """
    desc = []

    def add(layer, stage, start, count, unit=0, payload=b"", last=True):
        header = struct.pack("<BBBBIHH", layer, stage, unit, last, start, count, 0)
        desc.append((header, payload))

    def split(layer, stage, rows, width):
        for j in range(0, rows, width):
            add(layer, stage, j, min(width, rows - j), last=j + width >= rows)

    def matrix(layer, stage, key, rows, width):
        shape, kind, offset = tensors[key]
        require(shape == (width, rows) and kind in (12, 14), key)
        unit = 144 if kind == 12 else 210
        row = unit * (width // 256)
        # Batch sizes were selected by measuring the compiled sBPF kernel.
        stride = 104 if kind == 12 else 76
        if stage == 19:
            stride = 18 if kind == 12 else 14
        elif stage == 22:
            stride = 116
        for j in range(0, rows, stride):
            n = min(stride, rows - j)
            add(layer, stage, j, n, unit, (offset + row*j, row*n), j+n == rows)

    for layer in range(28):
        prefix = f"blk.{layer}."
        bias = bytearray()
        for key, size in (("attn_norm.weight", D), ("ffn_norm.weight", D),
                          ("attn_q.bias", D), ("attn_k.bias", 256), ("attn_v.bias", 256)):
            shape, kind, start = tensors[prefix + key]
            require(shape == (size,) and kind == 0, key)
            bias.extend(model[start:start + 4*size])
        add(layer, 0, 0, 0, payload=bytes(bias))
        add(layer, 1, 0, D)
        add(layer, 2, 0, 6)
        for stage, name, size in ((3, "q", D), (4, "k", 256), (5, "v", 256)):
            matrix(layer, stage, prefix + f"attn_{name}.weight", size, D)
        add(layer, 6, 0, 12)
        add(layer, 7, 0, 2)
        add(layer, 8, 0, 256)
        split(layer, 9, 12, 2)
        add(layer, 10, 0, 6)
        matrix(layer, 11, prefix + "attn_output.weight", D, D)
        add(layer, 12, 0, D)
        add(layer, 13, 0, D)
        add(layer, 14, 0, 6)
        matrix(layer, 15, prefix + "ffn_gate.weight", F, D)
        matrix(layer, 16, prefix + "ffn_up.weight", F, D)
        split(layer, 17, F, 240)
        split(layer, 18, 35, 18)
        matrix(layer, 19, prefix + "ffn_down.weight", D, F)
        add(layer, 20, 0, D)
    add(28, 21, 0, D, payload=(tensors["output_norm.weight"][2], 4*D))
    matrix(28, 22, "output.weight", VOCAB, D)
    return desc


def build(model, materialize):
    require(len(model) == MODEL_BYTES and sha256(model).hexdigest() == MODEL_HASH,
            "Expected the pinned Qwen2.5 1.5B Q4_K_M GGUF")
    tensors = tensor_index(model)
    shape, kind, start = tensors["token_embd.weight"]
    require((shape, kind, start) == ((D, VOCAB), 12, 197389856), "embedding tensor")
    embed = [model[start + i*864:start + (i+128)*864] for i in range(0, VOCAB, 128)]
    table = b"".join(sha256(b).digest() for b in embed)
    require(sha256(table).hexdigest() == EMBED_HASH, "embedding commitments")
    desc = pages(model, tensors)
    link = bytes(32)
    batch = []
    for header, span in reversed(desc):
        if isinstance(span, tuple):
            start, size = span
            payload = model[start:start+size]
        else:
            payload = span
        page = link + header + payload
        require(len(page) <= PAGE_LIMIT, "oversize page")
        link = sha256(page).digest()
        if materialize:
            batch.append(page)
    require(link.hex() == PAGE_ROOT and len(desc) == 11545, "schedule commitment")
    if not materialize:
        return table, link, len(desc)
    groups, buf, ops = [], bytearray(), []
    for step, page in enumerate(reversed(batch), 1):
        layer, stage = page[32:34]
        # Prefill ends before the final norm. Start a fresh account here.
        if buf and (len(buf) + len(page) + 4 > 524288 or len(ops) == 96 or
                    (layer, stage) == (28, 21)):
            groups.append((bytes(buf), ops))
            buf, ops = bytearray(), []
        buf.extend(struct.pack("<I", len(page)))
        buf.extend(page)
        ops.append((step, layer, stage))
    groups.append((bytes(buf), ops))
    return embed, groups


def prepare(model_path, *, materialize=True):
    with Path(model_path).open("rb") as stream:
        require(stream.seek(0, 2) == MODEL_BYTES, "Incorrect GGUF size")
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as model:
            return build(model, materialize)


def generate(path):
    table, root, count = prepare(path, materialize=False)
    rotary = subprocess.check_output(["node", str(ROOT / "tools/rotary.mjs")])
    require(sha256(rotary).hexdigest() == ROTARY_HASH, "rotary table")
    dest = ROOT / "program/generated"
    dest.mkdir(exist_ok=True)
    (dest / "rotary.bin").write_bytes(rotary)
    (dest / "embeddings.bin").write_bytes(table)
    # The first field is the original embedding tree commitment. Execution
    # authenticates each 128-row span directly against the full table above.
    legacy = bytes.fromhex("8bf50006244e4202e229995d5b3504d1da252ae31e5285e7ed09e3ca60f5a4b4")
    (dest / "roots.bin").write_bytes(legacy + root)
    (dest / "config.rs").write_text(f"const FINAL_PAGE: u32 = {count};\n")
    print(f"{count:,} pages verified. First page SHA-256 {root.hex()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to the pinned local GGUF")
    generate(parser.parse_args().model)
