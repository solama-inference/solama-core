"""Pinned WebAssembly comparison inputs shared by both replay clients."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "pins.json").read_bytes())

PREFIXES = ("Gravity is", "Bitcoin is", "The ocean", "CPU stands")
PROMPTS = [[38409, 374], [48287, 374], [785, 17951], [31615, 13352]]
ORDERS = {
    "primary": (0, 1, 2, 3),
    "reverse": (3, 2, 1, 0),
    "replace": (0, 1, 2, 0),
}


def reference(index):
    raw = (HERE / "evidence" / f"ref{index}.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != PINS["references"][str(index)]:
        raise ValueError("Reference file digest mismatch")
    ref = json.loads(raw)
    if (
        ref["model"] != PINS["model"]
        or ref["prompt"] != PREFIXES[index]
        or len(ref["turns"]) != 1
        or ref["turns"][0]["ids"] != PROMPTS[index]
        or len(ref["generated"]) != 3
        or ref["ids"] != PROMPTS[index] + ref["generated"][:2]
        or [p["token"] for p in ref["positions"]] != ref["ids"]
        or [p["top"] for p in ref["positions"][1:]] != ref["generated"]
    ):
        raise ValueError("Reference tokens or model mismatch")
    return ref
