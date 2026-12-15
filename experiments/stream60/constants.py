"""Recreate the program's public commitments and rotary constants without weights."""

from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

HERE = Path(__file__).resolve().parent


def build():
    pins = json.loads((HERE / "pins.json").read_bytes())
    out = HERE / "generated"
    out.mkdir(exist_ok=True)
    schedule = pins["schedules"]
    if [p["positions"] for p in schedule] != list(range(1, 9)):
        raise ValueError("Unexpected schedule order")
    links = b"".join(
        bytes.fromhex(p["root"]) + struct.pack("<I", p["records"]) for p in schedule
    )
    rotary = subprocess.check_output(
        ["node", str(HERE.parents[1] / "tools/rotary.mjs")]
    )[:4096]
    if sha256(rotary).hexdigest() != pins["rotary"]:
        raise ValueError("Rotary table mismatch")
    (out / "rotary.bin").write_bytes(rotary)
    (out / "roots.bin").write_bytes(links)
    (out / "embedding.bin").write_bytes(bytes.fromhex(pins["embedding"]))


if __name__ == "__main__":
    build()
