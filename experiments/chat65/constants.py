"""Generate CORE 65 commitments and all 64 rotary positions from public inputs."""

from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "compact61"
ROTARY = HERE.parents[1] / "tools" / "rotary.mjs"


def digest(value):
    raw = bytes.fromhex(value)
    if len(raw) != 32 or raw.hex() != value:
        raise ValueError("Expected a 32-byte lowercase hex digest")
    return raw


def commitments():
    pins = json.loads((HERE / "pins.json").read_bytes())
    shared = json.loads((SHARED / "pins.json").read_bytes())
    for key in ("schedules", "embedding"):
        if pins[key] != shared[key]:
            raise ValueError(f"{key} differs from CORE 61")
    schedule = pins["schedules"]
    if [item["positions"] for item in schedule] != list(range(1, 9)):
        raise ValueError("Unexpected schedule order")
    links = b"".join(
        digest(item["root"]) + struct.pack("<I", item["records"]) for item in schedule
    )
    return pins, links, digest(pins["embedding"])


def reference(number, pins):
    if number not in (7, 9):
        raise ValueError("Unknown dialogue")
    raw = (HERE / "evidence" / f"dialog{number}.json").read_bytes()
    raw = raw.replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != pins["references"][str(number)]:
        raise ValueError("Reference digest mismatch")
    ref = json.loads(raw)
    if ref["model"] != pins["model"]:
        raise ValueError("Reference model mismatch")
    return ref


def build():
    pins, links, embedding = commitments()
    table = subprocess.check_output(["node", str(ROTARY)])
    if len(table) != 64 * 128 * 4 or sha256(table).hexdigest() != pins["rotary"]:
        raise ValueError("Rotary table mismatch")
    files = {"rotary.bin": table, "roots.bin": links, "embedding.bin": embedding}
    out = HERE / "generated"
    if out.is_symlink():
        raise ValueError("Expected a local generated directory")
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        for name, content in files.items():
            path = Path(tmp) / name
            path.write_bytes(content)
            destination = out / name
            if destination.is_symlink():
                raise ValueError(f"Refusing to follow {name}")
            if not destination.exists() or destination.read_bytes() != content:
                path.replace(destination)
    print("Verified 64 rotary positions, 8 schedules and the embedding root")


if __name__ == "__main__":
    build()
