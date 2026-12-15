"""Recreate the wider program table and validate joint inputs against CORE 65."""

from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "compact61"
sys.path.insert(0, str(HERE.parent))
from chat65 import constants as narrow  # noqa: E402

digest = narrow.digest
reference = narrow.reference


def commitments():
    pins = json.loads((HERE / "pins.json").read_bytes())
    previous, _, embedding = narrow.commitments()
    for field in ("model", "rotary", "cut", "embedding", "references"):
        if pins[field] != previous[field]:
            raise ValueError(f"Changed shared input: {field}")
    schedule = pins["schedules"]
    if schedule[:8] != previous["schedules"]:
        raise ValueError("First eight schedules differ from the baseline")
    if [s["positions"] for s in schedule] != list(range(1, 25)):
        raise ValueError("Unexpected schedule order")
    links = b"".join(
        digest(s["root"]) + struct.pack("<I", s["records"]) for s in schedule
    )
    return pins, links, embedding


def build():
    pins, links, embedding = commitments()
    for number in (7, 9):
        reference(number, pins)
    rotary = subprocess.check_output(["node", str(narrow.ROTARY)])
    if len(rotary) != 64 * 128 * 4 or sha256(rotary).hexdigest() != pins["rotary"]:
        raise ValueError("Rotary digest mismatch")
    output = HERE / "generated"
    if output.is_symlink():
        raise ValueError("Expected a local directory")
    output.mkdir(exist_ok=True)
    files = {"rotary.bin": rotary, "roots.bin": links, "embedding.bin": embedding}
    with TemporaryDirectory(dir=output) as tmp:
        for name, payload in files.items():
            target = output / name
            if target.is_symlink():
                raise ValueError("Unexpected output symlink")
            staged = Path(tmp) / name
            staged.write_bytes(payload)
            if not target.exists() or target.read_bytes() != payload:
                staged.replace(target)
    print("Verified the shared dialogue inputs and wrote 24 committed schedules.")


if __name__ == "__main__":
    build()
