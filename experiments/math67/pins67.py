"""Check shared CORE 66 inputs and recreate the CORE 67 compiler constants."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wide66"))
import constants as baseline  # noqa: E402

reference = baseline.reference


def commitments():
    previous, links, embedding = baseline.commitments()
    pins = json.loads((HERE / "pins.json").read_bytes())
    if {**previous, "program": pins["program"]} != pins:
        raise ValueError("Model, reference or scheduler differs from CORE 66")
    if previous["program"] == pins["program"]:
        raise ValueError("Expected a distinct executable")
    baseline.digest(pins["program"])
    return pins, links, embedding


def build():
    pins, links, embedding = commitments()
    for number in (7, 9):
        reference(number, pins)
    table = subprocess.check_output(["node", str(baseline.narrow.ROTARY)])
    if len(table) != 64 * 128 * 4 or sha256(table).hexdigest() != pins["rotary"]:
        raise ValueError("Rotary digest mismatch")
    output = HERE / "generated"
    if output.is_symlink():
        raise ValueError("Expected a local directory")
    output.mkdir(exist_ok=True)
    files = {"rotary.bin": table, "roots.bin": links, "embedding.bin": embedding}
    with TemporaryDirectory(dir=output) as tmp:
        for name, payload in files.items():
            target = output / name
            if target.is_symlink():
                raise ValueError("Unexpected output symlink")
            staged = Path(tmp) / name
            staged.write_bytes(payload)
            if not target.exists() or target.read_bytes() != payload:
                staged.replace(target)
    print("Checked shared schedule, embedding, rotary and reference commitments.")


if __name__ == "__main__":
    build()
