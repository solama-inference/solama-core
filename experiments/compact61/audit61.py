"""Replay the CORE 61 private-validator capture via the shared wire verifier."""

import argparse
import json
from pathlib import Path
import sys

from session61 import Audit, POSITION_BYTES

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "stream60"))
from audit import run  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = run(
        args.folder,
        args.capture,
        args.replay,
        experiment=ROOT,
        version=61,
        decoder=Audit,
        position_bytes=POSITION_BYTES,
    )
    print(json.dumps(result, sort_keys=True))
