"""Offline reconstruction and signed replay of the four-prefix validator job."""

import argparse
import json
import mmap
from pathlib import Path
import struct

from session64 import (
    BatchAudit,
    CAPACITY,
    COMMAND,
    HERE,
    PROMPTS,
    TAG,
    reference,
    require,
    sha,
    suffix,
)
from audit import run


class Pages:
    """Random access to the signed pages even if their receipt slots are reordered."""

    def __init__(self, folder, batch):
        ids = batch.s.ids
        self.emb = [(folder / f"emb-{t}.bin").read_bytes() for t in ids]
        path = folder / f"stream-{len(ids)}.bin"
        with path.open("rb") as f:
            self.pages = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.offsets = memoryview(path.with_suffix(".idx").read_bytes()).cast("I")
        self.digest = batch.s.digest
        self.total = batch.s.total
        self.extra = len(batch.lanes) - 1
        self.norm = self.total - self.extra - 50646
        require(
            len(self.offsets) - 1 + len(ids) + self.extra == self.total, "page count"
        )
        require(self.offsets[-1] == len(self.pages), "page index")
        require(self.body(self.norm - 1)[33:36] == bytes([21, 0, 1]), "final norm page")

    def body(self, k):
        if k < len(self.emb):
            return self.emb[k]
        if self.norm <= k < self.norm + self.extra:
            return b"RMS"
        i = k - len(self.emb) - (self.extra if k >= self.norm else 0)
        return self.pages[self.offsets[i] : self.offsets[i + 1]]


class ReceiptAudit:
    def __init__(self, folder, pins):
        refs = [reference(i) for i in range(len(PROMPTS))]
        self.batch = BatchAudit(PROMPTS, [0] * len(PROMPTS), refs, 0, pins)
        self.s = Pages(folder, self.batch)
        self.next = self.s.digest
        self.transcript = bytearray(TAG + bytes([len(PROMPTS)]))
        for session, ids in enumerate(PROMPTS):
            for token in ids:
                self.transcript.extend(struct.pack("<BBI", session, 0, token))

    @property
    def i(self):
        return self.batch.i

    @property
    def ck(self):
        return self.batch.ck

    def read(self, record):
        if record == b"QUEUED":
            return False
        page = self.s.body(self.i)
        if self.s.norm <= self.i < self.s.norm + self.s.extra:
            lane = self.batch.lanes[self.i - self.s.norm + 1]
            header = bytes(32) + COMMAND.pack(28, 24, 0, 1, 0, 1, lane)
        else:
            header = page
            if self.i >= len(self.s.emb):
                require(sha(page) == self.next, "fragment digest")
                self.next = page[:32]
        self.batch.consume(header, record)
        return True

    def check_close(self, record):
        require(
            record == self.batch.close_receipt(self.transcript),
            "final session commitment",
        )

    def complete(self):
        require(self.next == bytes(32), "schedule incomplete")
        return self.batch.complete()


def prepare_job(folder, pins, window):
    ix = bytes([0, CAPACITY, window, len(PROMPTS)]) + suffix(PROMPTS)
    return ReceiptAudit(folder, pins), 66560 + CAPACITY * 28400 + window * 3840, ix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = run(
        args.run,
        args.capture,
        args.replay,
        experiment=HERE,
        version=64,
        prepare_job=prepare_job,
    )
    print(json.dumps(result, sort_keys=True))
