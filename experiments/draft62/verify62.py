"""Cross-check published comparisons using Python's standard library only.

Full numerical reproduction requires the compiled program, prepared schedules
and session62.py. The tests below audit consistency of the recorded summaries.
"""

import json
from pathlib import Path
import unittest

from repeat62 import request

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "compact61"
REFERENCE = HERE.parent / "stream60" / "evidence"


def read(path):
    return json.loads(path.read_bytes())


def result(case):
    return read(HERE / "evidence" / f"{case}.json")


# Each case lists the independent score references for its one or two passes.
REFERENCES = {
    "match": ("refnext",),
    "miss": ("ref2",),
    "stop": ("refnext",),
    "control": ("ref2",),
    "recovery": ("ref2", "refnext"),
    "phrase": ("ref8",),
    "repeat": ("refrepeat",),
}


class Results(unittest.TestCase):
    def test_recorded_scores_and_accepted_tokens(self):
        pins = read(HERE / "pins.json")
        schedules = read(BASE / "pins.json")["schedules"]
        for case, names in REFERENCES.items():
            run = result(case)
            self.assertTrue(run["complete"])
            self.assertEqual(run["program"], pins["program"])
            self.assertEqual(run["mode"], "LiteSVM")
            for row, name in zip(run["results"], names, strict=True):
                folder = (
                    HERE / "evidence" if name in ("ref8", "refrepeat") else REFERENCE
                )
                ref = read(folder / f"{name}.json")
                self.assertEqual(run["model"], pins["model"])
                self.assertEqual(ref["model"], run["model"])
                prefix, draft = row["prompt"], row["proposals"]
                n = len(prefix) + len(draft)
                self.assertEqual(ref["ids"], prefix + draft)
                self.assertTrue(prefix and n <= 8)
                self.assertEqual(row["scheduleRoot"], schedules[n - 1]["root"])
                self.assertEqual(
                    row["records"], schedules[n - 1]["records"] + n + len(draft)
                )
                self.assertEqual(row["checkpointHashes"], 449 * n)
                targets = ref["positions"][len(prefix) - 1 : n]
                self.assertEqual(row["predictionScores"], (1 + len(draft)) * 151_936)
                self.assertEqual(row["scoreSHA256"], [x["logits"] for x in targets])
                self.assertEqual(row["prefixWinners"], [x["top"] for x in targets])
                expected = []
                for i, target in enumerate(targets):
                    if expected != draft[:i]:
                        break
                    expected.append(target["top"])
                    if expected[-1] >= 151643 or expected[-1] == row["extraStop"]:
                        break
                self.assertEqual(row["outputIds"], expected)

    def test_metering_and_account_lifecycle(self):
        for case in REFERENCES:
            row = result(case)
            turns = row["results"]
            records = sum(t["records"] for t in turns)
            size = len(turns[0]["prompt"]) + len(turns[0]["proposals"])
            self.assertEqual(
                row["jobBytes"], 21504 + 28400 * size + 3840 * row["window"]
            )
            self.assertEqual(row["total"], records + row["queued"] + len(turns) + 1)
            self.assertEqual(row["fees"], (row["total"] + 1) * 5000)
            self.assertEqual(row["jobRefund"], row["deposit"])
            self.assertLessEqual(row["maxWire"], 4096)
            self.assertLessEqual(row["peak"], 1_400_000)

    def test_same_two_scores_as_sequential_decoder(self):
        baseline = read(BASE / "evidence" / "verifyfollow.json")
        match = result("match")["results"][0]
        self.assertEqual(match["prompt"], baseline["results"][0]["inputs"])
        self.assertEqual(
            match["outputIds"], [t["outputId"] for t in baseline["results"]]
        )
        self.assertEqual(
            match["scoreSHA256"], [t["scoreSHA256"] for t in baseline["results"]]
        )
        self.assertEqual(result("match")["jobBytes"], baseline["jobBytes"])
        self.assertEqual(result("match")["window"], baseline["window"])

    def test_rejection_stop_and_recovery(self):
        first, retry = result("recovery")["results"]
        self.assertEqual(first, result("miss")["results"][0])
        self.assertEqual(first["outputIds"], [2701])
        self.assertEqual(retry["prompt"], first["prompt"] + first["outputIds"])
        self.assertEqual(first["outputIds"] + retry["outputIds"], [2701, 374])
        self.assertEqual(result("stop")["results"][0]["outputIds"], [2701])
        self.assertEqual(result("control")["results"][0]["outputIds"], [4128])

    def test_repeat_proposal_reconstructed_from_prompt(self):
        run = result("repeat")["results"][0]
        self.assertEqual(request(), (run["prompt"], run["proposals"]))


if __name__ == "__main__":
    unittest.main()
