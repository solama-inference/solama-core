"""Check the three published comparisons and optionally exercise the compact program."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "stream60"
RUN = None


def read(path):
    return json.loads(path.read_bytes())


def evidence(case):
    return read(ROOT / "evidence" / f"verify{case}.json")


class PublishedResults(unittest.TestCase):
    def test_schedule_pins(self):
        pins = read(ROOT / "pins.json")
        baseline = read(SHARED / "pins.json")
        self.assertEqual(pins["embedding"], baseline["embedding"])
        self.assertEqual(pins["rotary"], baseline["rotary"])
        for i, entry in enumerate(pins["schedules"], 1):
            self.assertEqual(entry["positions"], i)
            self.assertEqual(entry["records"], 263_560 + 1_428 * i)
            self.assertEqual(len(bytes.fromhex(entry["root"])), 32)
        self.assertEqual(len(pins["schedules"]), 8)

    def test_all_score_digests_and_winners(self):
        pins = read(ROOT / "pins.json")
        for case, references in (("2", ["2"]), ("7", ["7"]), ("follow", ["1", "next"])):
            compact = evidence(case)
            baseline = read(SHARED / "evidence" / f"verify{case}.json")
            self.assertTrue(compact["complete"])
            self.assertEqual(compact["mode"], "LiteSVM")
            self.assertEqual(compact["program"], pins["program"])
            pairs = zip(compact["results"], baseline["results"], references, strict=True)
            for result, previous, reference in pairs:
                ref = read(SHARED / "evidence" / f"ref{reference}.json")
                n = len(result["inputs"])
                ref_step = ref["positions"][n - 1]
                self.assertEqual(compact["model"], ref["model"])
                self.assertEqual(result["inputs"], ref["ids"][:n])
                self.assertEqual(result["outputId"], ref_step["top"])
                self.assertEqual(result["scoreSHA256"], ref_step["logits"])
                self.assertEqual(result["predictionScores"], 151_936)
                for field in ("inputs", "outputId", "predictionScores", "scoreSHA256"):
                    self.assertEqual(result[field], previous[field])
                self.assertEqual(result["checkpointHashes"], n * (1 + 28 * 16))
                self.assertEqual(previous["checkpointHashes"], n * (1 + 28 * 20))
                schedule = pins["schedules"][n - 1]
                self.assertEqual(result["scheduleRoot"], schedule["root"])
                self.assertEqual(result["records"], n + schedule["records"])

    def test_job_account_and_transaction_totals(self):
        for case in ("2", "7", "follow"):
            row = evidence(case)
            baseline = read(SHARED / "evidence" / f"verify{case}.json")
            self.assertEqual(row["window"], baseline["window"])
            capacity = max(len(turn["inputs"]) for turn in row["results"])
            fixed = 21_504 + 3_840 * row["window"]
            self.assertEqual(row["jobBytes"], fixed + 28_400 * capacity)
            self.assertEqual(baseline["jobBytes"], fixed + 136_112 * capacity)
            # Open, close, one continuation between turns, and a drain per queued frame.
            records = sum(turn["records"] for turn in row["results"])
            self.assertEqual(row["total"], records + row["queued"] + 1 + len(row["results"]))
            self.assertEqual(row["fees"], (row["total"] + 1) * 5_000)
            self.assertEqual(row["jobRefund"], row["deposit"])
            self.assertEqual(row["deposit"], (row["jobBytes"] + 128) * 6_960)
            self.assertLessEqual(row["maxWire"], 4_096)
            self.assertLessEqual(row["peak"], 1_400_000)

    def test_continuation_carries_the_selected_id(self):
        first, second = evidence("follow")["results"]
        self.assertEqual(second["inputs"], first["inputs"] + [first["outputId"]])


class SignedProgram(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if RUN is None:
            raise unittest.SkipTest("Use --run DIR to execute the compiled program")

    def test_first_layer_in_execution_order_and_with_reordering(self):
        from session61 import execute

        for reorder in (False, True):
            with redirect_stdout(StringIO()):
                result = execute(RUN, 7, window=32, extra=0, limit=10_000, reorder=reorder)
            self.assertFalse(result["complete"])
            self.assertEqual(result["queued"], int(reorder))
            self.assertEqual(result["jobRefund"], result["deposit"])
            self.assertEqual(result["jobBytes"], 343_184)
            self.assertEqual(result["total"], 10_002 + int(reorder))
            self.assertLessEqual(result["maxWire"], 4_096)
            self.assertLessEqual(result["peak"], 1_400_000)

    def test_checkpoint_order_skips_recycled_intermediate_arrays(self):
        from session61 import Audit, PROMPTS

        audit = Audit(RUN, PROMPTS[7], RUN / "ref7")
        self.addCleanup(audit.s.source.close)
        for stage in range(15):
            value = bytes.fromhex(audit.refs["positions"][0]["layers"][0][stage])
            audit.checkpoint(0, 0 if stage else 255, stage, value)
        value = bytes.fromhex(audit.refs["positions"][0]["layers"][0][19])
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            audit.checkpoint(0, 0, 19, bytes(32))
        audit.checkpoint(0, 0, 19, value)
        with self.assertRaisesRegex(ValueError, "checkpoint order"):
            audit.checkpoint(0, 0, 19, value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Prepared 7-position schedule and build")
    args, rest = parser.parse_known_args()
    RUN = args.run
    unittest.main(argv=[__file__, *rest])
