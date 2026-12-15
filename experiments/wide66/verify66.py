"""Compare the four-pass dialogue with independent traces and the eight-pass run."""

from hashlib import sha256
import json
import struct
import unittest

from constants import HERE, commitments, digest, narrow, reference

PINS, _, _ = commitments()
END = 151645
WIDTHS = (17, 1, 19, 1)
# Additional instructions for each of six head pairs per layer.
EXTRAS = [0] * 10 + [1] * 6 + [7] * 16 + [11] * 16 + [15] * 16
# Final end-marker logit bits recorded in the sequential WebAssembly reference.
FINAL_BITS = {7: 1102076795, 9: 1101974256}


def expected(ref):
    """Derive every pass from the token transcript and pinned frame counts."""
    prior = 0
    winner = []
    for index, n in enumerate(WIDTHS):
        turn = index // 2
        supplied = ref["turns"][turn]["suffix"] if index % 2 == 0 else []
        ids = winner + supplied
        if len(ids) != n or ref["ids"][prior : prior + n] != ids:
            raise ValueError("User or model token lost at pass boundary")
        schedule = PINS["schedules"][n - 1]
        position = ref["positions"][prior + n - 1]
        restored = 28 * prior
        extra = 168 * sum(EXTRAS[prior : prior + n])
        yield dict(
            turn=turn,
            inputs=ids,
            supplied=supplied,
            outputId=position["top"],
            context=prior + n,
            prefill=False,
            checkpointHashes=449 * n,
            predictionScores=151936,
            scoreSHA256=position["logits"],
            scheduleRoot=schedule["root"],
            restores=restored,
            extraAttentionFrames=extra,
            records=n + schedule["records"] + restored + extra,
        )
        winner = [position["top"]]
        prior += n


def terminal(number, ids, cursor):
    result = struct.pack("<8sIII", b"SLMA0066", END, FINAL_BITS[number], cursor)
    transcript = struct.pack(f"<{len(ids)}I", *ids)
    return (result + sha256(transcript).digest() + b"\x01").hex()


def recorded(number, root=HERE):
    return json.loads((root / "evidence" / f"chat{number}.json").read_bytes())


class References(unittest.TestCase):
    def test_shared_question_distinct_history(self):
        a, b = [reference(n, PINS) for n in (7, 9)]
        self.assertEqual(a["prompt"][:7], b["prompt"][:7])
        self.assertEqual((a["prompt"][7], b["prompt"][7]), (22, 24))
        self.assertEqual(a["prompt"][8:], b["prompt"][8:])
        self.assertEqual(a["turns"][1]["suffix"], b["turns"][1]["suffix"])
        self.assertEqual(a["positions"][:7], b["positions"][:7])
        self.assertNotEqual(a["positions"][36]["logits"], b["positions"][36]["logits"])

    def test_exact_feedback_and_stops(self):
        for number, token in ((7, 22), (9, 24)):
            ref = reference(number, PINS)
            self.assertEqual([p["token"] for p in ref["positions"]], ref["ids"])
            self.assertEqual(len(ref["ids"]), 38)
            self.assertEqual(len(ref["turns"]), 2)
            self.assertEqual([t["text"] for t in ref["turns"]], ["OK", str(number)])
            self.assertTrue(all(t["stopped"] for t in ref["turns"]))
            rows = list(expected(ref))
            self.assertEqual([row["inputs"][0] for row in rows[1:]], [3925, END, token])
            self.assertEqual([row["outputId"] for row in rows], [3925, END, token, END])
            self.assertEqual([row["outputId"] for row in rows], ref["generated"])
            for row in rows:
                digest(row["scoreSHA256"])

    def test_schedule_totals(self):
        rows = list(expected(reference(7, PINS)))
        self.assertEqual(
            [row["records"] for row in rows], [290037, 266641, 316919, 267873]
        )
        self.assertEqual(sum(row["records"] for row in rows), 1_141_470)
        self.assertEqual(sum(row["checkpointHashes"] for row in rows), 17_062)
        self.assertEqual(sum(row["predictionScores"] for row in rows), 607_744)
        self.assertEqual(sum(row["restores"] for row in rows), 2_016)
        self.assertEqual(sum(row["extraAttentionFrames"] for row in rows), 30_912)

    def test_missing_turn_marker_fails(self):
        ref = reference(9, PINS)
        del ref["ids"][18]
        with self.assertRaisesRegex(ValueError, "pass boundary"):
            list(expected(ref))


class SignedSummaries(unittest.TestCase):
    def validate(self, number):
        ref = reference(number, PINS)
        run = recorded(number)
        self.assertIs(run["complete"], True)
        self.assertEqual(
            (run["version"], run["mode"], run["number"]), (66, "LiteSVM", number)
        )
        self.assertEqual(run["model"], PINS["model"])
        self.assertEqual(run["program"], PINS["program"])
        self.assertEqual((run["capacity"], run["window"]), (19, 16))
        self.assertEqual(run["generated"], [turn["generated"] for turn in ref["turns"]])
        passes = list(expected(ref))
        self.assertEqual(run["passes"], passes)
        cursor = sum(row["records"] for row in passes)
        self.assertEqual(run["terminal"], terminal(number, ref["ids"], cursor))
        self.assertEqual(run["total"], cursor + len(passes) + 1)
        self.assertEqual(run["fees"], 5000 * (run["total"] + 1))
        self.assertEqual(run["jobBytes"], 207872 + 19 * 28400 + 16 * 3840)
        self.assertEqual(run["deposit"], (run["jobBytes"] + 128) * 6960)
        self.assertEqual(run["deposit"], run["jobRefund"])
        self.assertTrue(0 < run["maxWire"] <= 4096)
        self.assertTrue(0 < run["peak"] <= 1_400_000)
        self.assertTrue(run["peak"] <= run["units"] <= run["total"] * run["peak"])
        self.assertTrue(
            run["maxWire"] <= run["wireBytes"] <= run["total"] * run["maxWire"]
        )
        self.assertGreater(run["elapsed"], 0)
        digest(run["wireRoot"])

    def test_dialogue_seven(self):
        self.validate(7)

    def test_dialogue_nine(self):
        self.validate(9)

    def test_original_score_vectors_preserved(self):
        previous, _, _ = narrow.commitments()
        for number in (7, 9):
            baseline = recorded(number, narrow.HERE)
            run = recorded(number)
            self.assertEqual(baseline["program"], previous["program"])
            self.assertEqual(baseline["model"], run["model"])
            self.assertEqual(baseline["generated"], run["generated"])
            self.assertEqual(baseline["total"] - run["total"], 854_004)
            original = [r for r in baseline["passes"] if not r["prefill"]]
            for a, b in zip(original, run["passes"], strict=True):
                for field in ("outputId", "scoreSHA256", "predictionScores", "context"):
                    self.assertEqual(a[field], b[field])


if __name__ == "__main__":
    unittest.main()
