"""Verify both recorded ChatML transcripts using only the Python standard library."""

from hashlib import sha256
import json
import struct
import unittest

from constants import HERE, commitments, digest, reference

PINS, _, _ = commitments()
END = 151645
ANSWER = {7: 22, 9: 24}
# Binary32 score bits of the final end-of-turn winner in the WASM reference.
FINAL_BITS = {7: 1102076795, 9: 1101974256}
SUMMARY_DIGESTS = {
    7: "3bd34d1100f8b6ec37f4d955574e034c1a3974da61362c3babee4c6b49c983d0",
    9: "dd6909274c257ddd8ada7cc76772da4508ac5d493adbe88d593822316aac0d9f",
}
# Boundaries are independently specified for these two fixed fixtures.
LANES = (8, 8, 1, 1, 8, 8, 3, 1)
PREFILLS = {0, 1, 4, 5}
EXTRAS = [0] * 10 + [1] * 6 + [7] * 16 + [11] * 16 + [15] * 16


def recorded(number):
    raw = (
        (HERE / "evidence" / f"chat{number}.json").read_bytes().replace(b"\r\n", b"\n")
    )
    if sha256(raw).hexdigest() != SUMMARY_DIGESTS[number]:
        raise ValueError("Published summary digest mismatch")
    return json.loads(raw)


def terminal(number, ids, cursor):
    values = struct.pack("<8sIII", b"SLMA0065", END, FINAL_BITS[number], cursor)
    committed = struct.pack(f"<{len(ids)}I", *ids)
    return (values + sha256(committed).digest() + b"\x01").hex()


def expected(ref):
    """Use only the sequential reference and the published schedule lengths."""
    history = []
    pending = []
    for index, n in enumerate(LANES):
        turn = index // 4
        prefill = index in PREFILLS
        previous = len(history)
        inputs = ref["ids"][previous : previous + n]
        history.extend(inputs)
        schedule = PINS["schedules"][n - 1]
        restore = 28 * previous
        extra = 168 * sum(EXTRAS[previous : previous + n])
        output = None if prefill else ref["positions"][len(history) - 1]
        row = dict(
            inputs=inputs,
            supplied=inputs[len(pending) :],
            prefill=prefill,
            turn=turn,
            context=len(history),
            outputId=output["top"] if output else None,
            checkpointHashes=449 * n,
            predictionScores=151936 if output else 0,
            records=n + schedule["records"] + restore + extra - 50648 * prefill,
            scheduleRoot=schedule["root"],
            restores=restore,
            extraAttentionFrames=extra,
        )
        if output:
            row["scoreSHA256"] = output["logits"]
        yield row
        pending = [output["top"]] if output else []


class References(unittest.TestCase):
    def test_input_difference_and_identical_followup(self):
        a, b = [reference(n, PINS) for n in (7, 9)]
        self.assertEqual(a["prompt"][:7], b["prompt"][:7])
        self.assertEqual((a["prompt"][7], b["prompt"][7]), (22, 24))
        self.assertEqual(a["prompt"][8:], b["prompt"][8:])
        self.assertEqual(a["turns"][1]["suffix"], b["turns"][1]["suffix"])
        self.assertEqual(a["positions"][:7], b["positions"][:7])
        self.assertNotEqual(a["positions"][36]["logits"], b["positions"][36]["logits"])

    def test_chatml_prefixes_and_winner_feedback(self):
        for number, answer in ANSWER.items():
            ref = reference(number, PINS)
            self.assertEqual([p["token"] for p in ref["positions"]], ref["ids"])
            self.assertEqual(len(ref["ids"]), 38)
            self.assertEqual(ref["generated"], [3925, END, answer, END])
            rows = list(expected(ref))
            winner = []
            for row in rows:
                self.assertEqual(row["inputs"], winner + row["supplied"])
                winner = [] if row["prefill"] else [row["outputId"]]
            self.assertEqual(winner, [END])
            self.assertEqual(len(ref["turns"]), 2)
            for i, turn in enumerate(ref["turns"]):
                group = rows[4 * i : 4 * (i + 1)]
                supplied = [t for row in group for t in row["supplied"]]
                replies = [row["outputId"] for row in group if not row["prefill"]]
                self.assertEqual(supplied, turn["suffix"])
                self.assertEqual(replies, turn["generated"])
                self.assertEqual(turn["text"], ("OK", str(number))[i])
                self.assertTrue(turn["stopped"])
            for row in ref["positions"]:
                self.assertEqual(len(row["layers"]), 28)
                self.assertTrue(all(len(layer) == 21 for layer in row["layers"]))
                for layer in row["layers"]:
                    for checkpoint in layer:
                        digest(checkpoint)
                digest(row["logits"])

    def test_schedule_totals(self):
        rows = list(expected(reference(7, PINS)))
        self.assertEqual(sum(row["records"] for row in rows), 1_995_470)
        self.assertEqual(sum(row["checkpointHashes"] for row in rows), 17_062)
        self.assertEqual(sum(row["predictionScores"] for row in rows), 607_744)
        self.assertEqual(sum(row["restores"] for row in rows), 4_368)
        self.assertEqual(sum(row["extraAttentionFrames"] for row in rows), 30_912)
        self.assertEqual(50648 * len(PREFILLS), 202_592)


class SignedSummaries(unittest.TestCase):
    def validate(self, number):
        run, ref = recorded(number), reference(number, PINS)
        self.assertIs(run["complete"], True)
        self.assertEqual(
            (run["version"], run["mode"], run["number"]), (65, "LiteSVM", number)
        )
        self.assertEqual(run["model"], PINS["model"])
        self.assertEqual(run["program"], PINS["program"])
        self.assertEqual((run["capacity"], run["window"]), (8, 16))
        self.assertEqual(run["generated"], [turn["generated"] for turn in ref["turns"]])
        rows = list(expected(ref))
        self.assertEqual(run["passes"], rows)
        cursor = sum(row["records"] for row in rows)
        self.assertEqual(run["terminal"], terminal(number, ref["ids"], cursor))
        self.assertEqual(run["total"], cursor + len(rows) + 1)
        self.assertEqual(run["fees"], 5000 * (run["total"] + 1))
        self.assertEqual(run["jobBytes"], 207872 + 8 * 28400 + 16 * 3840)
        self.assertEqual(run["deposit"], 3_456_614_400)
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


if __name__ == "__main__":
    unittest.main()
