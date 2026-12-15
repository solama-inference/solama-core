"""Check the CORE 67 transcript summaries against CORE 66 without a model or VM."""

from hashlib import sha256
import json
import struct
import unittest

from pins67 import HERE, baseline, commitments, reference
from verify66 import FINAL_BITS, recorded as previous_job

PINS, _, _ = commitments()
PREVIOUS, _, _ = baseline.commitments()
WIDTHS = (17, 1, 19, 1)
EXTRAS = [0] * 12 + [1] * 12 + [3] * 16 + [7] * 24
END = 151645


def records(number):
    return json.loads((HERE / "evidence" / f"chat{number}.json").read_bytes())


def expected(ref):
    """Compute the four pass boundaries directly from the sequential reference."""
    prior = 0
    winner = []
    for index, n in enumerate(WIDTHS):
        turn = index // 2
        supplied = ref["turns"][turn]["suffix"] if index % 2 == 0 else []
        ids = winner + supplied
        if len(ids) != n or ref["ids"][prior : prior + n] != ids:
            raise ValueError("Incorrect user or model token at a turn boundary")
        schedule = PINS["schedules"][n - 1]
        position = ref["positions"][prior + n - 1]
        restores = 28 * prior
        extra = 168 * sum(EXTRAS[prior : prior + n])
        yield {
            "turn": turn,
            "inputs": ids,
            "supplied": supplied,
            "outputId": position["top"],
            "context": prior + n,
            "prefill": False,
            "checkpointHashes": 449 * n,
            "predictionScores": 151936,
            "scoreSHA256": position["logits"],
            "scheduleRoot": schedule["root"],
            "restores": restores,
            "extraAttentionFrames": extra,
            "records": n + schedule["records"] + restores + extra,
        }
        winner = [position["top"]]
        prior += n


def terminal(number, ids, cursor):
    result = struct.pack("<8sIII", b"SLMA0067", END, FINAL_BITS[number], cursor)
    transcript = struct.pack(f"<{len(ids)}I", *ids)
    return (result + sha256(transcript).digest() + b"\x01").hex()


def check(ok, what):
    if not ok:
        raise ValueError(what)


def validate(number, run):
    old = previous_job(number)
    ref = reference(number, PINS)
    check(
        old["complete"]
        and old["program"] == PREVIOUS["program"]
        and old["version"] == 66,
        "CORE 66 program",
    )
    check(
        run["complete"] is True
        and (run["version"], run["mode"], run["number"]) == (67, "LiteSVM", number),
        "Wrong signed run",
    )
    check(
        run["program"] == PINS["program"]
        and run["model"] == PINS["model"] == old["model"],
        "Model or program",
    )
    check((run["capacity"], run["window"]) == (19, 16), "Account capacity")
    check(
        run["generated"] == old["generated"] == [x["generated"] for x in ref["turns"]],
        "Dialogue answers",
    )
    rows = list(expected(ref))
    check(run["passes"] == rows, "Pass or score mismatch")
    for new, prior in zip(rows, old["passes"], strict=True):
        for field, value in new.items():
            if field not in ("records", "extraAttentionFrames"):
                check(prior[field] == value, f"CORE 66 differs at {field}")
        check(
            prior["records"] - new["records"]
            == prior["extraAttentionFrames"] - new["extraAttentionFrames"],
            "Non-attention frame change",
        )
    cursor = sum(x["records"] for x in rows)
    check(run["terminal"] == terminal(number, ref["ids"], cursor), "Closing receipt")
    check(run["total"] == cursor + 5, "Signed count")
    removed = old["total"] - run["total"]
    check(removed == 21840, "Saved frames")
    # A v1 continuation carries the three-byte ATT marker after its header.
    check(old["wireBytes"] - run["wireBytes"] == 224 * removed, "Wire savings")
    check(run["fees"] == 5000 * (run["total"] + 1), "Signature accounting")
    check(
        run["jobBytes"] == old["jobBytes"] == 207872 + 19 * 28400 + 16 * 3840,
        "Account size",
    )
    check(
        run["deposit"] == run["jobRefund"] == (run["jobBytes"] + 128) * 6960,
        "Refund mismatch",
    )
    check(0 < run["maxWire"] <= 4096 and 0 < run["peak"] <= 1_400_000, "VM limits")
    check(run["peak"] <= run["units"] <= run["total"] * run["peak"], "CU sum")
    check(run["elapsed"] > 0, "Elapsed time")
    baseline.digest(run["wireRoot"])
    return old


def compare_replay(number, run):
    """A fresh payer changes the signatures. Host load changes elapsed time."""
    recorded = records(number)
    validate(number, recorded)
    validate(number, run)
    check(run.keys() == recorded.keys(), "Run fields differ")
    for field in run:
        if field not in ("wireRoot", "elapsed"):
            check(run[field] == recorded[field], f"Reproduction differs at {field}")


def comparison(number):
    result = records(number)
    old = validate(number, result)
    return {
        key: {
            "core66": old[key],
            "core67": result[key],
            "reductionPct": round(100 * (1 - result[key] / old[key]), 4),
        }
        for key in ("total", "wireBytes", "fees", "units", "peak")
    }


class Inputs(unittest.TestCase):
    def test_exponential_reference_is_shared(self):
        reference_code = (HERE / "reference_exp.rs").read_text().strip()
        compiled = (HERE / "src/kernel.rs").read_text()
        self.assertEqual(compiled.count(reference_code), 1)
        former = (baseline.HERE / "src/kernel.rs").read_text()
        self.assertIn(reference_code.replace("fn slow_exp(", "fn exponential("), former)

    def test_independent_schedule(self):
        for number in (7, 9):
            rows = list(expected(reference(number, PINS)))
            self.assertEqual(
                [r["records"] for r in rows], [288693, 265633, 298775, 266529]
            )
            self.assertEqual(sum(r["records"] for r in rows), 1_119_630)
            self.assertEqual(sum(r["restores"] for r in rows), 2016)
            self.assertEqual(sum(r["checkpointHashes"] for r in rows), 17062)
            self.assertEqual(sum(r["predictionScores"] for r in rows), 607744)
            self.assertEqual(sum(r["extraAttentionFrames"] for r in rows), 9072)

    def test_attention_frame_bands(self):
        cases = json.loads((HERE / "evidence/attention.json").read_bytes())
        self.assertEqual(set(cases), {"zero", "mixed", "uniform"})
        for series in cases.values():
            self.assertEqual([len(row) for row in series], [k + 1 for k in EXTRAS])
            self.assertTrue(all(0 < cu <= 1_400_000 for row in series for cu in row))

    def test_context_change_is_one_digit(self):
        a, b = [reference(n, PINS) for n in (7, 9)]
        self.assertEqual(
            [
                i
                for i, (x, y) in enumerate(zip(a["prompt"], b["prompt"], strict=True))
                if x != y
            ],
            [7],
        )
        self.assertEqual(a["turns"][1]["suffix"], b["turns"][1]["suffix"])
        self.assertEqual(a["generated"], [3925, END, 22, END])
        self.assertEqual(b["generated"], [3925, END, 24, END])


class Captures(unittest.TestCase):
    def test_dialogue_seven(self):
        validate(7, records(7))

    def test_dialogue_nine(self):
        validate(9, records(9))

    def test_replay_checks_compute_and_allows_new_signatures(self):
        replay = records(7)
        replay["wireRoot"] = "11" * 32
        replay["elapsed"] += 2
        compare_replay(7, replay)
        replay["units"] -= 1
        with self.assertRaisesRegex(ValueError, "Reproduction differs at units"):
            compare_replay(7, replay)

    def test_same_winner_different_scores(self):
        a, b = records(7), records(9)
        self.assertEqual(a["passes"][0]["outputId"], b["passes"][0]["outputId"])
        a["passes"][0]["scoreSHA256"] = b["passes"][0]["scoreSHA256"]
        with self.assertRaisesRegex(ValueError, "Pass or score"):
            validate(7, a)

    def test_missing_refund(self):
        a = records(7)
        a["jobRefund"] -= 1
        with self.assertRaisesRegex(ValueError, "Refund"):
            validate(7, a)

    def test_earlier_program_receipt(self):
        a = records(7)
        a["terminal"] = previous_job(7)["terminal"]
        with self.assertRaisesRegex(ValueError, "Closing receipt"):
            validate(7, a)


if __name__ == "__main__":
    unittest.main()
