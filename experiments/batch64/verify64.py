"""Offline consistency tests for the four-prefix batch and isolated baselines.

The tests reconstruct closing receipts and reconcile counts from summary
files. Run session64.py for signed execution and numerical validation.
"""

from hashlib import sha256
import json
import struct
import unittest

from fixtures64 import HERE, ORDERS, PINS, reference
from verify_serial import check, summarize, verify_case


def report(name):
    return json.loads((HERE / "evidence" / f"{name}.json").read_bytes())


def closing(order, refs, cursor):
    """Encode the program's final receipt from the independent reference IDs."""
    header = b"SLMA0064"
    transcript = bytearray(header + bytes([len(order)]))
    for step in range(3):
        for slot, ref in enumerate(refs):
            incoming = (
                ref["turns"][0]["ids"] if step == 0 else [ref["generated"][step - 1]]
            )
            for token in incoming:
                transcript.extend(struct.pack("<BBI", slot, int(step != 0), token))
    result = bytearray(header + struct.pack("<IB", cursor, len(refs)))
    for ref in refs:
        last = ref["positions"][-1]
        result.extend(struct.pack("<II", last["top"], last["bits"]))
    result.extend(sha256(transcript).digest())
    result.append(1)
    return result.hex()


def validate(row, name):
    """Validate the complete schedule and all pass-by-session comparisons."""
    order = ORDERS[name]
    check(row["complete"] is True and row["version"] == 64, "Incomplete run")
    check(row["mode"] == "LiteSVM" and row["order"] == list(order), "Wrong run")
    check(
        row["model"] == PINS["model"] and row["program"] == PINS["program"],
        "Digest mismatch",
    )
    check(row["controls"] == ["wrong session"], "Missing cache control")
    check(
        row["window"] == 16 and row["jobBytes"] == 66560 + 28400 * 8 + 3840 * 16,
        "Account layout",
    )
    check(
        row["jobRefund"] == row["deposit"] == (row["jobBytes"] + 128) * 6960,
        "Deposit mismatch",
    )
    check(0 < row["maxWire"] <= 4096 and 0 < row["peak"] <= 1400000, "Protocol limits")
    check(len(row["results"]) == 3, "Pass count")
    pins63 = json.loads((HERE.parent / "context63" / "pins.json").read_bytes())
    refs = [reference(i) for i in order]
    baselines = [verify_case(i, pins63) for i in order]
    previous = frames = 0
    for turn, step in enumerate(row["results"]):
        width = len(order) * (1 if turn else 2)
        schedule = PINS["schedules"][width - 1]
        check(step["positions"] == width == schedule["positions"], "Position count")
        check(step["scheduleRoot"] == schedule["root"], "Schedule root")
        restores = previous * 28
        check(step["restoredPairs"] == restores, "Cache restoration count")
        # One embedding per lane and an extra RMS frame per additional session.
        expected = schedule["records"] + width + restores + len(order) - 1
        check(step["records"] == expected, "Frame count")
        check(step["checkpointHashes"] == 449 * width, "Checkpoint count")
        check(step["predictionScores"] == 151936 * len(order), "Incomplete score count")
        check(
            len(step["outputIds"]) == len(step["scoreSHA256"]) == len(order),
            "Output count",
        )
        for i, job in enumerate(baselines):
            separate = job["results"][turn]
            target = refs[i]["positions"][turn + 1]
            check(
                step["outputIds"][i] == separate["outputId"] == target["top"],
                "Winner mismatch",
            )
            check(
                step["scoreSHA256"][i] == separate["scoreSHA256"] == target["logits"],
                "Score digest mismatch",
            )
        previous += width
        frames += expected
    check(row["terminal"] == closing(order, refs, frames), "Closing receipt mismatch")
    check(row["total"] == frames + 4, "Wrong transaction count")
    check(row["fees"] == 5000 * (row["total"] + 1), "Wrong signature fee")
    check(0 < row["wireBytes"] <= row["maxWire"] * row["total"], "Wire count")
    check(0 < row["units"] <= row["peak"] * row["total"], "Compute count")
    return row


def compare():
    isolated = summarize()
    batch = validate(report("primary"), "primary")
    return {
        field: {
            "separate": isolated[field],
            "together": batch[actual],
            "reductionPct": round(100 * (1 - batch[actual] / isolated[field]), 4),
        }
        for field, actual in (
            ("transactions", "total"),
            ("wireBytes", "wireBytes"),
            ("computeUnits", "units"),
            ("testFeesLamports", "fees"),
        )
    }


class SummaryTests(unittest.TestCase):
    def test_primary_totals(self):
        totals = compare()
        for field, separate, together in (
            ("transactions", 3_186_160, 814_117),
            ("wireBytes", 12_606_648_392, 3_157_178_943),
            ("computeUnits", 163_214_467_510, 157_461_565_851),
            ("testFeesLamports", 15_930_820_000, 4_070_590_000),
        ):
            with self.subTest(metric=field):
                self.assertEqual(totals[field]["separate"], separate)
                self.assertEqual(totals[field]["together"], together)

    def test_reverse_order(self):
        row = validate(report("reverse"), "reverse")
        for control, original in zip(
            row["results"], report("primary")["results"], strict=True
        ):
            self.assertEqual(control["scoreSHA256"], original["scoreSHA256"][::-1])

    def test_replace_fourth_only(self):
        row = validate(report("replace"), "replace")
        for control, original in zip(
            row["results"], report("primary")["results"], strict=True
        ):
            scores = original["scoreSHA256"]
            self.assertEqual(control["scoreSHA256"], scores[:3] + [scores[0]])

    def test_equal_winner_cannot_mask_swapped_scores(self):
        row = report("primary")
        step = row["results"][0]
        self.assertEqual(step["outputIds"][0], step["outputIds"][1])
        pair = step["scoreSHA256"][:2]
        self.assertNotEqual(*pair)
        step["scoreSHA256"][:2] = reversed(pair)
        with self.assertRaisesRegex(ValueError, "Score digest"):
            validate(row, "primary")

    def test_missing_restores(self):
        row = report("primary")
        row["results"][2]["restoredPairs"] -= 1
        with self.assertRaisesRegex(ValueError, "Cache restoration"):
            validate(row, "primary")

    def test_wrong_closing_receipt(self):
        row = report("primary")
        row["terminal"] = report("reverse")["terminal"]
        with self.assertRaisesRegex(ValueError, "Closing receipt"):
            validate(row, "primary")

    def test_wrong_refund(self):
        row = report("primary")
        row["jobRefund"] -= 1
        with self.assertRaisesRegex(ValueError, "Deposit mismatch"):
            validate(row, "primary")


if __name__ == "__main__":
    unittest.main()
