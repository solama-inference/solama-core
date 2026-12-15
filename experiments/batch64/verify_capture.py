"""Check the one-step validator record against the first step of the local batch.

No network, weight files or third-party dependencies are needed. Use audit64.py
to verify the captured signatures and execute the actual program.
"""

import unittest

from fixtures64 import PINS
from verify64 import report, validate


def compare(record):
    summary = record["summary"]
    capture = record["capture"]
    start, deploy, test, close = (
        record["events"][name] for name in ("start", "deployed", "test", "closed")
    )
    primary = report("primary")
    validate(primary, "primary")
    step = primary["results"][0]

    def check(condition, name):
        if not condition:
            raise ValueError(name)

    check(start["network"] == "loopback" and start["program_absent"], "environment")
    check(start["genesis"] == summary["genesis"], "chain")
    check(summary["complete"] and test["status"] == 0, "job")
    check(summary["modelBytesPreloaded"] == 0 and summary["version"] == 64, "model")
    check(
        deploy["sha256"]
        == deploy["dump_sha256"]
        == summary["programSHA256"]
        == PINS["program"],
        "program digest",
    )
    check(deploy["program"] == summary["program"] == start["program"], "program ID")
    check(summary["prediction"] == step, "first step")
    check(summary["checkpoints"] == step["checkpointHashes"], "checkpoints")
    check(summary["cursor"] == step["records"], "inputs")
    check(summary["drains"] == summary["queued"] >= 0, "queue")
    check(
        step["records"] + summary["drains"] + 2
        == summary["txs"]
        == summary["finalized"]
        == capture["rows"],
        "transactions",
    )
    check(summary["jobBytes"] == 66560 + 8 * 28400 + 3840 * summary["window"], "job")
    check(0 < summary["maxWire"] <= 4096 and 0 < summary["maxCU"] <= 1400000, "limits")
    check(
        (summary["txs"] + 1) * 5000
        == summary["fees"]
        == summary["start"] - summary["end"]
        == close["test_delta_lamports"],
        "balance",
    )
    check(close["programdata_closed"], "program data closure")
    check(deploy["programdata_lamports"] == close["gross_refund_lamports"], "refund")
    check(deploy["program_lamports"] == close["retained_program_lamports"], "retained")
    check(
        deploy["deploy_fee_lamports"]
        + close["close_fee_lamports"]
        + close["retained_program_lamports"]
        == close["net_deploy_close_cost_lamports"],
        "deployment cost",
    )


class ValidatorRecord(unittest.TestCase):
    def test_first_step_and_accounting(self):
        compare(report("agave"))

    def test_same_winning_token_different_scores(self):
        row = report("agave")
        scores = row["summary"]["prediction"]["scoreSHA256"]
        scores[0], scores[1] = scores[1], scores[0]
        with self.assertRaisesRegex(ValueError, "first step"):
            compare(row)

    def test_incomplete_finalization(self):
        row = report("agave")
        row["summary"]["finalized"] -= 1
        with self.assertRaisesRegex(ValueError, "transactions"):
            compare(row)

    def test_short_refund(self):
        row = report("agave")
        row["events"]["closed"]["gross_refund_lamports"] -= 1
        with self.assertRaisesRegex(ValueError, "refund"):
            compare(row)


if __name__ == "__main__":
    unittest.main()
