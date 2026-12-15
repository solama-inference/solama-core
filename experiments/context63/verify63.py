"""Check recorded numerical commitments and accounting without a model or VM."""

from hashlib import sha256
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent
PINS = json.loads((ROOT / "pins.json").read_bytes())


def fixture(name):
    return json.loads((ROOT / "evidence" / f"{name}.json").read_bytes())


def reference(case):
    name = "reference" if case == "conversation" else f"{case}-reference"
    raw = (ROOT / "evidence" / f"{name}.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != PINS["references"][case]:
        raise ValueError("Reference digest mismatch")
    return json.loads(raw)


def validate(test, case):
    run, ref = fixture(case), reference(case)
    test.assertTrue(run["complete"])
    test.assertEqual(run["mode"], "LiteSVM")
    test.assertEqual(run["model"], ref["model"])
    test.assertEqual(run["model"], PINS["model"])
    test.assertEqual(run["program"], PINS["program"])
    test.assertEqual(run["controls"], ["changed byte", "wrong position", "wrong layer"])
    test.assertEqual(len(run["results"]), 2)
    prior, winner, restores, split, cursor = [], None, 0, 0, 0
    for i, turn in enumerate(run["results"]):
        ids = turn["inputs"]
        new = turn["additionalUserIds"]
        test.assertEqual(ids, new if i == 0 else [winner] + new)
        n, previous = len(ids), len(prior)
        test.assertTrue(1 <= n <= run["capacity"] <= 8 and n + previous <= 16)
        prior.extend(ids)
        test.assertEqual(prior, ref["ids"][:len(prior)])
        winner = turn["outputId"]
        prediction = ref["positions"][len(prior) - 1]
        test.assertEqual(winner, prediction["top"])
        test.assertEqual(turn["scoreSHA256"], prediction["logits"])
        test.assertEqual(turn["predictionScores"], 151936)
        test.assertEqual(turn["context"], len(prior))
        test.assertEqual(turn["committedKV"], 28 * len(prior))
        test.assertEqual(turn["checkpointHashes"], 449 * n)
        schedule = PINS["schedules"][n - 1]
        test.assertEqual(turn["scheduleRoot"], schedule["root"])
        extra = 168 * max(0, len(prior) - max(previous, 10))
        split += extra
        restores += previous * 28
        test.assertEqual(turn["records"], n + schedule["records"] + previous * 28 + extra)
        cursor += turn["records"]
    test.assertEqual(run["restoreCount"], restores)
    test.assertEqual(run["splitCount"], split)
    test.assertEqual(run["context"], ref["ids"])
    test.assertEqual(run["total"], cursor + 3)
    test.assertEqual(run["fees"], 5000 * (run["total"] + 1))
    test.assertEqual(run["deposit"], run["jobRefund"])
    test.assertEqual(run["jobBytes"], 66560 + 28400 * run["capacity"] + 3840 * run["window"])
    test.assertLessEqual(run["maxWire"], 4096)
    test.assertLessEqual(run["maxAttention"], run["peak"])
    test.assertLessEqual(run["peak"], 1400000)


class Results(unittest.TestCase):
    def test_default_conversation(self):
        validate(self, "conversation")

    def test_first_pass_agrees_with_compact_decoder(self):
        compact = ROOT.parent / "compact61/evidence/verify7.json"
        baseline = json.loads(compact.read_bytes())["results"][0]
        first = fixture("conversation")["results"][0]
        for name in ("inputs", "records", "scheduleRoot", "scoreSHA256", "outputId"):
            self.assertEqual(first[name], baseline[name])

    def test_country_reference_prefixes(self):
        france, japan = reference("france"), reference("japan")
        self.assertEqual(france["ids"][:4], japan["ids"][:4])
        self.assertNotEqual(france["ids"][4], japan["ids"][4])
        for ref in (france, japan):
            self.assertEqual(ref["positions"][4]["top"], 374)
            self.assertEqual(ref["ids"][5:], [374])
        self.assertEqual(france["positions"][5]["word"], " Paris")
        self.assertEqual(japan["positions"][5]["word"], " Tokyo")

    def test_recorded_country_controls(self):
        for country in ("france", "japan"):
            validate(self, country)
            run = fixture(country)
            first, second = run["results"]
            self.assertEqual(first["outputId"], 374)
            self.assertEqual(second["additionalUserIds"], [])
            self.assertEqual(second["inputs"], [374])
            self.assertEqual(run["restoreCount"], 140)
            self.assertEqual(run["splitCount"], 0)
        france = fixture("france")["results"][1]
        japan = fixture("japan")["results"][1]
        self.assertEqual((france["outputId"], japan["outputId"]), (12095, 26194))
        self.assertNotEqual(france["scoreSHA256"], japan["scoreSHA256"])


if __name__ == "__main__":
    unittest.main()
