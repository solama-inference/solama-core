"""Cross-check CORE 63's four recorded jobs without loading a VM or model."""

import json
from fixtures64 import HERE, PREFIXES as PROMPTS, reference as pinned_reference


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(case, name):
    return json.loads((HERE / "evidence" / f"{name}{case}.json").read_bytes())


def verify_case(case, pins):
    report = read(case, "serial")
    reference = pinned_reference(case)
    check(report["complete"] and report["version"] == 63, "Incomplete baseline")
    check(report["mode"] == "LiteSVM" and report["case"] == case, "Wrong run")
    check(report["prompt"] == reference["prompt"] == PROMPTS[case], "Prompt mismatch")
    check(report["model"] == reference["model"] == pins["model"], "Model mismatch")
    check(report["program"] == pins["program"], "Program digest mismatch")
    check(
        len(report["results"]) == len(reference["generated"]) == 3, "Prediction count"
    )
    check(len(reference["turns"]) == 1, "Unexpected reference continuation")
    prompt = reference["turns"][0]["ids"]
    check(len(prompt) == 2, "Input length")
    context, outputs = [], []
    frames = restores = 0
    for index, step in enumerate(report["results"]):
        current = [outputs[-1]] if index else prompt
        check(
            step["additionalUserIds"] == ([] if index else prompt), "Extra input tokens"
        )
        check(step["inputs"] == current, "Prior prediction mismatch")
        previous = len(context)
        context.extend(current)
        check(context == reference["ids"][: len(context)], "Incorrect prefix")
        check(step["context"] == len(context), "Context size")
        check(step["committedKV"] == 28 * len(context), "K/V commitment count")
        n = len(current)
        schedule = pins["schedules"][n - 1]
        check(step["scheduleRoot"] == schedule["root"], "Schedule mismatch")
        check(step["records"] == n + schedule["records"] + 28 * previous, "Frame count")
        frames += step["records"]
        restores += 28 * previous
        target = reference["positions"][len(context) - 1]
        check(step["checkpointHashes"] == 449 * n, "Checkpoint count")
        check(step["predictionScores"] == 151_936, "Incomplete score count")
        check(step["scoreSHA256"] == target["logits"], "Score digest mismatch")
        check(step["outputId"] == target["top"], "Greedy winner mismatch")
        outputs.append(step["outputId"])

    check(report["context"] == context == reference["ids"], "Incorrect consumed tokens")
    check(outputs == reference["generated"], "Incorrect continuation")
    check(report["restoreCount"] == restores, "Wrong number of restored pairs")
    check(
        report["capacity"] == 8 and report["window"] == 16, "Unexpected account layout"
    )
    check(report["jobBytes"] == 66_560 + 28_400 * 8 + 3_840 * 16, "Wrong account size")
    check(
        report["deposit"] == (report["jobBytes"] + 128) * 6_960, "Local rent mismatch"
    )
    check(report["jobRefund"] == report["deposit"], "Missing close refund")
    check(report["total"] == frames + 4, "Wrong job transaction count")
    check(report["fees"] == 5_000 * (report["total"] + 1), "Signature fee mismatch")
    check(0 < report["peak"] <= 1_400_000, "Compute ceiling")
    check(0 < report["maxWire"] <= 4_096, "Wire size")
    return report


def summarize():
    pins = json.loads((HERE.parent / "context63/pins.json").read_bytes())
    runs = [verify_case(i, pins) for i in range(len(PROMPTS))]
    steps = [step for run in runs for step in run["results"]]
    return {
        "jobs": len(runs),
        "predictions": len(steps),
        "transactions": sum(run["total"] for run in runs),
        "wireBytes": sum(run["wireBytes"] for run in runs),
        "computeUnits": sum(run["units"] for run in runs),
        "peakCU": max(run["peak"] for run in runs),
        "testFeesLamports": sum(run["fees"] for run in runs),
        "refundedTestLamports": [run["jobRefund"] for run in runs],
        "restoredPairs": sum(run["restoreCount"] for run in runs),
        "predictionScores": sum(step["predictionScores"] for step in steps),
        "checkpointHashes": sum(step["checkpointHashes"] for step in steps),
    }


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
