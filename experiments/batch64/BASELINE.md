# Serial comparison · Four independent CORE 63 jobs

Each job runs the [unmodified CORE 63 program](../context63) in a separate LiteSVM. Each has its own signed opening, two continuation requests and a signed close. The continuation messages carry only a cursor. The program takes the previous winner from its own state and evaluates one new token. No draft, new user token or another job’s attention state enters either continuation.

## Recorded baseline

| Input prefix | Three greedy output IDs | Signed transactions | Refunded test lamports |
| --- | --- | ---: | ---: |
| [Gravity is](evidence/serial0.json) | 264, 5344, 429 | 796,540 | 2,473,082,880 |
| [Bitcoin is](evidence/serial1.json) | 264, 7377, 11413 | 796,540 | 2,473,082,880 |
| [The ocean](evidence/serial2.json) | 374, 279, 7772 | 796,540 | 2,473,082,880 |
| [CPU stands](evidence/serial3.json) | 369, 30743, 624 | 796,540 | 2,473,082,880 |

The four independent jobs used **3,186,160 signed transactions**, 12,606,648,392 serialized bytes and 163,214,467,510 compute units. All 12 score vectors matched the independent reference by SHA-256, covering 1,823,232 float32 scores. The runner checked 7,184 checkpoint hashes and restored 560 key/value pairs. All four jobs returned their full deposits. The VM charged a combined 15,930,820,000 test lamports in signature fees.

## Reproduce

Use the same prepared model directory and Python environment as [CORE 64](README.md). The baseline reads the one- and two-position schedules, a local embedding proof for each consumed ID, and the executable `build/solama_stream63.so`. Run these commands from `experiments/batch64` with `RUN` set to your external directory. The script checks the executable against the [CORE 63 pin](../context63/pins.json).

```sh
(cd ../context63 && python constants.py && cargo-build-sbf --tools-version v1.53 --sbf-out-dir "$RUN/build")
for id in 0 1 2 3
do
  python baseline64.py "$RUN" --case "$id"
done
```

The original capture ran the four jobs concurrently on separate CPU cores. Each job always evaluates its three predictions sequentially. The comparison sums signed work across the four jobs. Adding elapsed times would give a misleading wall-clock speedup.

The [summary check](verify_serial.py) requires only the Python standard library. It checks the recorded counts, input continuity, schedule roots, prediction hashes, model and program identities, and deposit accounting for each job.

```sh
python verify_serial.py
```

## What the measurements cover

The opening allocates eight working positions and a 16-frame reorder queue. Each job uses 355,200 bytes of temporary account storage. The opening requires two signatures and later transactions each require one. The model account schedule loads no weight accounts at genesis. The host submits the pinned weight stream for each pass.

The harness saves the key and value bytes emitted into the job account at each layer. The program checks restored pairs against its stored digests before using them in later passes. Each prediction scans all 151,936 vocabulary scores and checks the digest of the complete float32 array against its recorded WebAssembly reference. The host also checks every available model checkpoint, the terminal receipt, and the test payer's balance after closure.

These are isolated VM results. The summary does not prove historical consensus. Re-execution is required to verify arithmetic. New test payers change signed transaction digests. Model preparation and program deployment are outside the measured jobs.
