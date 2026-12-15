# CORE 64 · Four independent prefixes in one weight stream

Four short prompts shared three passes through the same 1.5B model. Each prompt retained its own attention history and selected its own next token. All 12 predicted tokens and all 12 full vocabulary vector digests matched the [separate CORE 63 runs](BASELINE.md) and the recorded WebAssembly reference.

**The batch used 74.45% fewer signed transactions and 74.96% fewer serialized bytes. Compute fell by 3.52%.** These figures describe aggregate work on one fixed workload in local LiteSVM. Each prediction still requires a full pass through the model.

## Measured work

| Metric | Four separate jobs | One batch |
| --- | ---: | ---: |
| Signed transactions | 3,186,160 | 814,117 |
| Serialized transaction bytes | 12,606,648,392 | 3,157,178,943 |
| Total compute units | 163,214,467,510 | 157,461,565,851 |
| Peak CU in one transaction | 985,426 | 985,433 |
| Test lamports charged for signatures | 15,930,820,000 | 4,070,590,000 |
| Temporary job accounts | 4 × 355,200 bytes | 1 × 355,200 bytes |
| Test lamports returned on close | 4 × 2,473,082,880 | 1 × 2,473,082,880 |
| Greedy predictions | 12 | 12 |
| Float32 scores checked by digest | 1,823,232 | 1,823,232 |
| Intermediate hashes checked | 7,184 | 7,184 |
| Restored key/value pairs | 560 | 560 |

The [primary run](evidence/primary.json) includes account creation, two continuation requests and closure. Its largest serialized transaction was 4,045 bytes under a 4,096-byte local wire ceiling. The first transaction has two signatures and subsequent transactions have one each. Temporary account deposits returned to their respective test payers on closure. The benchmark excludes model preparation, deployment, network transport and the separate negative controls.

### Four prompts, three predictions each

| Raw prefix | Generated text, escaped | Predicted token IDs |
| --- | --- | --- |
| [Gravity is](evidence/ref0.json) | `" a force that"` | 264, 5344, 429 |
| [Bitcoin is](evidence/ref1.json) | `" a digital currency"` | 264, 7377, 11413 |
| [The ocean](evidence/ref2.json) | `" is the largest"` | 374, 279, 7772 |
| [CPU stands](evidence/ref3.json) | `" for ____.\n"` | 369, 30743, 624 |

The first two prefixes produce the same first token, ID 264. Their vocabulary vectors differ, and the next predictions diverge. Swapping those two score digests must fail verification even when the first token IDs still match. The prompts test numerical agreement, not answer quality.

## How the batch works

Each opening supplies four two-token prefixes. The program assigns a session ID and a local rotary position to each active input. Matrix pages apply to every active position. Attention uses only prior positions in that session. Each session's last active position gets its own final normalization and 151,936 scores.

The client saves key/value bytes exported by the program after each layer and supplies them again on later passes. The program checks each restored pair against its SHA-256 commitment and routes the pair to the correct history. The two continuation requests contain no new user tokens. Each consumes the previous program-selected winner for each session.

| Pass | Active positions | Restored pairs | Frame transactions | Hashes checked |
| --- | ---: | ---: | ---: | ---: |
| Initial prefixes | 8 | 0 | 274,995 | 3,592 |
| First continuation | 4 | 224 | 269,503 | 1,796 |
| Second continuation | 4 | 336 | 269,615 | 1,796 |

Each pass adds one embedding frame per active position and three additional final normalizations to the [pinned schedule](pins.json). Restoring a previous position adds one frame for each of 28 layers. The program's closing receipt binds the cursor, final winning token IDs and score bits, plus a digest of the ordered input transcript including each token's session and origin.

### Controls

- [Reversed order](evidence/reverse.json) places the prompts in positions 3, 2, 1, 0. Every vocabulary digest follows its prompt across all three passes.
- [Replaced fourth prompt](evidence/replace.json) uses 0, 1, 2, 0. The first three match the primary run. The fourth matches the first, including every score digest.
- The harness copies the live job into a separate VM at the first restore of pass two. The program rejects a key/value pair belonging to a different session with error 51 and leaves the copied account unchanged. The main run continues with the correct pair.

These controls exercise specific sequences. All four sessions share a job owner, account and lifetime. The program allows eight active positions per pass and 16 consumed positions across the whole job. This fixture uses all 16. Independent multi-user authorization, privacy and long-context chat remain outside this benchmark. It establishes neither mainnet throughput nor a public fee quote. Running the four comparison jobs concurrently on separate CPU cores also precludes deriving a latency improvement from the transaction reduction.

## Reproduce

Keep the sibling [context63](../context63), [compact61](../compact61) and [stream60](../stream60) directories. From the repository root, check the recorded comparison with the Python standard library.

```sh
cd experiments/batch64
python3 verify64.py -v
python3 -c 'import json, verify64; print(json.dumps(verify64.compare(), indent=2))'
```

These checks reconcile the recorded inputs, counts, program pins, schedule roots, per-session scores, closing receipts and deposits. They cannot independently establish historical execution. The following steps rebuild and execute the program.

The recorded build used Linux x86-64, Python 3.12, Node.js 22, solders 0.29.0, cargo-build-sbf 4.5.0 and platform tools v1.53. Supply a [local copy of the pinned GGUF](../../NOTICE.md) and allow about 4 GB of extra disk for the model schedules. The runner creates disposable in-memory signers in a fresh LiteSVM. It requires no wallet, validator or RPC endpoint.

```sh
export MODEL=/absolute/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
export RUN="$(mktemp -d)"
python3 -m venv "$RUN/venv"
. "$RUN/venv/bin/activate"
python -m pip install solders==0.29.0
python constants.py
cargo test --locked
cargo-build-sbf --tools-version v1.53 --sbf-out-dir "$RUN/build"
sha256sum "$RUN/build/solama_stream64.so"
python prepare.py "$MODEL" "$RUN"
python check64.py "$RUN" -v
python session64.py "$RUN" --smoke
python session64.py "$RUN"
python session64.py "$RUN" --reverse
python session64.py "$RUN" --replace
```

The program SHA-256 must be `29877ec697cd6c81289ab7a50b66214cce8560e1db2c7f259df52d706451b665`. The [Rust tests](src/tests.rs) check 12,869 paired partitions, input bounds, attention against isolated histories and vocabulary projection. The [short signed tests](check64.py) check malformed inputs, duplicate prompts, early continuation and closure, abort refunds, embedding proofs, stale frames and altered weight pages. The smoke run aborts after 10,000 frames and checks the refund.

Preparation generates 17 embedding proofs and four schedules. Use `--positions 4 8` for the batched runs alone. Add `--positions 1 2` in a second invocation to reproduce the [serial baseline](BASELINE.md). Fresh signers change the wire digest and host load affects elapsed time. Compare frame counts, predictions, score hashes, final receipts and account balances across runs.

## Replay the first step on private Agave

The [private validator run](evidence/agave.json) covers **one next token for each of the four prompts**. The 74.45% comparison above covers three steps in LiteSVM. We deployed the same 83,744-byte executable through the standard loader on an isolated Agave 4.4.2 validator. The program began with zero preloaded weight bytes. We used eight ticks per slot to accelerate local testing.

| First step | Measured result |
| --- | ---: |
| Input frames | 274,995 |
| Queue drains | 34 |
| Opening and closing transactions | 2 |
| Finalized job transactions | 275,031 |
| Signatures | 275,032 |
| Serialized job bytes | 1,052,990,383 |
| Compute units | 75,335,586,493 |
| Maximum compute units in one transaction | 985,202 |
| Largest transaction | 4,045 bytes |
| Elapsed time including job finalization | 1,037.728 s |
| Test lamports spent on job signatures | 1,375,160,000 |

All 3,592 intermediate checks passed. The four winning token IDs were `264, 264, 374, 369`. SHA-256 digests of the four vocabulary vectors (607,744 scores) matched the first step of [the local batch](evidence/primary.json). The first two token IDs agree even though the score vectors differ.

The validator job used a queue with 64 entries and a 539,520-byte working account. Closing the job returned the full working balance. Deploying and closing the executable cost a further 440,000 test lamports in fees. Closing ProgramData returned 584,062,320 test lamports and left 1,141,440 in the program account. Deployment transactions are outside the job totals.

### Offline checks

Run `python3 verify_capture.py -v` from this directory for a summary comparison. To check the signatures and re-execute the program, use the environment and build steps above. For this capture alone, `python prepare.py "$MODEL" "$RUN" --positions 8` suffices. The [release attachment](https://github.com/solama-inference/solama-core/releases/download/v0.5.1/core64-receipts.jsonl.gz) contains receipt data. The model must be supplied separately.

```sh
gh release download v0.5.1 --repo solama-inference/solama-core \
  --pattern core64-receipts.jsonl.gz --dir "$RUN"
python audit64.py "$RUN" "$RUN/core64-receipts.jsonl.gz" --replay
```

The auditor checks the compressed file against SHA-256 `2756456b817c038e5164a63d9df6246c5b1a6c54fca9bb4f56b4223410eb5a62`. It reconstructs signed transaction messages from the model, schedule and recorded blockhashes. It verifies the signatures, instruction ordering, score hashes and closing receipt. With `--replay`, LiteSVM also executes each instruction and compares the returned bytes, compute units, fees and final balances. Replay disables blockhash expiry because the original local ledger has been closed.

The capture supports independent checks of the signed job and its computation. The recorded private slots and finalization status come from the operator's validator. They carry no public consensus guarantee. This test gives no mainnet speed or cost estimate.
