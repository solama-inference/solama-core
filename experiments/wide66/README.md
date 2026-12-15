# CORE 66 · Two-turn recall in four model passes

This experiment asks how many times a client must stream a 1.5B model through the Solana Virtual Machine to replay a fixed conversation. [CORE 65](../chat65) consumed prompts in groups of eight positions. A larger working account lets CORE 66 consume each full turn in one pass. It then makes a separate prediction for the end-of-turn marker.

Both dialogues reuse the [pinned model](pins.json), the first eight schedule roots and the sequential WebAssembly traces from CORE 65. Only one digit changes between the two initial messages.

| Message | [Dialogue 7 reference](../chat65/evidence/dialog7.json) | [Dialogue 9 reference](../chat65/evidence/dialog9.json) |
| --- | --- | --- |
| User | My number is 7. Reply OK. | My number is 9. Reply OK. |
| Assistant | OK | OK |
| User | What was my number? Digits only. | What was my number? Digits only. |
| Assistant | 7 | 9 |

## Recorded work per dialogue

| Metric | CORE 65 | CORE 66 |
| --- | ---: | ---: |
| Working positions allocated | 8 | 19 |
| Cumulative positions consumed | 38 | 38 |
| Passes without a prediction | 4 | 0 |
| Passes with a prediction | 4 | 4 |
| Frame transactions | 1,995,470 | 1,141,470 |
| Opening, continuation and close transactions | 9 | 5 |
| Total signed transactions | 1,995,479 | 1,141,475 |
| Serialized bytes | 7,611,347,957 | 4,225,710,829 |
| Charge in test lamports | 9,977,400,000 | 5,707,380,000 |
| Refunded deposit in test lamports | 3,456,614,400 | 5,630,918,400 |
| Temporary account size | 496,512 bytes | 808,912 bytes |
| Restored key/value pairs | 4,368 | 2,016 |
| Checkpoint hashes | 17,062 | 17,062 |
| Vocabulary scores | 607,744 | 607,744 |

The wider schedule removes **854,004 transactions per dialogue**, a 42.80% reduction. Serialized traffic fell by 44.48%. The tradeoff is 312,400 more temporary account bytes. Both conversations are short and scripted. Each of the two visible answers contains one token. Longer outputs still require a new model pass for every additional prediction.

### Individual signed runs

| Run | Predictions including turn ends | Total CU | Peak CU | Elapsed seconds |
| --- | --- | ---: | ---: | ---: |
| [Dialogue 7](evidence/chat7.json) | 3925, 151645, 22, 151645 | 346,575,334,603 | 1,013,954 | 885.588 |
| [Dialogue 9](evidence/chat9.json) | 3925, 151645, 24, 151645 | 346,578,823,584 | 1,013,722 | 885.345 |

All eight vocabulary vector digests matched the corresponding CORE 65 predictions and their sequential references. The runner checked the closing receipt and full deposit refund for each job. The longest serialized transaction occupied 4,045 bytes. Concurrent host workloads affect timings. The transaction reduction measures the amount of signed work required for these two fixtures.

### What changes at each turn

| Pass | Inputs to the program | Positions | Restored pairs | Frame transactions | Next token |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | First ChatML prompt | 17 | 0 | 290,037 | OK |
| 2 | Previous winner | 1 | 476 | 266,641 | Turn end |
| 3 | Turn end and 18 new prompt IDs | 19 | 504 | 316,919 | 7 or 9 |
| 4 | Recalled digit | 1 | 1,036 | 267,873 | Turn end |

The program feeds back its previous winner once at the start of each continuation. After each layer the client copies the key/value bytes from the job account. The program checks their SHA-256 commitments before restoring them in a later pass. A digest alone cannot restore a discarded entry. The client must retain those bytes or replay earlier inputs.

The executable includes roots for 24 schedule widths. The dialogue harness allocates 19 working positions, a 16-frame queue and a 64-position context. The three reconstructed schedules cover widths 1, 17 and 19. Wider schedules have no performance claim here.

## Verify the recorded comparison

Run the Python standard-library checks from the repository root. They reconstruct the expected frame counts, turn boundaries, token feedback and closing receipts, and compare every prediction with the CORE 65 signed summaries. The summaries document a local execution. A numerical audit requires replaying the jobs.

```sh
python3 experiments/wide66/verify66.py -v
```

## Reproduce the signed jobs

Keep the sibling [chat65](../chat65), [context63](../context63), [compact61](../compact61) and [stream60](../stream60) directories in place. The build uses Linux x86-64, Python 3.12, Node.js 22, solders 0.29.0, cargo-build-sbf 4.5.0 and Solana platform tools v1.53. Supply the [pinned local GGUF](../../NOTICE.md) and allow about 3 GB of additional disk space outside the checkout.

```sh
export MODEL=/absolute/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
export RUN="$(mktemp -d)"
python3 -m venv "$RUN/venv"
. "$RUN/venv/bin/activate"
python -m pip install solders==0.29.0
cd experiments/wide66
python constants.py
cargo test --locked
cargo-build-sbf --tools-version v1.53 --sbf-out-dir "$RUN/build"
sha256sum "$RUN/build/solama_stream66.so"
python check66.py "$RUN" -v
python prepare.py "$MODEL" "$RUN"
python session66.py "$RUN" 7 --smoke
python session66.py "$RUN" 9 --smoke
python session66.py "$RUN" 7
python session66.py "$RUN" 9
```

The executable must hash to `8bf50824cd1c8a54e0bcfdc47b7403f0b50e6e962018f428307f389a69587a71`. Preparation verifies the model digest, three packet schedules, the output boundary and 22 embedding proofs. The smoke runs each process 10,001 frames before aborting and checking the deposit refund.

The [Rust tests](src/tests.rs) compare 1,260 attention splits against full-prefix evaluation and cover all 64 rotary positions. The [short protocol tests](check66.py) include the 17- and 19-position boundaries. Some of those tests seed intermediate states in disposable VMs. The full dialogue runner starts with an empty job, processes every input and checks each score vector against its reference.

The benchmark uses local LiteSVM with a fixed blockhash, disposable signers, test lamports, a 4,096-byte wire limit and a 1.4M CU ceiling. It requires no wallet, validator or RPC connection. Preparation, deployment and network transport fall outside the measured jobs. These experiments measure a specific local workload and establish no mainnet price or public availability.
