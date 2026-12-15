# Evidence guide

| Experiment | How to check it |
| --- | --- |
| CORE 67 · Same predictions with less computation | [Rebuild the program and rerun the two dialogues](experiments/math67#reproduce). Compare each score digest, transaction count and compute meter with CORE 66. |
| CORE 65–66 · Two-turn recall | [Reproduce both schedules](experiments/wide66) and compare against the [eight-pass records](experiments/chat65). Each run contains a signed-message digest. Independent reproduction requires a new run with fresh local signers. |
| CORE 64 · One step on private Agave | [Rebuild the transaction messages, check all 275,032 signatures and replay the program](experiments/batch64#replay-the-first-step-on-private-agave). |
| CORE 64 · Independent prompts sharing a weight stream | [Compare the signed local workloads](experiments/batch64#reproduce) and [inspect the serial controls](experiments/batch64/BASELINE.md). |
| Prompt drafting study | [Recompute the estimates](experiments/drafting-study) from 64 frozen examples, including misses and abstentions. |
| CORE 63 · Context across two passes | [Reproduce the matched controls](experiments/context63#same-continuation-different-history) |
| CORE 62 · Candidate acceptance and recovery | [Check the measured runs, acceptance tests and Lean theorem](experiments/draft62#reproduce-locally) |
| CORE 61 · Compact job state | [Run the memory comparison](experiments/compact61#reproduce) or [audit the private validator run](experiments/compact61#replay-the-private-validator-job). |
| CORE 60 · Weight fragments delivered in the job transactions | [Rebuild and replay the signed run](experiments/stream60#replay-the-signed-validator-run) |
| CORE 59 · Optimized two-turn decoder | [Compare the measured runs](docs/BENCHMARK.md) |
| CORE 51 · Original two-turn capture | Follow the instructions below. |

## Checking the two-turn conversation

CORE 51 recorded a private Agave 4.4.2 run with eight ticks per slot. The inputs were “Say blue.” and “Repeat.” The recorded replies were both “Blue.” Each turn generated three IDs, including an end marker.

## Quick check

Use Node.js 24 from this directory. The commands run offline with built-in modules. They require no wallet, package install, RPC access or model download.

```sh
node verify.mjs
node --test
```

The CLI verifies **10 Ed25519 signatures on 9 transactions**. The sample covers session creation, the second prompt, six final score pages and closure. It decodes the signed instructions, checks the two tokenized prompts and compares the reported winners with the closing transcript. A pulse instruction contains only an operation, position and nonce. The score page is in the recorded return data.

The remaining totals in this mode come from the pinned [27-position summary](fixtures/dialog.json). The fixture includes a digest for each position’s checkpoints and each prediction’s float32 scores.

## Complete capture

If you have the original `dialog.zip`, pass it directly to the verifier.

```sh
node verify.mjs --capture dialog.zip
```

The CLI requires the exact 30,051,892-byte archive with SHA-256 `3dd59f66c5546be54dfbc995d2eb6cd59a13ff45dceaf4c3c89a42d5684bf440`. It checks the digest before reading individual members in memory. It writes no extracted files.

| Check | Expected |
| --- | ---: |
| Unique signed transactions | 289,422 |
| Ed25519 signatures | 289,423 |
| Decoder calls excluding open, append and close | 289,419 |
| Recorded float32 scores scanned for maxima | 911,616 |
| Recorded checkpoint hashes aggregated | 15,147 |
| Recorded compute units | 296,105,428,272 |
| Recorded job fees in test lamports | 1,447,115,000 |

Wires are hashed in submission order. Within each position the verifier orders receipts by computation step and phase, checks the running maximum across all 151,936 scores per prediction, and compares the reconstructed summary with the bundled fixture. The decoder used 1,348 preloaded model accounts. Setup and funding were excluded from the job fees.

## Scope

Signatures authenticate transaction messages. The recorded outputs, slot numbers, timing, fees and compute counts are separate evidence from the test harness. The digests detect differences from this published run. They cannot prove historical consensus, execution on mainnet or the correctness of every model operation.

This CLI checks recorded data. It does not execute the decoder, authenticate the original weight accounts or regenerate numerical values from the model. The separate reference audit recomputed the scores and checkpoints from the pinned model with WebAssembly. No public validator processed this conversation.
