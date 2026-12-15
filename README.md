![SOLAMA CORE — Inference research on Solana](docs/header.svg)

[![Verification](https://github.com/solama-inference/solama-core/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/solama-inference/solama-core/actions/workflows/verify.yml) · [Research history](docs/RESEARCH.md) · [Evidence guide](EVIDENCE.md) · [Releases](https://github.com/solama-inference/solama-core/releases) · [MIT](LICENSE)

**A Solana program computed all 28 layers of a 1.5B-parameter transformer on an unmodified private Agave validator.** In CORE 60 the validator began with zero preloaded weight accounts. Signed transactions carried the model fragments. The program checked them, performed the arithmetic and chose the next token.

![Seven input tokens, 28 transformer layers and one next-token prediction. Every score matched the reference.](docs/agave.svg)

Solana mainnet holds the [V3 model archive](https://solama.tech). All inference experiments here ran locally. The faster chat prototype uses a modified runtime and is outside these benchmarks.

## How much computation can we remove from the same conversation?

We held the model, prompts, four passes and working account constant. CORE 67 changed how the program multiplies quantized weights, evaluates activations and schedules attention. Across the two local LiteSVM dialogues it consumed **32.36% fewer compute units**. All eight output tokens and the digests of all 1,215,488 output scores matched CORE 66.

![Fewer compute units for the same V3 dialogue. The transaction count fell by only 1.91%.](experiments/math67/compute.svg)

The program still needs the same model pages. Fewer attention instructions saved 21,840 signed transactions per dialogue, bringing the total to 1,119,635. This gap between computation and transaction count is why affordable public chat remains an open problem.

[Check the signed runs](experiments/math67) · [Inspect the arithmetic tests](experiments/math67/check_nonlinear.rs)

## Can V3 answer the same question differently from memory?

We changed one digit in the first message and kept the follow-up identical. In two signed local LiteSVM tests, V3 replied `OK` in the first turn. When asked for the number, it answered `7` in one run and `9` in the other. The Solana program selected the output tokens and generated both end-of-turn markers. It checked the earlier attention data against the commitments it had computed during the first turn.

![Two short turns per dialogue. CORE 65 used eight model passes and CORE 66 used four. The transaction count fell by 42.80% per dialogue.](experiments/wide66/recall.svg)

**CORE 66 used 1,141,475 signed transactions per dialogue**, down from 1,995,479 in CORE 65. A larger working account let each prompt fit in one pass. The program still consumed a complete weight stream to generate each new token. Two one-token replies are a controlled test of recall. Public chat remains impractical at this cost.

[Review the four-pass experiment](experiments/wide66) · [Review the eight-pass baseline](experiments/chat65) · [How to check the results](EVIDENCE.md)

## Can four requests share one weight transfer?

In local LiteSVM we ran four short prompts independently, then packed the same four prompts into a single job. The program kept separate attention histories and selected three successive tokens for each prompt. **Batching reduced the total number of signed transactions by 74.45%.** All 12 predictions and all 1,823,232 output scores matched.

![Four independent runs used 3,186,160 signed transactions. The same workload in one batch used 814,117.](experiments/batch64/batch.svg)

Total compute fell by 3.52%. Most of the savings came from transferring the model once per generation step across the four requests. This benchmark measures aggregate work. It leaves the latency of a single request and authorization for separate users open.

We also repeated the **first prediction for each prompt** on an unmodified private Agave validator. The four outputs and all four score digests matched the first LiteSVM step. The [validator capture](experiments/batch64#replay-the-first-step-on-private-agave) covers 275,031 finalized job transactions.

[Reproduce CORE 64](experiments/batch64) · [Check the four baseline jobs](experiments/batch64/BASELINE.md) · [See the 64-prompt study](experiments/drafting-study)

## Can the program remember an earlier input?

We changed one word in a five-token prefix. Both runs predicted the same next token, ` is`. We then sent the same continuation instruction with no new user tokens. The program checked the earlier attention state and predicted ` Paris` in one run and ` Tokyo` in the other.

![CORE 63 in local LiteSVM. Two identical continuation calls produce different predictions after the program verifies the earlier context.](experiments/context63/context.svg)

This controlled LiteSVM test verified 140 cached key/value pairs in each run. Across the four predictions, all 607,744 scores matched a separate reference. Each two-token run still required 535,837 signed transactions.

| Research question | Finding | Evidence |
| --- | --- | --- |
| Can context survive a second pass? | CORE 63 reached 15 positions with eight active lanes. The program rejected altered or misplaced cache entries. | [Context tests](experiments/context63) |
| Can a single transfer cover several predictions? | CORE 62 saved 49.87% of transactions for one known correct draft. A wrong draft and recovery cost more than sequential generation. | [Draft controls and formal result](experiments/draft62) |
| Can we shrink the job account? | CORE 61 reduced its size by 61.80% on private Agave with the same 64-slot queue and output scores. Transaction count rose 1.46%. | [Validator comparison and replay](experiments/compact61) |

## CORE 60 · Zero preloaded weight accounts

For the seven-token prefix `The native token of Solana is`, the program selected ` SOL`. All **151,936 output scores** and **3,927 checkpoint hashes** matched the WebAssembly reference. The private validator finalized 269,664 job transactions.

This removes the need to provision about 1.11 GB of weight accounts. The cost moves to data transfer. A single prediction took around 1.05 GB of signed transactions and 891 seconds on our local setup. Practical conversation remains an open problem.

[Reproduce the experiment](experiments/stream60) · [Check the validator record](experiments/stream60/evidence/agave.json) · [Replay the signed transactions](experiments/stream60#replay-the-signed-validator-run)

## CORE 59 · 66,528 fewer transactions

In two matched LiteSVM runs, the optimized program used **22.99% fewer transactions** and **12.55% fewer compute units**. Both runs produced identical token IDs, scores and intermediate checkpoint hashes. Neither required custom validator software.

| Two-turn benchmark | CORE 51 | CORE 59 |
| --- | ---: | ---: |
| Signed transactions | 289,422 | 222,894 |
| Total compute units | 296,105,383,608 | 258,946,347,047 |
| Fees in test SOL | 1.447115 | 1.114475 |

These totals exclude provisioning the model. In a separate shorter run, a private Agave validator finalized 16,855 optimized transactions. [Read the methodology and limitations](docs/BENCHMARK.md) · [Compare measurements](benchmarks/comparison.json)

## Check the original two-turn conversation

With Node.js 24, run these commands from the repository root. The sample needs no dependencies, wallet or network access.

```sh
node verify.mjs
node --test
```

The quick check verifies ten signatures across nine transactions. For all 289,422 transactions, download [dialog.zip from the baseline release](https://github.com/solama-inference/solama-core/releases/download/v0.1.0/dialog.zip) and run `node verify.mjs --capture dialog.zip`. The [evidence guide](EVIDENCE.md) explains which facts a signature authenticates.

## Run the program

[Build and reproduce](docs/REPRODUCE.md) · [Rust decoder](program/src/lib.rs) · [Weight layout](tools/layout.py) · [Local runner](tools/run.py)

The public harness executes compiled Solana bytecode in LiteSVM. It checks the results against the original conversation. The recorded baseline below used Agave 4.4.2 with eight ticks per slot.

| CORE 51 measurement | Private validator result |
| --- | ---: |
| Evaluated positions | 27 |
| Predictions, including stop tokens | 6 |
| Prediction scores matched against WebAssembly | 911,616 |
| Intermediate checkpoint hashes matched | 15,147 |
| Signed job transactions | 289,422 |
| Peak compute units in one transaction | 1,319,266 |
| Total compute units | 296,105,428,272 |
| Elapsed time excluding setup | 1,730.387 seconds |

## What the original CORE 51 run cost

The job consumed 1.447115 test SOL in fees. Closing its temporary account returned 12.6722112 test SOL. Genesis supplied 1,348 weight accounts holding 1,111,813,808 bytes and 7,739.42500992 test SOL. Those balances and provisioning costs are separate from execution fees. This test cannot establish a mainnet price or throughput.

## Research direction

The main cost is moving model weights repeatedly. We measured [980,097,536 parameter bytes](experiments/compact61/evidence/traffic.json) in a single pass. Future tests need to establish how many correct tokens can share a pass on unseen prompts, including the cost of mistakes. [Read the experiments and open questions](docs/RESEARCH.md).

Original code is [MIT licensed](LICENSE). Model weights are distributed separately by Qwen. See [model provenance](NOTICE.md) and [security reporting](SECURITY.md).
