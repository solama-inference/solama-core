![SOLAMA CORE — Inference research on Solana](docs/header.svg)

[![Verification](https://github.com/solama-inference/solama-core/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/solama-inference/solama-core/actions/workflows/verify.yml) · [Research history](docs/RESEARCH.md) · [Evidence guide](EVIDENCE.md) · [Releases](https://github.com/solama-inference/solama-core/releases) · [MIT](LICENSE)

**We ran all 28 layers of a 1.5B-parameter transformer inside a Solana program.** On a private Agave validator, the program authenticated weight pages, computed the next-token scores, selected each token and kept attention state between messages. An independent WebAssembly implementation reproduced all 911,616 scores byte for byte.

![The 28-layer V3 decoder on a private Solana validator. 911,616 prediction scores and 15,147 checkpoint hashes matched.](docs/research.svg)

Solana mainnet holds the [V3 model archive](https://solama.tech). This experiment ran locally. The faster chat prototype uses a modified runtime and is outside this benchmark.

## CORE 59 · 66,528 fewer transactions

In two matched LiteSVM runs, the optimized program used **22.99% fewer transactions** and **12.55% fewer compute units**. Both runs produced identical token IDs, scores and intermediate checkpoint hashes. Neither required custom validator software.

| Two-turn benchmark | CORE 51 | CORE 59 |
| --- | ---: | ---: |
| Signed transactions | 289,422 | 222,894 |
| Total compute units | 296,105,383,608 | 258,946,347,047 |
| Fees in test SOL | 1.447115 | 1.114475 |

These totals exclude provisioning the model. In a separate shorter run, a private Agave validator finalized 16,855 optimized transactions. [Read the methodology and limitations](docs/BENCHMARK.md) · [Compare measurements](benchmarks/comparison.json)

## Check the evidence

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

## What it costs

The job consumed 1.447115 test SOL in fees. Closing its temporary account returned 12.6722112 test SOL. Genesis supplied 1,348 weight accounts holding 1,111,813,808 bytes and 7,739.42500992 test SOL. Those balances and provisioning costs are separate from execution fees. This test cannot establish a mainnet price or throughput.

## Research direction

Our next tests focus on reusing verified conversation state and reducing the cost of accessing model weights. A practical chat needs both problems solved. [Read the experiments and open questions](docs/RESEARCH.md).

Original code is [MIT licensed](LICENSE). Model weights are distributed separately by Qwen. See [model provenance](NOTICE.md) and [security reporting](SECURITY.md).
