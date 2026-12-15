# CORE 59 · Fewer transactions for the same V3 computation

We reduced the number of signed transactions by **66,528 (22.99%)** on a fixed two-turn benchmark. The model, input IDs, number of positions and six output IDs were identical. A separate WebAssembly reference matched all 911,616 output scores byte for byte and all 15,147 intermediate checkpoint hashes.

[Run the benchmark](REPRODUCE.md) · [Measurement data](../benchmarks/comparison.json) · [Reference digests](../benchmarks/reference.json) · [Original validator evidence](../EVIDENCE.md)

## Controlled comparison

We executed both sBPF binaries in the same local LiteSVM environment with signature checks enabled, solders 0.29.0 and a 1,400,000 compute unit limit. The runner loaded authenticated weight accounts in groups of at most 512 KiB and 96 pages. Each run opened a session, submitted two turns and closed the account.

| Metric | CORE 51 | CORE 59 |
| --- | ---: | ---: |
| Job transactions | 289,422 | 222,894 |
| Signatures | 289,423 | 222,895 |
| Compute units | 296,105,383,608 | 258,946,347,047 |
| Peak units per transaction | 1,319,265 | 1,318,906 |
| Job fees in test SOL | 1.447115 | 1.114475 |
| Test SOL returned at closure | 12.6722112 | 12.6722112 |
| Elapsed time in seconds | 654.064 | 507.806 |
| Weight account bytes | 1,111,813,808 | 1,111,695,536 |
| Weight account balances in test SOL | 7,741.18004352 | 7,740.35597952 |

One timed observation per binary was collected on the same machine with overlapping background workloads. Timing excludes initial fixture assembly and includes submission and local receipt processing. Fresh signers change the wire digests. Runtime versions and account layout can change metering. The transaction count and exact numerical comparisons are the primary results.

The [original Agave capture](../EVIDENCE.md) used larger preloaded weight accounts, a private validator, RPC calls and finalization. Its elapsed time is a different measurement. None of the numbers here establish performance on Solana mainnet.

## Why the count fell

1. **Arithmetic.** The [binary32 helpers](../program/src/fast.rs) evaluate common cases with integer significands and round to nearest, ties to even. Other cases use the standard floating-point operations. The order of accumulation within each output remains unchanged.
2. **Weight layout.** The [schedule](../tools/layout.py) now processes 136 rows per batch for the main feed-forward projections, up from 104. The activation stage processes 352 elements per call, up from 240. Each page authenticates its successor. The new program embeds a new initial commitment.
3. **Accounting.** Each of 27 positions needs 2,464 fewer decoder calls. Multiplying gives 66,528. The number of control instructions and the vocabulary sweep remain unchanged. The [schedule test](../test/benchmark.test.mjs) checks all positions, including attention phases and turn boundaries.

The [arithmetic test](../tools/check_math.rs) exercised 56,777,216 input pairs for each operation. This is sampled differential testing. The numerical guarantee for the model is limited to the recorded inputs.

## Separate validator check

We also loaded the optimized program into an unmodified **local Agave 4.4.2 test validator** with eight ticks per slot and 1,344 model accounts at genesis. A two-token input requested one prediction. The validator finalized 16,855 job transactions. Replaying the signed messages in LiteSVM matched return data, fees and compute units. All 151,936 scores and 1,122 checkpoints matched the WebAssembly reference. Historical blockhash freshness was disabled for the replay because the local slot history was absent. [Run summary](../benchmarks/agave-short.json)

The full optimized dialogue above ran in LiteSVM. The shorter test is the only CORE 59 result here from a separate Agave validator.

## What remains expensive

The weight accounts still require over a gigabyte of local account data. The program uses accounts prepared from a pinned model file. It cannot read arbitrary historical transactions as a weight matrix. The simulated test balances cover the fixture setup. They do not represent a wallet charge or a launch quote.

The next experiments target reuse of verified prefix state, the cost of keeping weights accessible and longer conversations. A candidate must preserve program-selected tokens, disclose all setup costs and run without changing validator software.
