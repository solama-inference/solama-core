# CORE 61 · Compact decoder state

**How much working memory can the decoder give back while preserving every output score?** The seven-position benchmark reduced the temporary Solana job account from 1,097,168 to 343,184 bytes. The two programs produced the same SHA-256 digest over 151,936 float32 scores and selected the same token, ` SOL` (ID 35923).

This is a signed **local LiteSVM** experiment with Qwen2.5-1.5B-Instruct. The host reads the model and sends authenticated fragments through Solana v1 instructions. The sBPF program computes 28 transformer layers and selects the next token. No model accounts are preloaded.

## Private validator comparison

We deployed both programs to separate, unmodified local Agave 4.4.2 validators. Each used eight ticks per slot, a queue of 64 and the same seven input tokens. The programs returned identical scores and the same next token. CORE 61 reduced the working account by **61.80%**. Both jobs paid for a full transfer of the model fragments.

| Measured per prediction | [CORE 60](../stream60/evidence/agave.json) | [CORE 61](evidence/agave.json) |
| --- | ---: | ---: |
| Job account, bytes | 1,220,048 | 466,064 |
| Finalized job transactions | 269,664 | 273,608 |
| Total compute units | 62,916,873,455 | 62,744,984,889 |
| Peak compute units | 1,287,678 | 985,643 |
| Serialized bytes | 1,051,566,890 | 1,052,611,610 |
| Deposits refunded on job closure, test SOL | 8.49242496 | 3.24469632 |
| Fees consumed, test SOL | 1.348325 | 1.368045 |
| Elapsed time including finalization, seconds | 891.241 | 888.090 |

Jobs exclude deployment and program closure. Test runs overlapped on one workstation. The timing difference is too small to support a throughput claim. The validator returned the job deposit in both cases. The loader retained the closed program account balance separately.

## What limits further savings

We counted **980,097,536 bytes** of quantized parameters in a single stream, excluding the input embedding proofs. The feed-forward projections alone account for 699,955,200 bytes. The measured parameter payload is 93.11% of all signed bytes.

Even if all [4,096 bytes per v1 transaction](https://solana.com/upgrades/larger-transaction-sizes) were available for those parameters, that payload would need 239,282 transactions. That leaves at most 12.55% of the observed count to save through packing alone. This bound assumes the same parameters cross the wire in the same representation on each pass. It does not apply to a different storage strategy or to sharing a pass across predictions.

[Byte breakdown](evidence/traffic.json) · [Recompute the bound](traffic.py) · [Test one pass with several predictions](../draft62)

## Matched LiteSVM comparison

![Working account size by component. Output scores match while the transaction count increases by 1.46%.](memory.svg)

Both runs use the seven input tokens for `The native token of Solana is`, a 32-frame queue and reordered delivery. The smaller job account costs 3,934 additional transactions per pass. About 1.05 GB still crosses the transaction interface to produce one token.

| Metric | [CORE 60](../stream60/evidence/verify7.json) | [CORE 61](evidence/verify7.json) |
| --- | ---: | ---: |
| Working bytes per position | 136,112 | 28,400 |
| Entire job account, bytes | 1,097,168 | 343,184 |
| Peak compute units per transaction | 1,287,608 | 985,568 |
| Total compute units | 62,906,776,189 | 62,734,747,708 |
| Transactions | 269,632 | 273,566 |
| Serialized transaction bytes | 1,051,559,818 | 1,052,602,328 |
| Verified intermediate hashes | 3,927 | 3,143 |
| Output scores checked | 151,936 | 151,936 |
| Temporary deposit returned, test SOL | 7.63718016 | 2.38945152 |
| Consumed signature fees, test SOL | 1.348165 | 1.367835 |

The job account shrank **68.72%**. The simulated rent and fee schedule belongs to the local VM. No public network processed these runs. These figures exclude model preparation, program deployment, retries and infrastructure costs.

## What changed

- **Feed-forward computation.** The [schedule](plan61.py) groups gate and up projections into 256-row tiles. The [kernel](src/kernel.rs) applies the activation and packs the result immediately. The [down projection](linear.rs) consumes that tile before its storage is reused.
- **Attention.** Each position stores its own key and value vectors. Later positions read earlier vectors directly, preserving the original summation order.
- **Verification.** Four full-array checkpoints per layer disappear when those arrays are recycled. The program emits one embedding hash plus 16 checkpoints per layer, or 449 per position. The runner checks each against the [same WebAssembly reference](../stream60/evidence/ref7.json) and verifies the digest of the entire final score vector.

The [two-position test](evidence/verify2.json) selected ID 4128 in 266,420 transactions. In the [continuation test](evidence/verifyfollow.json), the program appended its own first winner, ID 2701, then selected ID 374. The client supplied only the cursor to resume generation. The second prediction required another full pass. The two passes used 531,410 transactions.

## Reproduce

From the repository root, use Linux x86-64, Python 3.12, Node.js 22 or 24, cargo-build-sbf 4.5.0 and platform tools v1.53. Supply the [pinned GGUF](../../NOTICE.md) locally. Allow about 1 GB of extra disk per schedule. Give this experiment its own empty run directory. CORE 60 and CORE 61 use different packet layouts.

Check the recorded comparisons using the Python standard library alone.

```sh
python3 experiments/compact61/check61.py -v
```

For signed execution, install solders 0.29.0 and build the program. The [pins](pins.json) include all eight schedule roots and the expected executable hash. The runner checks the binary before execution.

```sh
export MODEL=/absolute/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
export RUN="$(mktemp -d)"
python3 -m venv .venv
. .venv/bin/activate
python -m pip install solders==0.29.0
cd experiments/compact61
python constants.py
cargo-build-sbf --tools-version v1.53 --sbf-out-dir "$RUN/build"
sha256sum "$RUN/build/solama_stream61.so"
python prepare.py "$MODEL" "$RUN" --positions 7
python check61.py --run "$RUN" -v
python session61.py "$RUN" 7 --window 32 --reorder
python traffic.py "$RUN"
```

The signed tests exercise the program with ordered and reordered packets and close the partial runs. The final command runs a full prediction. The expected score digest is `45a75ede12645dcdee043ce6748958363a40c783ff9bbba31c2985e51de7bbc8`. Disposable signers change the wire digest each run.

Run the two smaller controls from the same directory.

```sh
python prepare.py "$MODEL" "$RUN" --positions 1
python prepare.py "$MODEL" "$RUN" --positions 2
python session61.py "$RUN" 2 --window 16
python session61.py "$RUN" 1 --window 16 --extra 1
python check_resume.py --run "$RUN"
```

The harness uses a fixed local blockhash, enables signature checks, requests a maximum of 1,400,000 compute units per v1 transaction and sets the matching VM limit. Each run creates an ephemeral payer and checks the account refund. Recorded JSON summarizes observations. Re-execution is required to verify the computation. The tested implementation accepts up to eight raw input positions and has no public RPC or chat service.

## Replay the private validator job

Place the [compressed receipts](https://github.com/solama-inference/solama-core/releases/download/v0.4.0/core61-receipts.jsonl.gz) in `$RUN` after preparing the seven-position schedule and executable. Run the following from this directory.

```sh
python audit61.py "$RUN" "$RUN/core61-receipts.jsonl.gz" --replay
```

The [manifest](evidence/agave.json) pins the compressed file and deployed program. The [shared verifier](../stream60/audit.py) checks signed inputs and replays return bytes and metering in LiteSVM. It disables blockhash expiry when replaying historical messages. Only the job transactions are included. Finalization, deployment and closure are private validator observations. See the [verification boundaries](../stream60#replay-the-signed-validator-run).

## Interrupted client control

In the [restart regression](check_resume.py), the client loses its in-memory queue after processing 451 records. The program account still holds 11 pending entries. The test replays the signed input log, repairs four gaps and skips four late duplicates. The [ordered receipt digest](evidence/restart.json) and 30 checkpoints match the uninterrupted control. The 912-record prefix needed 17 extra transactions to drain the queue.

The harness explicitly aborts the partial job and checks its refund. This exercises a simulated client restart with presigned messages. It leaves blockhash expiry and delivery over a public network untested.
