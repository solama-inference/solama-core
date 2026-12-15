# CORE 60 · Streamed V3 inference

**What if the validator starts with no model weight accounts?** This experiment supplies authenticated fragments of Qwen2.5-1.5B-Instruct in signed v1 transactions. A Solana program computes the model, including all 28 transformer layers and the final choice across 151,936 vocabulary scores.

For the prefix `The native token of Solana is`, the program selected ID `35923`, the token ` SOL`. The independent WebAssembly reference matched every prediction score and all 3,927 intermediate checkpoint hashes.

The tradeoff is bandwidth. A single pass sends roughly a gigabyte of data, including protocol headers and signatures. A second output token requires another pass. This is a research prototype for local execution. We have no mainnet chat transaction to report.

## Private Agave validator

We started an isolated Agave 4.4.2 test validator with eight ticks per slot and deployed the 74,024-byte program through the standard loader. We checked the deployed bytes against the local build. The validator had no preloaded weight accounts or custom inference handler. A client outside the program prepared the input IDs and streamed authenticated model fragments from the pinned GGUF.

| Seven input tokens, one prediction | [Observed run](evidence/agave.json) |
| --- | ---: |
| Finalized job transactions | 269,664 |
| Ed25519 signatures on the job | 269,665 |
| Compute units, total | 62,916,873,455 |
| Peak compute units in a transaction | 1,287,678 |
| Bytes across serialized transactions | 1,051,566,890 |
| Largest transaction in bytes | 4,045 |
| Elapsed time including finalization | 891.241 s |
| Working account | 1,220,048 bytes |
| Refunded job deposit | 8.49242496 test SOL |
| Job fees | 1.348325 test SOL |

The 64-slot queue held 33 transactions for later processing. The job used 269,629 input records, 33 drain calls and two control transactions. The opening transaction required two signatures. The job totals exclude 76 deployment transactions and a separate program close. Deployment and closure cost a further 395,000 test lamports in fees, and the program account retained 1,141,440 test lamports. The private validator used a local rent schedule.

## LiteSVM controls

The seven-position control used a queue of 32, with one queued record and one drain call. The different queue depth and arrival order explain the difference in account size and transaction counts.

| Local test | Positions per pass | Transactions | Scores checked | Checkpoint hashes |
| --- | ---: | ---: | ---: | ---: |
| [Short input](evidence/verify2.json) | 2 | 263,466 | 151,936 | 1,122 |
| [Reordered input](evidence/verify7.json) | 7 | 269,632 | 151,936 | 3,927 |
| [Continue from the selected token](evidence/verifyfollow.json) | 1 then 2 | 525,698 | 303,872 | 1,683 |

The continuation instruction supplies only a cursor. The program appends its own previous winner. The client sends the embedding opening and weight fragments for the expanded sequence. The final predictions were `2701` and `374`. These tests use raw token prefixes with a maximum of eight positions. They do not demonstrate an unrestricted chat session.

In the seven-position run, the temporary job account used 1,097,168 bytes. The test harness held 7.63718016 test SOL in that account, returned it on closure and charged 1.348165 test SOL in simulated signature fees. The previous [CORE 59 comparison](../../docs/BENCHMARK.md) used about 1.11 GB of preloaded model accounts. The prompts and provisioning methods differ, so the transaction counts are not a speed comparison.

## Reproduce locally

Use Linux x86-64, Node.js 24, Python 3.12, solders 0.29.0 and cargo-build-sbf 4.5.0 with platform tools v1.53. Start at the repository root and supply the [pinned GGUF file](../../NOTICE.md). Allow approximately 1 GB of additional disk space per prepared schedule. The runner has no external RPC or wallet dependency.

```sh
export MODEL=/absolute/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
export RUN="$(mktemp -d)"
python3 -m venv .venv
. .venv/bin/activate
python -m pip install solders==0.29.0
cd experiments/stream60
python constants.py
cargo-build-sbf --tools-version v1.53 --sbf-out-dir "$RUN/build"
sha256sum "$RUN/build/solama_stream60.so"
python prepare.py "$MODEL" "$RUN" --positions 7
python session60.py "$RUN" 7 --window 32 --reorder
```

Compare the executable with [pins.json](pins.json). The tested program digest is `f059e6e574d5aeb745534eba8cd06d1038aebf67aa44877a9275363fe35d3762`. A different compiler can change this value. Run the following from the same directory for both controls and the regression suite.

```sh
python prepare.py "$MODEL" "$RUN" --positions 1
python prepare.py "$MODEL" "$RUN" --positions 2
python check60.py "$RUN" -v
python session60.py "$RUN" 2 --window 16
python session60.py "$RUN" 1 --window 16 --extra 1
```

## Replay the signed validator run

The [capture manifest](evidence/agave.json) contains the release digest, public addresses, measured balances and execution summary. Download [core60-receipts.jsonl.gz](https://github.com/solama-inference/solama-core/releases/download/v0.3.0/core60-receipts.jsonl.gz) into the prepared `$RUN` directory. Leave it compressed. Use the same executable and seven-position stream as above.

```sh
python audit.py "$RUN" "$RUN/core60-receipts.jsonl.gz" --replay
```

The offline verifier checks the file hash, reconstructs the original transactions from the pinned model, validates Ed25519 signatures and checks the sequence of results. With `--replay` it also executes every signed job transaction in LiteSVM and compares the program return bytes, compute units, fees and final balances. Leave off that option for the quicker signature and consistency check.

The capture preserves the submission order and slot numbers. Within each slot the verifier uses the program cursor to find a valid order for independent queue inserts. It disables recent-blockhash expiry during replay because the private validator has shut down. The original signatures remain mandatory.

Signatures authenticate the transaction inputs. Local replay tests the computation. Slot numbers, finalization and the deployment and shutdown measurements are observations from the private validator. The capture contains the job transactions only. It does not establish public consensus or provide a public explorer link.

## How the program consumes a model

1. The [layout builder](plan60.py) reads the hash-pinned GGUF and partitions tensors into quantization blocks. The [preparation tool](prepare.py) commits to the order by hashing each command together with the next digest. It also creates an embedding opening for each example token.
2. The [program](src/lib.rs) checks the selected embedding against a Merkle root. Each subsequent command must match the expected digest before it can alter model state. The program shares one weight fragment across all input positions.
3. The [matrix kernel](linear.rs) preserves partial row sums across transaction boundaries. The program computes running scores and resolves ties in vocabulary order. The terminal receipt includes the winning ID, its score bits, the cursor and the input digest.
4. The [runner](session60.py) verifies all results against recorded WebAssembly digests. Only the program chooses new IDs. Candidates waiting in the queue have not yet passed authentication. The program authenticates them when consumed.

## Measurement boundaries

The harness loads the executable into LiteSVM, credits a disposable test payer, and creates the working account through a signed instruction. It loads no model accounts. The GGUF, tokenizer and schedule preparation remain external. The program contains a small rotary table and hash commitments. It receives weight fragments through instruction data.

The v1 configuration requests 1,400,000 compute units and limits loaded account data to 8 MiB. The harness sets the same compute ceiling explicitly in LiteSVM. The largest recorded wire was 4,045 bytes. The test uses a fixed local blockhash and excludes program deployment, retries and network charges.

The included JSON files are test measurements and reference hashes. Run the decoder to verify its computation. Fresh disposable addresses change wire hashes. These experiments establish neither public consensus nor an end-user price.
