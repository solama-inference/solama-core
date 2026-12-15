# CORE 63 · Carrying context between model passes

A Solana program evaluated seven tokens, chose ` SOL`, and then continued with seven more input tokens to predict ` ETH`. The second pass used the previous prediction and restored attention state from the first seven positions. It reached 15 positions with only eight active lanes.

This was a **local LiteSVM experiment**. The two calls are raw text continuations. Both transferred a full model schedule. The benchmark tests whether the program can reuse earlier computation while checking the restored data.

## Recorded run

| [Two-pass benchmark](evidence/conversation.json) | Pass 1 | Pass 2 |
| --- | ---: | ---: |
| Additional user IDs | 7 | 7 |
| Previous winner consumed | — | 35923 |
| Positions evaluated in this pass | 7 | 8 |
| Cumulative positions | 7 | 15 |
| Restored key/value pairs | 0 | 196 |
| Signed frame transactions | 273,563 | 276,028 |
| Intermediate hashes checked | 3,143 | 3,592 |
| Vocabulary scores checked | 151,936 | 151,936 |
| Predicted ID | 35923 | 37742 |

The first input was `The native token of Solana is`. The second call added ` and the native token of Ethereum is`. The program inserted the first winner from its own state. Both output vectors matched the recorded [WebAssembly reference](evidence/reference.json) by SHA-256.

Opening the account, continuing and closing added three transactions. The complete run used **549,594 signed transactions**, 2,106,217,216 serialized bytes and 135,047,949,344 compute units. Peak consumption reached 1,016,547 CU in one transaction. The temporary account occupied 355,200 bytes and returned its deposit on closure. The recorded run took 318.84 seconds. These measurements exclude model preparation, program deployment and network traffic.

### What the client must retain

At each layer, the client saves 2,048 bytes of keys and values per position from the program account. The program stores their SHA-256 digests by layer and absolute position. For each subsequent pass the client sends those bytes back one layer at a time.

The first pass produced 196 pairs across 28 layers. During the second pass the runner tested a changed byte, a valid pair for a different position and a valid pair for another layer. The program rejected all three and preserved the job state. Those negative controls ran on copies of the active job and are excluded from the benchmark totals.

A commitment cannot recover a missing pair. The client must retain the exported pairs or recompute them by replaying the relevant inputs. The current implementation supports 16 absolute positions, up to eight newly evaluated positions per pass and one next-token prediction per pass. See the [state layout and frame protocol](PROTOCOL.md).

## Reproduction

Start from the repository root. Keep the sibling `compact61` and `stream60` directories in place. The recorded build uses Linux x86-64, Python 3.12, Node.js 22, solders 0.29.0, cargo-build-sbf 4.5.0 and platform tools v1.53. Supply the [pinned local model](../../NOTICE.md). No RPC or wallet is required.

Check the recorded comparison with the Python standard library.

```sh
python3 experiments/context63/verify63.py -v
```

To execute the signed program, allow about 2 GB of extra space for the seven- and eight-position schedules. Use an empty run directory outside the repository.

```sh
export MODEL=/absolute/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
export RUN="$(mktemp -d)"
python3 -m venv .venv
. .venv/bin/activate
python -m pip install solders==0.29.0
cd experiments/context63
python constants.py
cargo-build-sbf --tools-version v1.53 --sbf-out-dir "$RUN/build"
sha256sum "$RUN/build/solama_stream63.so"
rustc --edition 2021 --test test-attention.rs -o "$RUN/attention"
"$RUN/attention"
python check63.py "$RUN" -v
python prepare.py "$MODEL" "$RUN"
python session63.py "$RUN" --smoke
python session63.py "$RUN"
```

The runner requires the [pinned executable hash](pins.json). The Rust tests compare 100 splits of attention history and check all 16 rotary positions. The short signed Python tests use a synthetic restore checkpoint to isolate cache handling. The smoke test computes one layer and closes the partial session. The full run captures every pair from program execution and compares all checkpoints and score digests.

### Same continuation, different history

The country controls isolate the earlier context. Only the final token of the initial prompt changed. In both runs the program chose ID 374, ` is`. The next signed continuation supplied **zero new user tokens**. Both runs evaluated that same ID with different restored histories.

| Initial prompt | First prediction | Next prediction | Signed transactions |
| --- | --- | --- | ---: |
| [The capital city of France](evidence/france.json) | ` is` | ` Paris` | 535,837 |
| [The capital city of Japan](evidence/japan.json) | ` is` | ` Tokyo` | 535,837 |

In each run the client restored 140 key/value pairs from five earlier positions across 28 layers. Both predictions matched the corresponding sequential reference traces for [France](evidence/france-reference.json) and [Japan](evidence/japan-reference.json). These cases test context reuse across two predictions on short prompts.

```sh
python prepare.py "$MODEL" "$RUN" --positions 1 5
python session63.py "$RUN" --case france
python session63.py "$RUN" --case japan
```

The harness uses disposable test signers, a fixed blockhash and a 1.4M CU transaction ceiling. New signers change the transaction digest. Timings depend on the host. The recorded JSON contains summaries and reference hashes. Local execution does not establish public consensus or mainnet cost.
