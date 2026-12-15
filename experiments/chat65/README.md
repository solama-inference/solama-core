# CORE 65 · Two-turn recall in a Solana program

Changing one digit in an earlier message changed the program's answer to an identical follow-up. In two signed **local LiteSVM** runs, Qwen2.5-1.5B-Instruct recalled each digit and produced the same four token IDs as its sequential WebAssembly reference.

| Message | [Dialogue 7](evidence/dialog7.json) | [Dialogue 9](evidence/dialog9.json) |
| --- | --- | --- |
| User | My number is 7. Reply OK. | My number is 9. Reply OK. |
| Assistant | OK | OK |
| User | What was my number? Digits only. | What was my number? Digits only. |
| Assistant | 7 | 9 |

Each dialogue processed 38 input positions in eight passes. Each reply had one visible token and an end-of-turn marker. This controlled pair tests context reuse over a turn boundary. It provides little evidence about open-ended conversation.

## Recorded execution

| Metric | [Dialogue 7](evidence/chat7.json) | [Dialogue 9](evidence/chat9.json) |
| --- | ---: | ---: |
| Signed local transactions | 1,995,479 | 1,995,479 |
| Serialized bytes | 7,611,347,957 | 7,611,347,957 |
| Total compute units | 348,624,868,103 | 348,628,357,084 |
| Peak compute units per transaction | 1,009,486 | 1,009,254 |
| Elapsed seconds | 1,051.107 | 1,051.573 |

Each run checked 17,062 intermediate hashes and four complete score vectors covering 607,744 float32 values. Each 496,512-byte job returned its 3.4566144 test SOL deposit at close. The local fee meter charged 9.9774 test SOL per dialogue. These measurements exclude model preparation, deployment and network transmission. The transaction volume remains impractical for public chat.

## How the passes work

The program supports 64 absolute positions and eight active positions per pass. A **prefill** pass processes a prompt fragment through all 28 layers and stops at a pinned hash before the output head. A **prediction** pass additionally computes all 151,936 vocabulary scores. On continuation, the program inserts its previous winner exactly once. Prefill produces no winner to insert.

The client sends token IDs, embedding proofs and authenticated model pages. It copies key/value pairs out of the job account before the program reuses each lane. For later passes the client restores those pairs, one layer at a time. The program checks each pair against its saved SHA-256 commitment. The client must retain the exported pairs to continue.

| Pass | Operation | New positions | Total positions | Frame transactions |
| ---: | --- | ---: | ---: | ---: |
| 1 | Prefill first message | 8 | 8 | 224,344 |
| 2 | Prefill first message | 8 | 16 | 225,576 |
| 3 | Predict acknowledgement | 1 | 17 | 266,613 |
| 4 | Predict turn end | 1 | 18 | 266,641 |
| 5 | Consume turn end and prefill follow-up | 8 | 26 | 234,256 |
| 6 | Prefill follow-up | 8 | 34 | 235,824 |
| 7 | Predict recalled digit | 3 | 37 | 274,343 |
| 8 | Predict turn end | 1 | 38 | 267,873 |

The schedule requires 1,995,470 frame transactions and nine control transactions. Four prefill passes skip 202,592 output frames in total compared with evaluating the output head at every boundary. This is a calculated difference for the same eight passes. Each pass still streams the transformer weights.

## Check the records

Run from the repository root with Python 3.12. The following command uses only the standard library. It checks the [reference digests](pins.json), published summary hashes, ChatML prefixes, winner feedback, frame counts, fee accounting and closing commitments. The summaries record a digest of signed messages. Checking the raw signatures would require the original messages, which are excluded.

```sh
python3 experiments/chat65/verify65.py -v
```

## Reproduce locally

Keep the sibling `context63`, `compact61` and `stream60` experiments in place. The recorded environment uses Linux x86-64, Node.js 22, Python 3.12, solders 0.29.0, cargo-build-sbf 4.5.0 and platform tools v1.53. Set `MODEL` to the [pinned local GGUF](../../NOTICE.md). Allow about 3 GB of extra space for the one-, three- and eight-position schedules. Preparation checks the model hash, schedule roots, prefill boundary and 22 embedding proofs.

```sh
export MODEL=/absolute/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
export RUN="$(mktemp -d)"
python3 -m venv .venv
. .venv/bin/activate
python -m pip install solders==0.29.0
cd experiments/chat65
python constants.py
cargo test --locked
cargo-build-sbf --tools-version v1.53 --sbf-out-dir "$RUN/build"
python check65.py "$RUN" -v
python prepare.py "$MODEL" "$RUN"
python session65.py "$RUN" 7 --smoke
python session65.py "$RUN" 7
python session65.py "$RUN" 9
```

The Rust tests cover 484 splits of causal attention and all 64 rotary positions. The short protocol tests seed selected intermediate states in disposable LiteSVM instances. The smoke run checks the first 10,001 frames and aborts. The two full runs start from empty jobs and obtain every cached pair from program execution.

The local harness uses disposable signers, synthetic funds, a fixed blockhash, a 16-frame queue and a 1.4M CU ceiling. It checks the pinned executable before sending any frames. Execution requires no RPC or wallet. Signatures and timing vary across runs. The published references include intermediate digests and score-vector hashes. Reproducing the computations requires the pinned weights and runtime.
