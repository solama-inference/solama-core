# CORE 62 · Verifying draft tokens in one pass

Can one transfer of the model weights produce more than one valid token? On a **local LiteSVM** run, the program verified a correct one-token proposal and returned two greedy winners in 266,421 signed transactions. The [sequential CORE 61 run](../compact61/evidence/verifyfollow.json) used 531,410 transactions to produce the same two tokens. All 303,872 float32 scores had matching SHA-256 digests.

**The correct proposal came from a known answer.** This measures an oracle best case. A wrong proposal still costs a full weight pass. Recovering the same two tokens after a miss took 532,840 transactions, slightly more than sequential decoding.

## Same prompt, same two output IDs

All three tests start with token 785, end with IDs 2701 and 374, use a 16-frame queue and allocate 139,744 bytes of temporary account data. None preload weight accounts.

| Recorded metric | [CORE 61 sequential](../compact61/evidence/verifyfollow.json) | [CORE 62 match](evidence/match.json) | [CORE 62 miss and recovery](evidence/recovery.json) |
| --- | ---: | ---: | ---: |
| Full passes | 2 | 1 | 2 |
| Signed transactions | 531,410 | 266,421 | 532,840 |
| Serialized bytes | 2,101,022,916 | 1,050,701,911 | 2,101,403,231 |
| Compute units | 29,963,690,332 | 20,757,313,108 | 40,083,390,234 |
| Peak CU per transaction | 985,333 | 985,337 | 985,337 |
| Output scores checked | 303,872 | 303,872 | 455,808 |

The oracle match used **49.87% fewer transactions** and **30.73% fewer total compute units**. Both comparisons exclude proposal generation, model preparation and program deployment. Throughput on a public network and average performance on unseen prompts remain unmeasured.

## What the program checks

The signed opening instruction specifies where the user input ends and the proposed continuation begins. The [program](src/lib.rs) streams the same quantized model fragments used by [CORE 61](../compact61). It evaluates the last prompt position and each proposed position with causal attention. Each prediction compares all 151,936 vocabulary scores.

The [acceptance rule](accept.rs) keeps matching proposals and the model's next winner. At the first mismatch, it keeps the model's correction and discards every prediction that depended on the rejected suffix. A stop token ends acceptance earlier. The returned sequence never includes unverified guesses.

| Additional test | Observation |
| --- | --- |
| [Incorrect proposal](evidence/miss.json) | Proposed 9867. The model returned 2701. The speculative winner 4128 was discarded. |
| [Explicit stop](evidence/stop.json) | A stop at 2701 retained only that ID even though the proposal matched. |
| [No proposal](evidence/control.json) | Reordered packets for the two-token prompt produced ID 4128. |
| [Six known proposals](evidence/phrase.json) | After “A blockchain”, the oracle supplied “ is a distributed ledger that records”. The decoder verified that sequence and added “ transactions”. It checked 1,063,552 scores in 275,000 transactions. |
| [Repeated suffix](evidence/repeat.json) | The prompt `1,1,1,` led to the proposed suffix `1,`. The program returned `1,1` after 274,996 transactions and 455,808 scores. |

The [repetition rule](repeat62.py) uses only the input IDs. It copies a repeated suffix without looking at model scores or reference predictions. Each of its three score vectors matched a separate sequential reference. This test covers one deliberately repetitive input and says little about ordinary text.

The [Lean proof](Accept62.lean) establishes bounds and greedy equivalence for the abstract acceptance rule, assuming correct per-prefix predictions. It does not verify the compiled Rust program, model arithmetic, ledger or deployment. The [Rust tests](check_accept.rs) compare the implementation with a sequential oracle across 8,192 mismatch and stop combinations.

## Reproduce locally

Keep the sibling `compact61` and `stream60` directories in place. Start at the repository root. The recorded setup uses Linux x86-64, Node.js 22, Python 3.12, solders 0.29.0, cargo-build-sbf 4.5.0 with platform tools v1.53, and the [pinned local GGUF](../../NOTICE.md). Each prepared schedule needs approximately 1 GB of disk. No wallet, public RPC or external inference API is involved.

Check the recorded summaries with Python alone. Rust and Lean run the rule-specific checks independently.

```sh
export RUN="$(mktemp -d)"
python3 experiments/draft62/verify62.py -v
rustc --edition 2021 --test experiments/draft62/check_accept.rs -o "$RUN/accept"
"$RUN/accept" --nocapture
lean +leanprover/lean4:v4.36.0 -DwarningAsError=true experiments/draft62/Accept62.lean
```

Build the program and regenerate the short schedule. The runner requires the executable hash in [pins.json](pins.json). The generated constants and packet layout are shared with CORE 61.

```sh
export MODEL=/absolute/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
python3 -m venv .venv
. .venv/bin/activate
python -m pip install solders==0.29.0
cd experiments/draft62
python ../compact61/constants.py
cargo-build-sbf --tools-version v1.53 --sbf-out-dir "$RUN/build"
sha256sum "$RUN/build/solama_stream62.so"
python ../compact61/prepare.py "$MODEL" "$RUN" --positions 2
python check62.py "$RUN" -v
python session62.py "$RUN" match
python session62.py "$RUN" miss
python session62.py "$RUN" miss --recover
python session62.py "$RUN" stop
python session62.py "$RUN" control --reorder
```

For the eight-position examples use the extended preparation script from this directory.

```sh
python prepare8.py "$MODEL" "$RUN"
python session62.py "$RUN" phrase
python session62.py "$RUN" repeat
```

To re-run the sequential comparison in the same environment, also prepare the single-position schedule.

```sh
cd ../compact61
cargo-build-sbf --tools-version v1.53 --sbf-out-dir "$RUN/build"
python prepare.py "$MODEL" "$RUN" --positions 1
python session61.py "$RUN" 1 --window 16 --extra 1
```

## Scope

The runner checks intermediate hashes and each score vector against recorded WebAssembly references. The model executes in the local VM. The host supplies tokenized inputs, untrusted proposals and authenticated weight fragments. Fresh test signers change the wire digest, and elapsed time varies by machine. A fixed local blockhash and a 1.4M CU ceiling are used. The implementation accepts at most eight total positions including proposals. These controlled tests do not establish mainnet execution, production chat performance or public fees.
