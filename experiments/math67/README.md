# CORE 67 · Arithmetic and attention scheduling

This experiment keeps the [CORE 66](../wide66) model, 19 working positions, attention history, prompts and four-pass protocol fixed. It changes the arithmetic inside each pass and reduces the number of attention continuations. The test compares full vocabulary score arrays by SHA-256, so a matching visible answer alone cannot pass.

The two sequential references differ by one input token. The model should acknowledge the first message with `OK`, then recall [7](../chat65/evidence/dialog7.json) or [9](../chat65/evidence/dialog9.json) when the same follow-up arrives. Every visible answer is one token followed by an end-of-turn prediction. This is a narrow numerical regression test.

## Signed LiteSVM results

Both jobs returned the expected digit and ended each reply with token 151645. All eight score-vector digests matched their CORE 66 counterparts and the sequential WebAssembly traces. Across both jobs, total compute fell **32.36%** and signed transaction count fell **1.91%**.

| Run | CORE 66 CU | CORE 67 CU | CORE 67 peak CU | CORE 67 seconds |
| --- | ---: | ---: | ---: | ---: |
| [Dialogue 7](evidence/chat7.json) | 346,575,334,603 | 234,412,375,056 | 867,410 | 574.326 |
| [Dialogue 9](evidence/chat9.json) | 346,578,823,584 | 234,415,396,668 | 870,422 | 571.548 |

The two runs executed concurrently. Elapsed time covers the local signed job, including client-side checks. It excludes model preparation and program deployment. The combined result measures all arithmetic and scheduling changes together. It cannot attribute the CU difference to one kernel.

## Work per conversation

| Metric | CORE 66 | CORE 67 |
| --- | ---: | ---: |
| Signed transactions | 1,141,475 | 1,119,635 |
| Serialized transaction bytes | 4,225,710,829 | 4,220,818,669 |
| Test lamports charged | 5,707,380,000 | 5,598,180,000 |
| Deposit returned in test lamports | 5,630,918,400 | 5,630,918,400 |
| Intermediate hashes checked | 17,062 | 17,062 |
| Vocabulary scores checked by digest | 607,744 | 607,744 |
| Restored key/value pairs | 2,016 | 2,016 |

| Pass | Consumed positions | CORE 66 frames | CORE 67 frames | Fewer frames |
| --- | ---: | ---: | ---: | ---: |
| First user turn | 17 | 290,037 | 288,693 | 1,344 |
| Acknowledgement | 1 | 266,641 | 265,633 | 1,008 |
| Turn marker and follow-up | 19 | 316,919 | 298,775 | 18,144 |
| Recalled digit | 1 | 267,873 | 266,529 | 1,344 |
| **Total frames** | **38** | **1,141,470** | **1,119,630** | **21,840** |

Each job also uses a signed opening, three continuation requests and a close. Each removed attention frame carried a three-byte `ATT` instruction body and occupied 224 serialized bytes. Removing those frames saves 4,892,160 bytes of wire traffic. Both versions still send the same authenticated model pages.

## Changes under test

- [Packed dot products](src/dot.rs) reuse a centering correction for each activation group, pair Q6 terms and handle eligible integer scale products with explicit binary32 rounding.
- [Division and exponentiation](src/nonlinear.rs) use integer arithmetic for selected inputs. The exponential uses a fixed-point lookup and polynomial, with the earlier binary64 routine retained for values near a rounding boundary and for large magnitudes.
- [Attention](src/kernel.rs) allocates one frame per head pair at positions 0–11, two at 12–23, four at 24–39 and eight at 40–63. The previous schedule could require up to 16 frames. Six head pairs run in each of 28 layers.

## Independent checks and scope

The [host arithmetic tests](check_nonlinear.rs) compare 26,777,216 division pairs with ordinary binary32 division, treating any two NaNs as equivalent. They also compare 553,648,128 input patterns for exponentiation against the [previous binary64 implementation](reference_exp.rs), rounded to binary32. The exponential sweep includes both signs, every significand and biased exponents 101 through 133 inclusive. This covers the fixed-point branch and one adjacent exponent bin on each side. It establishes agreement with that reference over this domain. Mathematical correctness of the reference is a separate question.

The [native Rust tests](src/tests.rs) compare 4,096 Q4 and 4,096 Q6 blocks with scalar decoding and exercise 92,160 scale-product cases. They also cover 1,260 attention splits, rotary offsets, turn boundaries and capacity checks. These tests run on the host.

The [signed protocol checks](check67.py) cover 12 cases. The [attention probe](attention_check.py) seeds synthetic state in a fresh LiteSVM for each of 64 positions and three input patterns. It executes the final head pair of layer 27, checks receipt framing and compares all 876 attention-frame CU readings against the [recorded values](evidence/attention.json). The zero and uniform cases also check exact output digests. Mixed inputs exercise the compute path. Their outputs have no independent scalar comparison in this probe.

| Probe input | Positions | Attention frames | Peak CU | Peak position |
| --- | ---: | ---: | ---: | ---: |
| Zero | 64 | 292 | 713,594 | 11 |
| Mixed | 64 | 292 | 799,612 | 11 |
| Uniform | 64 | 292 | 694,906 | 11 |

The full dialogue harness begins with an empty job. It reads key/value pairs from the program account, checks the commitments and restores the bytes in later passes. It checks every available layer checkpoint, each full score vector and the closing receipt.

## Reproduce

Keep the sibling `wide66`, `chat65`, `context63`, `compact61` and `stream60` experiments in place. The baseline comparison and model preparation share those modules. Use Linux x86-64, Python 3.12, Node.js 22, solders 0.29.0, cargo-build-sbf 4.5.0 and platform tools **v1.53**. The host tests used rustc 1.100.1. The compiler pin and the original arithmetic fallback in the kernel preserve the measured executable.

Check both sets of recorded summaries from the repository root with the Python standard library. This reconstructs the expected pass boundaries and final receipt. Rerun the signed jobs below for an independent numerical check.

```sh
cd experiments/math67
python3 verify67.py -v
```

Build the pinned program and run the host and synthetic checks. No model, network connection to Solana or external wallet is needed for these checks.

```sh
export RUN="$(mktemp -d)"
python3 -m venv "$RUN/venv"
. "$RUN/venv/bin/activate"
python -m pip install solders==0.29.0
python pins67.py
cargo test --locked
rustc --edition 2021 -O -C overflow-checks=yes check_nonlinear.rs -o "$RUN/check-math"
"$RUN/check-math"
cargo-build-sbf --tools-version v1.53 --sbf-out-dir "$RUN/build"
sha256sum "$RUN/build/solama_stream67.so"
python check67.py "$RUN" -v
python attention_check.py "$RUN"
```

The [program pin](pins.json) is `2d0921388fbb9d76b5871b04d93c844a7a073224d86fa0ed9ad83373581e2686`. For signed inference, supply the [pinned local GGUF](../../NOTICE.md) and allow about 3 GB outside the checkout for the one-, 17- and 19-position streams and 22 embedding proofs. If the same run directory already contains the verified CORE 66 streams, reuse them.

```sh
export MODEL=/absolute/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
python ../wide66/prepare.py "$MODEL" "$RUN"
python session67.py "$RUN" 7 --smoke
python session67.py "$RUN" 9 --smoke
python session67.py "$RUN" 7 --compare
python session67.py "$RUN" 9 --compare
```

Each smoke test stops after 10,001 frames, aborts the job and verifies the account refund. The full `--compare` option requires every deterministic output and accounting field to match. Fresh disposable signers change the signed wire digest. Host load affects elapsed time. This is local LiteSVM work using synthetic lamports, a fixed blockhash, a 16-frame reorder window, a 4,096-byte wire ceiling and a 1.4M CU ceiling. No public network transaction, fee quote or real-time chat claim follows from these measurements.
