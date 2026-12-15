# Reproduce the two-turn dialogue

Use Linux x86-64 with Python 3.12, Node.js 24, cargo-build-sbf 4.5.0 and Solana platform tools v1.53. Allow several GiB of free RAM. The program is a research prototype. The harness uses an in-memory LiteSVM ledger with fresh test signers.

Obtain the [exact GGUF](../NOTICE.md) separately. The model stays on your machine. The build and dependency installation may download tooling. Execution needs no RPC endpoint.

```sh
export MODEL=/absolute/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
python3 -m venv .venv
. .venv/bin/activate
python -m pip install solders==0.29.0
python tools/layout.py "$MODEL"
cargo-build-sbf --manifest-path program/Cargo.toml --tools-version v1.53 --sbf-out-dir "$PWD/build"
python tools/run.py "$MODEL" build/solama_decode51.so --positions 1
python tools/run.py "$MODEL" build/solama_decode51.so
```

The first job checks one position and closes the account. The complete run consumes 27 positions. The host submits the two input sequences from [dialog.json](../benchmarks/dialog.json). The program picks each winner and carries the result into the following step. The driver checks the transcript, output hashes, peak compute, transaction fees and refund. A mismatch stops the test.

The [reference](../benchmarks/reference.json) contains comparison digests derived from an independent WebAssembly run. Each position commits to 561 ordered 32-byte hashes. Each prediction commits to 151,936 little-endian float32 scores. Only six positions request a prediction.

## Compare builds

Use a separate checkout of [v0.1.0](https://github.com/solama-inference/solama-core/tree/v0.1.0) for the original CORE 51 decoder. Run the same commands above in each checkout. Each program embeds its own schedule commitment. Keep the build output and Python runner together.

Run `sha256sum build/solama_decode51.so` on Linux. We measured the following hashes with the toolchain above. Different toolchains can change executable bytes.

| Version | SHA-256 |
| --- | --- |
| CORE 51 | `38fe93e3102fa1b3fb72ed96e08208ef7f99f539d6f327207ed6eaa3f5908875` |
| CORE 59 | `0314cf67a465b7817dfa4c1bacd41052686e01e14e941fe86e21ca8a0785d449` |

The arithmetic checks need a host Rust compiler and no model. They compare both helpers with native binary32 addition and multiplication across 56,777,216 input pairs each.

```sh
rustc --edition 2021 -O -C overflow-checks=yes tools/check_math.rs -o ./build/check-math
./build/check-math
```

The historical validator preloaded weight accounts at genesis. The LiteSVM runner prepares smaller accounts on demand from the same pinned file. Its timing excludes layout generation, program loading and public network overhead. The [capture verifier](../EVIDENCE.md) checks the original signed messages independently.
