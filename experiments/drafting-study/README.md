# Drafting from the prompt

Can repeated text reduce the number of weight passes in [CORE 62](../draft62)? We tested a two-token copy rule on 64 short raw prompts. **Repetition helped. Ordinary questions showed no benefit.** All four attempts on questions missed their first token. Those misses added 10,010 transactions to the estimated cost of the 25 eligible questions.

## Recompute the study

Run these commands from this directory with Node.js 22. The checks use built-in modules and the recorded transcripts. No install, network, wallet or model download is required.

```sh
node --test
node study.mjs
node study.mjs --rows
```

The tests verify file digests, regenerate proposals from the saved input IDs, compare every proposal with its sequential reference, and reconcile [the estimates](estimates.json) and [one signed run summary](copy-2.json). The last command prints every case, including skips and failed drafts.

## Coverage

| Prompt group | Total | Over 8 | Exactly 8 | No match in prompt | Attempted | Full hit | Partial hit | First miss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Questions | 32 | 7 | 3 | 18 | 4 | 0 | 0 | 4 |
| Copying and fields | 16 | 1 | 2 | 1 | 12 | 2 | 0 | 10 |
| Repetitions and patterns | 16 | 0 | 2 | 1 | 13 | 7 | 0 | 6 |
| **Total** | **64** | **8** | **7** | **20** | **29** | **9** | **0** | **20** |

The rule proposed 55 token IDs and matched 16. The eight-position limit includes the input and draft. Eight longer prompts were excluded from transaction estimates. Seven inputs occupied all eight positions and could produce one winner. Twenty inputs had room for a draft but no repeated suffix. Both groups without drafts use sequential decoding.

## Calculated transaction counts

The estimates include all 56 eligible prompts and the same 150 target tokens on both paths. Each prompt gets at most three outputs. These are schedule calculations across the group. Only the single case below ran through signed transactions for this study.

| Prompt group | Eligible | Sequential | With copy rule | Change |
| --- | ---: | ---: | ---: | ---: |
| Questions | 25 | 18,271,653 | 18,281,663 | +0.055% |
| Copying and fields | 15 | 11,197,562 | 10,134,768 | −9.491% |
| Repetitions and patterns | 16 | 11,461,124 | 8,214,105 | −28.331% |
| **Total** | **56** | **40,930,339** | **36,630,536** | **−10.505%** |

The [rule](rule.mjs) copies up to two IDs following the longest previous occurrence of the input suffix. Ties favor the nearest occurrence. The reference model receives only the original input. It picks the highest-scoring token at each step and stops at any ID of 151643 or higher.

The comparison credits only consecutive matches from the start. On a miss, the program keeps the model's winner for that position and discards the remaining speculative branch. A full match yields one more winner unless a stop ends the sequence. The calculation charges the entire first pass, then continues sequentially to the same target length. The 20 first-token misses cost an extra 55,770 transactions in total.

For a prefix of length `p` and `k` proposed IDs, one round costs `1 + (p + k) + records[p + k] + k` transactions. The terms cover open or continue, embeddings, the [CORE 61 schedule](../compact61/pins.json) indexed by position count, and extra normalizations. Each job closes once. Estimates assume in-order delivery, one extra signature at open, 5,000 test lamports per signature and no retries or queue drains.

## One signed local run

The [selection rule](protocol.md) picked the first case with two matching proposals. This intentionally favorable example tests the success path. It cannot predict average chat performance.

| `copy-2` | Result |
| --- | --- |
| Input | `"city: Lima\ncity:"` |
| Copied continuation | `" Lima\n"` |
| Greedy output | `" Lima\ncity"` · IDs 61953, 198, 8926 |
| Sequential baseline, calculated | 820,693 transactions |
| Signed LiteSVM run | 274,996 transactions · 195.445 seconds |
| Compute units | 74,341,337,524 total · 985,741 peak |
| Serialized traffic | 1,052,982,645 bytes · 4,045 maximum per transaction |
| Local accounting | 1.374985 test SOL fees · 2.15949312 test SOL deposit returned |

The run checked 3,592 intermediate hashes across eight positions. All three score-vector digests matched the sequential reference, covering 455,808 float32 scores. LiteSVM used a fixed local blockhash, a 16-frame queue, signature verification and an explicit 1.4M compute-unit ceiling. Timings and fees describe a local test with synthetic funds. Public network performance and costs remain unmeasured.

## Evidence and limits

The [frozen manifest](freeze.sha256) covers the plan, prompts, rule and rule tests. [Proposals](proposals.json) were saved before the sequential [reference pass](reference.jsonl). The reference records include token IDs and SHA-256 digests of each 151,936-element little-endian float32 score vector. The digests identify file contents. They carry no independent timestamp.

| SHA-256 input | Digest |
| --- | --- |
| Frozen manifest | `0b0d0466f72d462418375f7cece98cb0dda0ffbea1700d3bc9ec853631ff9caf` |
| Proposals | `ab2e5c86444565d726e4241186183c2b7c3e1108cc0d249cb0449e8a28cddde9` |
| Sequential reference | `d82571792c0f2315c70f0a4d4f25593dbc78bcc5e01e172bbbc4c44d01b02adb` |
| Qwen2.5-1.5B-Instruct Q4_K_M GGUF | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` |
| Reference WebAssembly | `cf1880ebe5736c38e8c2deff301ba8ee0010331070fc0861a45be25cda1fb100` |
| Tokenizer source, LF endings | `580e26926219bd7f9e6cf6fa593c8b120bc45fdd9efa4689d9019bc720c6a24d` |

The frozen files and transcripts are unchanged. The standalone checker embeds the eight published schedule lengths. The appendix excludes the path-dependent reference wrappers, model files and raw signed transactions. The checks establish transcript consistency. Independent verification of model execution or signatures would require the underlying runtimes and a fresh run.
