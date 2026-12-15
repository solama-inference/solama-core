# SOLAMA CORE research history

Can an ordinary Solana program generate a reply from a billion-parameter model and carry the conversation into a second turn at a practical cost?

**CORE 51 demonstrated the computation on a private validator. Cost remains the open question.** Two short replies required 289,422 transactions. The faster chat prototype uses a modified execution engine that standard Solana validators do not provide.

Solana mainnet holds the model archive. Every inference experiment below ran locally. Archive signatures identify the published data. They provide no evidence of where a reply was computed.

## What ran where

| Experiment | Where the model ran | What the result establishes |
| --- | --- | --- |
| CORE 51 | Solana program bytecode (sBPF) on a private Agave validator | The program computed all 28 V3 layers and chose the output tokens across two turns. |
| CORE 52 and 58 | A custom native handler in a local copy of Agave | The modified engine could run and replay signed conversations on one machine. |
| CORE 53–57 | A mix of local model execution, proof generation and Solana verifier programs | Each check covers a particular claim, from a token ranking to a disputed computation step. |
| CORE 59 | Optimized sBPF in LiteSVM and a shorter validator run | Larger pages and integer arithmetic reduce the number of signed instructions. |
| CORE 60 | Streaming sBPF decoder | The program accepts authenticated weight fragments inside transactions and processes all input positions together. |
| CORE 61 | Compact sBPF decoder | Reusing temporary memory reduces the job account size. The transfer cost remains. |
| CORE 62 | Speculative decoding in LiteSVM | A model pass can validate multiple proposals. A mismatch can cost more than sequential generation. |
| CORE 63 | Authenticated attention state in LiteSVM | The program consumes its previous prediction and checks earlier keys and values against commitments it made itself. |
| CORE 64 | Three steps in LiteSVM and the first step on private Agave | Each session keeps its own history and vocabulary scores. The weight stream serves all four. |
| CORE 65 and 66 | Two controlled conversations per schedule in local LiteSVM | Changing an earlier digit changes the answer to the same follow-up. A wider prompt pass reduces the number of times the client sends the model. |
| CORE 67 | Matched local LiteSVM dialogues | Integer arithmetic and fewer attention continuations reduce the compute meter while preserving the predictions. |

The following milestones are selected experiments. CORE numbers identify research iterations. V1, V2 and V3 identify model generations.

## From small models to signed inputs

**CORE 10 · A small decoder.** A purpose-built 43,784-parameter network generated up to nine words in a single local transaction after setup. It covered 30 Solana topics. This gave us a way to measure the cost of a complete prediction loop in a small program.

**CORE 12, 24 and 36 · Reconstructing V1.** We authenticated 6,630 archived messages and recovered 3,179,904 half-precision parameters. We converted them to a deterministic integer model and compared the program's intermediate states with a separate JavaScript implementation. The prompt `A` continued as ` language model`.

A second implementation used a CPU to produce proofs of V1 computation. CORE 36 verified six linked Groth16 proofs in one local transaction for the completion `A val` → `idator r`. The prover performed the neural computation before submitting the transaction.

**CORE 37–39 · Binding a V2 question to its features.** CORE 37 ranked 30 topics from 576 numbers supplied by the client. The V2 encoder ran outside the program. A valid signature could still pair a question with another question's features.

CORE 38 committed to a fixed set of 64 question and feature pairs. In LiteSVM, a local Solana simulator, it accepted all 64 original pairs and rejected all 4,032 mismatches. This measured input consistency. A separate, smaller classifier in CORE 39 accepted short text directly and either selected a reference answer or declined.

**CORE 40 · Character generation.** A separate 411,648-parameter network embedded its weights in the program. Across 32 finalized transactions on a private validator it generated 7,377 characters, including six 512-character completions. Peak usage reached 1,374,294 compute units in one transaction. Python and JavaScript implementations reproduced every character. These numbers apply to the small character model alone.

## V3 execution in a Solana program

**CORE 41–49 · Getting the weights to the computation.** A Solana program cannot look up arbitrary historical transactions while answering a prompt. We tested preloaded weight accounts, streaming authenticated pages into a reusable buffer, and sharing a weight stream across several prompts.

CORE 48 ran all 28 layers of Qwen2.5-1.5B-Instruct in LiteSVM. Given `The native token of Solana is`, it selected ` SOL`. All 151,936 scores matched the browser reference byte for byte. The run took 1,035,986 signed transactions, including weight transfers. CORE 49 reused a stream across 16 different requests to study how batching changes the cost per request.

**CORE 51 · Two turns on a private validator.** We moved the weights into 1,348 reusable accounts at genesis. The host converted text to token IDs and scheduled instructions. The sBPF program authenticated the weight pages, computed the transformer layers, retained attention state and chose each output token.

In a separate comparison on the same two-token prompt, `Deep learning`, preloading the weights reduced calls from 282,707 to 21,783. All 151,936 scores matched. Preloading moved the cost of getting weights into accounts outside the measured job.

The two-turn test checked whether a second message could use information from the first. The [signed inputs](../fixtures/dialog.json) and [token sequences](../benchmarks/dialog.json) let readers inspect the complete experiment.

The program evaluated 27 positions and made six predictions, including two stop tokens. An independent WebAssembly implementation matched all **911,616 scores** and **15,147 checkpoint hashes**. The comparison checked the recorded computation. We did not replay this entire dialogue in a second Solana VM.

| Measurement | Recorded value |
| --- | ---: |
| Job transactions | 289,422 |
| Elapsed time | 1,730.387 seconds |
| Transaction fees | 1.447115 test SOL |
| Temporary session balance | 12.6722112 test SOL |
| Preloaded weight account balances | 7,739.42500992 test SOL |

The validator used eight ticks per slot. The job excluded provisioning the program and weight accounts. Account balances and consumed fees are separate. These local figures cannot establish a mainnet price or latency.

## The faster chat prototype

**CORE 50, 52 and 58 · Changing the execution environment.** CORE 50 ran V3 on a local GPU and recorded a digest of each exchange in a local Solana VM. CORE 52 integrated the model directly into a modified Agave transaction handler. It loaded the model from a local file.

On the same two-turn input as CORE 51, CORE 52 produced the same six token IDs in three signed transactions including closure. The median warm run took 0.321 seconds. It ran in one process and bypassed the separate validator, RPC and recording path used by CORE 51. That timing cannot predict performance on standard validators. An ordinary program deployment cannot install this native handler.

CORE 58 added a chat interface with batches of up to 16 predicted tokens, inspectable receipts and session replay. The browser checks signed inputs and transcript linkage. Replay runs the same local engine again. Neither a receipt nor a successful replay establishes mainnet execution.

## What verification can establish

| Milestone | Check | Limit |
| --- | --- | --- |
| CORE 45 | Full replay caught a substituted model state signed by two test keys. | Both signatures were valid. Signatures alone cannot establish computational correctness. |
| CORE 48 | A Lean theorem showed that splitting a ranked list into pages preserves the winning candidate and tie rule. | The theorem assumes ordered integer ranks and excludes the transformer arithmetic. |
| CORE 53–54 | A local verifier checked 205 recorded token choices against registered rankings in 41 batches. Each full batch used a 4,096-byte signed transaction. | The verifier trusts the registered commitments. The check cannot establish how the scores were computed. |
| CORE 55 | A five-token prompt passed through all 28 layers. Full replay checked 2,805 checkpoints and 151,936 scores for the next token. | This was a recorded LiteSVM case. Repeating the calculation requires access to the model. |
| CORE 56–57 | Two test signers narrowed a disagreement to one step. The program recomputed it from supplied evidence. A follow-up simulation tested a smaller evidence format. | The same harness controlled both signers. Disputes require an informed challenger and available evidence. A timeout can leave a result unverified. |

The **4.91008512 test SOL** returned in one CORE 56 run funded temporary storage for a disputed output score. That run consumed 0.000975 test SOL in transaction fees across 193 transactions. It excluded model computation. Neither amount estimates the cost of deploying V3 or generating a reply.

## CORE 59 · Returning to ordinary Solana bytecode

We optimized the V3 arithmetic and changed the weight page layout. Two comparable LiteSVM runs used 289,422 and 222,894 transactions. The scores and intermediate checkpoint hashes still matched the independent reference. This is a 22.99% reduction for the fixed dialogue. The [comparison](BENCHMARK.md) separates these results from a shorter run on a private Agave validator.

## CORE 60 · Feeding the decoder through transaction instructions

The [streaming experiment](../experiments/stream60) combines weight delivery with model computation. A bounded queue tolerates reordered arrivals. The program authenticates a fragment when it consumes it, then updates the working account. The tests include two separate inputs and a continuation in which the program consumes its own previous prediction.

The seven-position experiment used 269,632 signed transactions with zero preloaded model accounts in LiteSVM. The data-transfer cost returns for each new prediction. Earlier streaming experiments separated data uploads from subsequent compute calls.

## CORE 61 · Reducing the temporary deposit

The [compact decoder](../experiments/compact61) computes 256 rows of the feed-forward block at a time. It consumes the resulting activations before moving on. In a matched seven-position LiteSVM test, the working account shrank from 1,097,168 to 343,184 bytes. Peak compute fell 23.46% and the number of transactions rose 1.46%. The output vector remained byte-identical.

## CORE 62 · Sharing one pass across candidate continuations

The [draft experiment](../experiments/draft62) distinguishes a proposed token from a program-computed winner. A matching proposal can save another pass. At the first mismatch, the program returns its own correction and ignores the rest of that branch. The signed two-token tests used 531,410 transactions sequentially, 266,421 with a known correct proposal and 532,840 with an incorrect proposal followed by recovery.

The [Lean theorem](../experiments/draft62/Accept62.lean) covers that acceptance rule assuming the model scores each prefix correctly. Testing the sBPF arithmetic, checking signed inputs and establishing ledger finality require separate evidence.

## CORE 63 · Testing what survives a continuation

The [context tests](../experiments/context63) pass prior attention vectors back to the program one layer at a time. Each supplied pair must match a digest at the expected layer and absolute token position. In the 15-position experiment the program restored 196 pairs, produced two predictions and matched 303,872 reference scores. The second pass still required another transfer of the model.

In the [paired control](../experiments/context63#same-continuation-different-history), the earlier country changed but the previous winner and continuation instruction remained the same. Every score matched the sequential reference. The client must retain or retrieve the original attention vectors. A digest can check a missing vector once it is supplied, but cannot reconstruct it.

## CORE 64 · When sharing a pass helps

We tested two ways of reusing one transfer. The [64-prompt study](../experiments/drafting-study) froze a prompt-copying rule before scoring. It helped repetitive text. On everyday questions, every attempted draft failed at its first token. Counting recovery increased the estimated transaction count by 0.055% across the 25 eligible questions.

The [batch experiment](../experiments/batch64) made no guesses. Each weight fragment served four independent prefixes. Reversing the order preserved each session's predictions. Replacing the last prompt left the other three sessions' scores unchanged. The same owner submitted the entire batch. Each run used local test balances.

The observed reduction from 3,186,160 signed transactions to 814,117 applies to the whole batch. Even after batching, the local program used more than three billion serialized bytes for twelve output tokens. Long replies remain expensive.

We deployed the same executable with the standard loader on a fresh loopback validator. All four prompts shared a single pass. The [first-step validator record](../experiments/batch64#replay-the-first-step-on-private-agave) includes 274,995 input instructions, 34 queue drains, one opening and one closure. The validator finalized 275,031 transactions in this job. The test used shortened slots and a single owner. It cannot predict public latency.

## CORE 65 and 66 · Recall across two messages

In the [eight-pass experiment](../experiments/chat65), the first message contained 17 token positions. The follow-up required 19 positions including the preceding end-of-turn marker. The program processed each prompt in three groups of at most eight positions and scored only the last group. Each reply also needed a separate step to generate the end marker.

In the [four-pass experiment](../experiments/wide66), a 19-position working area held an entire prompt. This removed four partial passes, saving 854,004 signed transactions per conversation. The working account grew from 496,512 to 808,912 bytes. Both versions processed the same 38 positions. Each produced matching digests for all four vocabulary vectors and passed 17,062 intermediate checks per dialogue.

These experiments start with no weight accounts. Each pass sends the required quantized model fragments again. CORE 51 instead used weight accounts supplied at genesis. The difference in setup and the different prompts prevent a direct comparison of per-conversation transaction counts.

## CORE 67 · Computation and transaction count move differently

The [paired comparison](../experiments/math67) keeps both conversations, packet streams and the size of the working account unchanged. Faster arithmetic reduced the work done inside each model pass. A revised attention schedule removed 21,840 continuation packets, totaling 4,892,160 bytes per dialogue. That is only about 0.12% of the original wire volume.

We compared the new exponential routine against the previous binary64 implementation on 553,648,128 binary32 inputs. Those comparisons test agreement with that implementation over the fast path and neighboring exponent ranges. Both end-to-end runs separately checked the vocabulary scores, intermediate states and refunds.

## Next experiments

1. **Reduce repeated work.** Test whether a verified prompt prefix can be shared across sessions. Count the creation, storage and validation costs of the shared state.
2. **Check equivalence.** Compare every predicted token, score and intermediate checkpoint. Test longer prompts and independent conversations to expose errors that a two-turn example can miss.
3. **Measure the full resource budget.** Include model provisioning, account balances, peak compute, signed transaction sizes, retries and elapsed time under representative validator settings. Report setup and per-conversation costs separately.
4. **Test verification independently.** Have separate operators generate and challenge fresh traces. Measure evidence availability, missed deadlines and account closure. Report which parts of each computation the verifier actually checks.

The practical target is a reproducible conversation on an unmodified validator with a measured end-to-end cost. No public deployment date or retail fee follows from the current experiments.
