# CORE 63 · Reusing attention state across passes

The program keeps up to 16 absolute token positions. One pass evaluates 1–8 new positions and predicts a single next token. A continuation consumes the previous winner first, followed by the new user token IDs. The program supplies the winner from its own state.

CORE 63 keeps the CORE 61 model pages and arithmetic. Earlier positions supply authenticated keys and values to attention. Their embeddings, projections and feed-forward layers run only when those positions first enter the context. The client must still stream the model pages for each new pass.

## State layout

Let `C` be lane capacity from 1 to 8 and `W` be queue capacity from 1 to 128. Allocate exactly `66,560 + 28,400 × C + 3,840 × W` bytes. All multibyte fields use little-endian order. Offsets start at byte zero of the program-owned job account's data.

| Region | Start | Length in bytes |
| --- | ---: | ---: |
| Header | 0 | 1,024 |
| Layer parameters | 1,024 | 20,480 |
| Current lanes | 21,504 | 28,400 × C |
| Pair commitments | 21,504 + 28,400 × C | 14,336 |
| Previous positions for the current layer | 35,840 + 28,400 × C | 30,720 |
| Queue | 66,560 + 28,400 × C | 3,840 × W |

The header stores the global cursor at offset 72, pass end at 76, current lane count at 96, absolute token IDs at 112 and previous position count at 176. Each value occupies four bytes. The token array has 16 entries. The tag is `SLMA0063`.

### Capturing a pair

After the final stage 8 receipt for the last current lane in a layer, read each new lane from the job account. Use the executed receipt index to synchronize. A submitted or queued request may still be waiting for earlier records.

1. For zero-based lane `t`, read 2,048 bytes at `21,504 + 28,400 × t + 18,448`. The first 1,024 bytes contain 256 binary32 key coordinates after bias and rotation. The next 1,024 contain 256 value coordinates after bias.
2. Use those bytes directly. The program wrote their SHA-256 at `21,504 + 28,400 × C + 32 × (16 × layer + previous + t)`. The program selects this location by layer and absolute position.
3. Keep a copy indexed by layer and absolute position before the next layer overwrites the lane. The program retains only the digest for future passes. The host must keep the pairs available. A digest alone cannot reconstruct missing vectors.

The maximum previous history for a pass is 15 positions. One layer of scratch space holds those pairs. Current lane data stays separate. Attention visits all earlier positions in their original order before attending to the current lane. Rotation uses the absolute position.

## Instruction and receipt changes

All examples use unsigned 32-bit little-endian integers for cursors and token IDs. Instruction tags are one byte.

| Request | Encoding |
| --- | --- |
| Open | `0x00`, capacity byte, window byte, one or more token IDs |
| Frame | `0x01`, global cursor, frame body |
| Drain | `0x02`, global cursor |
| Close | `0x03` after the last completed pass |
| Continue | `0x04`, current cursor, zero or more additional user token IDs |
| Abort | `0x05` during an incomplete pass |
| Reset queue | `0x06`, current cursor |

Open and Continue return the selected CORE 61 schedule root. Continue requires a completed pass. For `P` previous positions and `N` new positions, require `P + N ≤ 16` and `1 ≤ N ≤ C`. The previous winner occupies one of the N lanes on continuation. The embedding proof for each new lane must match its stored ID.

The normal embedding and model frames retain their original order. The program requires two additional kinds of frame at deterministic boundaries. Neither advances the authenticated model-page hash chain. Both advance the global cursor.

| Frame body | When required | Receipt fields after the cursor |
| --- | --- | --- |
| ASCII `KV` followed by 2,048 raw pair bytes | After the last lane of stage 8 in each layer, once for every previous absolute position in ascending order | Layer, stage 23, previous absolute position, zero |
| ASCII `ATT` alone | Immediately after each stage 9 descriptor whose zero-based absolute position is at least 10 | Layer, stage 9, local lane, original last flag |

Each normal stage 9 descriptor covers two heads. At positions 10–15 the descriptor computes the first head and returns a zero last flag. The extra `ATT` frame computes the second head. Only the final head in a lane returns its stage hash. A mismatched pair fails with code 51. A malformed pair frame fails with 50. A missing or malformed deferred attention frame fails with 52.

The number of frame records per pass is

```text
N + model_records(N) + 28 × P + 168 × max(0, P + N − max(P, 10))
```

The 168 factor counts 28 layers and six two-head descriptors per lane. Queued replies and additional drain requests can increase the signed transaction count. A successful close returns the tag, winner ID, winning binary32 score bits, global cursor, SHA-256 of every consumed token ID in absolute order, and a final byte of 1. A newly predicted token enters that history only on the next pass.
