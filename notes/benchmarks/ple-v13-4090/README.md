# External PLE tables on Unbound v1.3

**Keep embedded IQ4_NL as the default.** Q8_0 was fastest on these 512-token answers. Its median long request finished 0.19 s sooner than external IQ4_NL, with higher draft acceptance and different answers. BF16 passed the most individual coding checks. Neither larger table showed a consistent quality gain across tasks. BF16 applies only to the embedding table. The model remains NVFP4.

[Method, hashes and commands](method.md) · [Identity evidence](identity.txt) · [Placement](placement.txt) · [Task results](quality.md)

[Phase 2 pack and identity checks](external-pack.md) · [BF16 in RAM versus direct reads](ram.md)

## Direct SSD comparison

December 13, 2026. One RTX 4090, 450 W, WSL2, tile build, DFlash 2, 8 draft tokens, 100% GPU expert placement. Six short and six long prompts per start, zero cached prompt tokens. Medians in tokens/s and seconds. These are the clean-prefixed runs after both downloads finished. Order was Q8_0, embedded, BF16, external IQ4_NL.

| Table | Short decode | Long decode | Long prefill | Long TTFT | Short total | Long total | Long draft acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Embedded IQ4_NL | 351.9 | 265.9 | 10,035 | 3.706 | 1.593 | 5.626 | 65.9% |
| External IQ4_NL | 351.5 | 265.4 | 10,064 | 3.695 | 1.586 | 5.615 | 65.9% |
| Q8_0 | 359.4 | 285.8 | 10,061 | 3.696 | 1.542 | 5.423 | 72.1% |
| BF16 | 349.3 | 271.4 | 10,042 | 3.703 | 1.597 | 5.573 | 69.1% |

[Request timings and response hashes](requests.csv) · [Medians and ranges](speed.csv)

Long decode ranged from 222–286 tok/s for external IQ4_NL, 260–333 for Q8_0 and 254–293 for BF16. Both larger tables changed every streaming answer relative to IQ4_NL. Different text changes how often speculative tokens match, so the Q8_0 result does not isolate row decoding cost. The first long prefill was slower across configurations, consistent with KV growth and cold rows. Repeated log bodies favor the row cache. The 36.9K inputs do not test the configured 262K ceiling.

## Memory and I/O

| Direct table | Startup s | Peak engine RSS through speed tests, GiB | Peak GPU MiB | Speed interval reads MiB |
|---|---:|---:|---:|---:|
| Embedded IQ4_NL | 31.26 | 8.84 | 21,938 | 187.6 |
| External IQ4_NL | 31.76 | 8.84 | 21,938 | 185.0 |
| Q8_0 | 32.87 | 9.09 | 21,930 | 178.7 |
| BF16 | 30.86 | 9.55 | 21,930 | 196.1 |

[Memory and I/O samples summarized by run](memory.csv). All direct starts placed 19.6 GiB of weights, with no full table preload. External descriptors confirmed O_DIRECT. File-backed memory and bounded row caches contribute to RSS. BF16 reached 9.67 GiB over its full run. The small GPU spread is within ordinary allocation variation. Direct-mode reads were far below table size and did not grow in proportion to row width because the reader fetches pages and caches rows.

RAM controls overlapped downloads. IQ4_NL took 43.48 s to start, peaked at 18.88 GiB RSS and decoded at 356.9/272.9 tok/s short/long. Q8_0 took 60.62 s, peaked at 28.41 GiB and decoded at 357.4/286.0. Both loaded exactly one page-locked table and matched their own direct answer hashes on all 12 prompts. No engine swap was observed. BF16 RAM was omitted given the 38.15 GiB preload plus engine and OS usage in a 50.98 GiB guest. The first embedded run also overlapped reader tests and peaked 386 MiB higher on the GPU than its clean repeat. Use the clean runs for comparisons.

## Output

| Table | Local tasks | Complete coding tasks | Individual code checks | Additional reasoning | Unnecessary calls ↓ |
|---|---:|---:|---:|---:|---:|
| IQ4_NL | 26/40 | 6/12 | 951/1,226 | 192/200 | 33/100 |
| Q8_0 | 25/40 | 7/12 | 978/1,226 | 194/200 | 37/100 |
| BF16 | 25/40 | 7/12 | 1,074/1,226 | 191/200 | 36/100 |

The 40 local tasks include the coding tasks. A fresh IQ4_NL repeat matched all 40 responses after excluding generated call IDs, and is counted once. The small paired differences and single attempts limit generalization. No tool action ran. See [quality details](quality.md) for scoring and the corrected clarification check.
