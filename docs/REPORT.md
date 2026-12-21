# Stage 4 · Repeated video search

[Stage 3 run](../results/stage4/stage3.json) · [Final answers](../answers.json) · [Evidence sheet](../contact_sheet.jpg) · [Agent log](AGENT_LOG.md#stage-4)

## Finding the requested event

In “After A, show B”, A sets a time constraint and B supplies the timestamp. Both descriptions are scored within each clip. Only times strictly on the requested side of the reference peak qualify. Appearances use the first sample within 0.01 of the peak and departures use the last. All requested departures must precede the target. The target contributes 75% of the score and reference evidence 25%.

| Query | Stage 3 | Stage 4 | Evidence in the footage |
| --- | --- | --- | --- |
| Q21 | V2, 35.5 s | V2, 48.5 s | A pedestrian has cleared the left edge of the red SUV. |
| Q22 | V2, 21.5 s | V2, 19.5 s | The bus overlaps the orange lift. The cyclist enters around 28 s. |
| Q23 | Rejected | V4, 39 s | The customer bends over the bag at 27 s and later wears it at the counter. |
| Q24 | V3, 56.5 s | V3, 50 s | The first person reaches the table around 42.5 s. The second is walking across the court. |

**Q21.** At 35.5 s the rider is in the right position but is on a bicycle. Scoring the whole scene alone preserved the SUV and lost the distinction between riding and walking. Combining the scene with the subject description recovered the walker at 48.5 s.

**Q23.** Splitting at “after” left an empty target when the request began with that word. Verification rejected the 52 s candidate. Parsing the leading clause separately recovered the order. The code does not track identity through occlusion.

Tile activity helped localise brief reaches. Q12 moved from 56.5 to 44.5 s in V3, and Q19 from 52 to 51.5 s in V4. The latter shows the hands meeting. Motion verification rejected Q14. Location scoring recovered the sign in Q15. These examples informed development. The English rules, near-peak boundaries and fixed-camera assumptions can fail on other footage.

## One change to repeated search

Codex proposed batching ranking and verification text in one encoder call. The final version keeps this change because the evidence stayed the same and latency fell. Both modes used identical temporal logic and one shared index on the RTX 3050 Laptop (6 GB). Decoding, feature extraction and writing 480 samples at 2 Hz took **21.603 s** and **36,440,446 bytes**. Each sample has 17 views. No indexing settings changed.

| Text encoding | Cold first result | Warm median | Warm p95 |
| --- | ---: | ---: | ---: |
| [Separate calls](../results/stage4/separate/timings.json) | 2.634 s | 5.93 ms | 8.89 ms |
| [One batch](../results/stage4/batched/timings.json) | 2.525 s | 3.64 ms | 5.41 ms |

Each mode started in a fresh process with cached weights. Cold time starts before library imports and ends at the first answer. After one full warm-up pass, I timed five passes of 24 queries individually, synchronizing CUDA around each measurement. The model, tokenizer and index stayed resident. Text features, scoring and verification ran every time. No embeddings of prior queries or answers were cached. Timing excludes file output and rendering.

Median latency fell **39%**. The [control](../results/stage4/separate/answers.json) and final run agreed on all 24 decisions and every returned clip and timestamp. FP16 batching changed scores by at most 0.000189. A close tie could still change on other inputs.
