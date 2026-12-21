# AI2SEE · Semantic video retrieval

Search a collection of silent videos with a natural-language description. Each result identifies a clip and a time in seconds from the start of that clip.

Keep the source videos in a local `videos/` directory. The filename stem is the video ID.

## Setup

Use Python 3.11 in a virtual environment. The first run downloads the pretrained [OpenAI CLIP ViT-B/32 checkpoint](https://huggingface.co/openai/clip-vit-base-patch32).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
# For the tested CUDA 12.6 build on Linux
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

For CPU-only Linux, replace `cu126` with `cpu`. The program selects CUDA automatically when available and uses FP32 on CPU. The sample queries come from the AI2SEE Stage 1 and 2 packets. The clips are excerpts from [MEVA](https://mevadata.org/), distributed under CC BY 4.0. See [credits](CREDIT.txt) for the sources and edits.

## Sampling and storage

At 2 Hz, an event lasting several seconds has multiple chances to be retrieved. A shorter event can fall between samples. Sampling by presentation time keeps the spacing independent of frame rate. The index stores each actual timestamp relative to the first displayed frame.

Each sample gets a full-frame embedding, 15 overlapping tiles and a motion crop. All 17 views share a single timestamp and one JPEG preview. The local index stores normalised 512-dimensional vectors in FP16 and loads them as FP32 for ranking.

## Run

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

The second command accepts a JSON list of objects with `id` and `text`. It reads only the index, query file and model. It writes the strongest match per input in order and a labelled `contact_sheet.jpg` beside the JSON. To repeat a search with cached weights offline, set `HF_HUB_OFFLINE=1`.

Run the small regression suite with `python -m unittest -v`.

## Ranking

For a backpack on a bench, the pattern matters as much as the room. The 5 × 3 grid covers the edges and overlaps adjacent views. A tile spans a quarter of the width and four ninths of the height, roughly square on a 16:9 camera. Each view is resized to 224 × 224. The score is one third whole-frame cosine similarity and two thirds best tile similarity.

For an explicit “left of” or “right of” comparison I use the scene score alone. A crop can hide the far end of a row of chairs. For descriptions with a human subject followed by an English word ending in “ing”, I also score a square around the largest smoothed change in brightness between samples. The centre frame receives the larger of the grid score and the mean motion score over three consecutive samples from its clip.

These are heuristics. A camera pan can move the crop away from a person. English phrasing affects which rule fires. The score ranks evidence and has no probability calibration. A Stage 1 index still supports whole-frame search. Rebuild it to enable local views.

## Stage 2 · Four-clip baseline

The [Stage 1 report](https://github.com/anshu2k24/AI2SEE/blob/bb164494018b330b88816fd5e8f74e90b7adf2e5/README.md) covers the original two clips and the Q05 wording experiment. See the [verification log](AGENT_LOG.md) for both stages.

The [frozen Stage 1 code](https://github.com/anshu2k24/AI2SEE/tree/bb164494018b330b88816fd5e8f74e90b7adf2e5) ran over all four clips and all 13 queries before any edits. Adding two clips changed Q01 from the waiting room to a hallway and Q04 from a pink bench to gym seating.

For Q06 the baseline chose V4 at 52.5 s. There is a bag near the snack table. The camouflage backpack on the black bench is visible in V1, for example at 4 s. It occupies roughly 60 × 90 pixels in the original 1920 × 1080 frame, about 7 × 19 pixels in the square model input.

**Prediction.** Magnifying local regions should move a V1 frame above the V4 distractor for Q06. Overlap should keep items near crop borders visible. The risk is losing scene context on room and motion queries, so I retained a whole-frame score and checked Q01–Q05 on the same four clips.

[Frozen answers](results/stage2/baseline/answers.json) · [Top frames](results/stage2/baseline/contact_sheet.jpg)

## Results on the supplied clips

I could verify the requested evidence in 6 of 13 top frames from the baseline and 12 of 13 after the change. This is a manual review of the examples used during development. I checked nearby frames for actions and used the original resolution for small details.

[Side-by-side top frames](results/stage2/comparison.jpg) · [Q06 top three](results/stage2/backpack.jpg) · [Current answers](answers.json) · [Current contact sheet](contact_sheet.jpg)

| Query | Frozen → current (clip @ seconds) | Review |
| --- | --- | --- |
| Q01 · Waiting room | V4 @ 52 → V1 @ 28.5 | Rows of benches recovered |
| Q02 · Bus | V2 @ 19.5 → V2 @ 20 | Visible in both |
| Q03 · Cyclist | V2 @ 35 → V2 @ 38 | Still riding, closer to the right edge and less clearly framed |
| Q04 · Pink bench | V3 @ 10 → V1 @ 17 | Seated person by the window recovered |
| Q05 · Pedestrian | V2 @ 19.5 → V2 @ 54 | Walks left after the bus and cyclist pass |
| Q06 · Backpack | V4 @ 52.5 → V1 @ 28.5 | Camouflage bag on the black bench |
| Q07 · Hydrant | V2 @ 11 → V2 @ 28 | Small red hydrant on the left in both |
| Q08 · Dispensers | V3 @ 19 → V3 @ 12.5 | Silver dispensers by the bleachers in both |
| Q09 · Snacks | V4 @ 1 → V4 @ 58.5 | Orange packets on the table in both |
| Q10 · Red shirt | V3 @ 10 → V3 @ 10 | Person stands left of the full chair block |
| Q11 · Bending | V1 @ 33.5 → V4 @ 27 | Person bends over the bag in the hallway |
| Q12 · Reaching | V3 @ 39.5 → V3 @ 56.5 | Both miss the reach, visible around 43–46 s |
| Q13 · Getting up | V4 @ 1 → V4 @ 9 | Between sitting at 8.5 s and standing at 9.5 s |

### What changed the ranking

Q06 had a correct candidate at rank 2 in the baseline. After adding local views, all three highest scores went to V1. I tried grids with 4, 9 and 15 tiles. Four recovered the bag but put the waiting-room query in the gym. Fifteen also recovered the waiting room. I kept the preview grid for cost and used original pixels for the moving crop.

I tried several local weights on these examples. Increasing the tile weight from 0.60 to two thirds moved Q05 from the bus to the pedestrian. The ranking is sensitive to that choice. The system still scores the visual match without checking the order of earlier events.

The grid alone chose V1 at 27.5 s for Q11 and V4 at 43 s for Q13. The motion window recovered both actions. For Q10 it favoured a person walking through the chairs at 13.5 s. Keeping the full frame for explicit left/right comparisons restored the baseline result. Q12 shows the remaining problem. Being beside a table looks similar to reaching for a drink. A useful next check would compare hand-to-table distance across adjacent frames.

### Cost

Both runs used the RTX 3050 Laptop (6 GB), CLIP ViT-B/32 at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, FP16 inference and FP32 scoring. Both decoded 7,200 frames and sampled 480.

| Measurement | Frozen | Stage 2 |
| --- | ---: | ---: |
| Encoded views | 480 | 8,160 |
| Index including previews | 29,067,646 bytes | 36,440,446 bytes |
| Indexing | 8.654 s | 22.255 s |
| Mean warm query | 2.68 ms | 4.25 ms |
| Peak PyTorch allocation, index | 350.9 MiB | 434.3 MiB |
| Peak PyTorch allocation, search | 306.3 MiB | 321.4 MiB |

Indexing includes decoding through archive write, excluding model setup. Search uses one warm-up and times 13 queries individually from tokenisation to reading the winning row and score. It excludes startup and contact sheet generation. The runs also differ in batch size (32 → 64) and preprocessing. Stage 2 normalises pixels in batches on the GPU.

To repeat the baseline, run the frozen commit with the four clips and [combined queries](results/stage2/baseline/queries.json) in a separate working directory. Use distinct index and answer directories for each run.

## Stage 3 · Rejection experiment

The [submitted Stage 2 search](https://github.com/anshu2k24/AI2SEE/tree/aca75c291d33eb420c46da98dc763a2862869414) always picks a winner. I saved its [20 answers](results/stage3/baseline/answers.json) and [evidence](results/stage3/baseline/contact_sheet.jpg) before changing the decision rule. The [verification log](AGENT_LOG.md) records the calibration split.

### How the winner can be rejected

I kept the Stage 2 ranker and index fixed. A match needs a score of at least 0.23. I then split the request at the first location word and check any “wearing” phrase separately. For each phrase I compare its best view anywhere in the collection with its best view in the winning clip. A gap above 0.02 rejects the result. This catches cases where the object is in one clip and the location is in another. These comparisons use the full image and grid tiles, excluding the moving crop.

For an item with a single basic colour, I substitute the other colours in a fixed palette. If one beats the requested colour by more than 0.01 on the **same view** of the winning frame, I reject it. That view is the one that scored highest for the requested item. Using the same pixels keeps a different coloured object elsewhere in the frame from deciding the comparison.

### Calibration

I used six known positives (Q02, Q03, Q05, Q06, Q07, Q11) and [six extra descriptions](results/stage3/negatives.json) with an incorrect colour, subject or location. The bus is white and the hydrant is red. The hoop is in the gym, where I saw no vending machine. The rider in the car park is on a bicycle. The black bench holds a bag. The extra descriptions are excluded from the 20-query evaluation.

| Rule on these 12 examples | Genuine kept | Absent rejected |
| --- | ---: | ---: |
| Always return a frame | 6/6 | 0/6 |
| Score ≥ 0.23 | 6/6 | 0/6 |
| Peak ≥ 1.5 standard deviations above the frame mean | 6/6 | 1/6 |
| Score plus clip agreement | 6/6 | 3/6 |
| Score, clip agreement and colour check | 6/6 | 5/6 |

I rounded down from the lowest genuine score (0.2365) and the smallest genuine standardised peak (1.505). The highest genuine clip gap was 0.0117 and the smallest of the three clear location conflicts was 0.0250. Colour alternatives gained at most 0.0032 on genuine examples and at least 0.0136 on the two wrong colours. I chose round margins inside those intervals and dropped the standardised peak because it added no rejections. The invented horse rider still matched the cyclist. The scene and the act of riding were both plausible.
