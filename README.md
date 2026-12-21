# AI2SEE · Semantic video retrieval

Ask for a moment in a collection of silent videos. The search returns a clip and timestamp, or `NOT_FOUND` when the evidence is weak or contradictory.

[![Silent preview. Click for the narrated demo. A white bus passes an orange lift before a cyclist appears.](docs/media/demo.gif)](https://cdn.jsdelivr.net/gh/anshu2k24/AI2SEE@b4d706babbae1bf61d50d5bca6cd68820721fb75/docs/media/demo.mp4)

[Watch with sound · MP4 · 31 s](https://cdn.jsdelivr.net/gh/anshu2k24/AI2SEE@b4d706babbae1bf61d50d5bca6cd68820721fb75/docs/media/demo.mp4) · [Download MP4](https://raw.githubusercontent.com/anshu2k24/AI2SEE/production/docs/media/demo.mp4) · [Run locally](#run-locally) · [24 answers](answers.json) · [Evidence sheet](contact_sheet.jpg) · [Short report](docs/REPORT.md)

## What does “before” mean to a search engine?

In the first experiment, swapping *after* for *before* returned the **same bus at 19.5 s**. The model could recognise a bus in a still image. It had no way to see what happened next.

For Q22 the search now scores two events separately. The **bus crossing in front of the lift** is the event to return. The **cyclist appearing** sets a cutoff in the same video.

![Measured similarities for Q22 in V2. The bus crossing wins at 19.5 seconds. Bus candidates from 31 seconds onward are excluded.](docs/media/order.png)

The cyclist is visible around 28 s. The first sample close to the model’s peak comes at 31 s. The bus at **V2 · 19.5 s** precedes both times. An event in that three-second gap could be misclassified.

## How it works

![Local videos pass through sampling and CLIP image encoding into an index. Text prompts are encoded together, compared with stored vectors, ordered within each clip and verified.](docs/media/architecture.png)

[CLIP](https://proceedings.mlr.press/v139/radford21a.html) represents text and images in the same vector space. That lets a new question search saved frames without decoding the videos again. On four one-minute clips, the index holds **480 timestamps × 17 views**. Scanning all 8,160 vectors directly keeps every candidate available for time and location checks.

| Stage | What went wrong | What changed |
| --- | --- | --- |
| [1 · Baseline](https://github.com/anshu2k24/AI2SEE/tree/bb164494018b330b88816fd5e8f74e90b7adf2e5) | Q05 found the bus instead of the pedestrian who came later. | Tested three rewrites to isolate the effect of vehicle names and event order. |
| [2 · Small objects](https://github.com/anshu2k24/AI2SEE/tree/aca75c291d33eb420c46da98dc763a2862869414) | The camouflage backpack shrank to about 7 × 19 pixels. | Overlapping crops recovered the [bag on the bench](results/stage2/backpack.jpg). The full frame preserves left/right relationships. |
| [3 · Rejection](results/stage3/README.md) | A white bus still ranked first for a yellow school bus. | Check the subject, location and competing colours before accepting the winner. Manual review improved from 13/20 to 16/20. |
| [4 · Timing](docs/REPORT.md) | Standing by the drinks looked like reaching for them. | Neighbouring frames located the reach at 44.5 s instead of 56.5 s. Separate event scores handle order. |

![In Stage 2, visible matches rose from 6 to 12 out of 13. Indexing took 8.65 seconds with full frames and 22.26 seconds with local views.](docs/media/views.png)

[Compare the selected frames](results/stage2/comparison.jpg) on the four development clips. The final run returned **20 matches and 4 rejections** across 24 public requests. Accuracy on unseen videos is unknown.

<details>
<summary><strong>Why CLIP ViT-B/32? What else would be worth testing?</strong></summary>

| Choice | Reason to try it | Cost or open question |
| --- | --- | --- |
| [ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/blob/main/config.json) · used | One frozen model can score arbitrary descriptions and individual frames. The full build peaked at 434.3 MiB of PyTorch allocations on a 6 GB laptop GPU. | At 224 × 224 each view has a 7 × 7 patch grid. Small details can disappear. |
| [ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16/blob/main/config.json) · untested | A 14 × 14 grid could preserve finer details. | Compare fewer crops against the current 17 views at the same indexing budget. |
| [X-CLIP](https://arxiv.org/abs/2208.02816) · untested | Cross-frame attention could help distinguish reaching from standing. | Test short windows around the best candidates and check whether the returned instant improves. |

Four, nine and fifteen tiles were tried with B/32. Four recovered the bag but lost the waiting room. Fifteen recovered both. The extra motion view helped with bending and rising. For Q10 it cropped out the chairs needed to judge position.

</details>

<details>
<summary><strong>Index format, scoring rules and thresholds</strong></summary>

- **Training and inference.** [CLIP pretraining (Figure 3)](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf#page=3) used symmetric cross-entropy to match images to captions and captions to images. This project keeps the weights frozen and computes cosine similarity as a dot product of unit vectors. It runs no training or loss calculation.
- **Sampling.** PyAV decodes in presentation order. Take the first frame at or after each 0.5 s boundary, recording actual elapsed time from the first displayed frame. This handles variable rates. Briefer events can fall between samples.
- **Views.** Fit the scene within 640 × 360. Cut a 5 × 3 overlapping grid, each tile ¼ width by 4/9 height. Centre a square of side 33% of the original short edge on the strongest change between consecutive 160 × 90 greyscale samples after a radius-6 box blur. Fall back to the centre.
- **Storage.** Resize each view to 224 × 224 with bicubic interpolation and apply CLIP normalisation in batches of 64. Save unit vectors as FP16 in `frames.npz` with shape `[N, 17, 512]`, clip IDs, times, model revision and one JPEG per sample. Score in FP32. [Pinned weights](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) must match the index.
- **Ranking.** The base score is `(scene + 2 × best tile) / 3` using cosine similarities. Eligible actions can take the larger of this and a three-sample mean motion score within one clip. Eligible reference actions average the two. Spatial comparisons use the whole frame. A comma-separated subject can contribute half the score and a short location phrase one third. Text is capped at 77 tokens.
- **Order.** Parse one before/after relation. For each reference use its peak, or the first/last sample within 0.01 of it for appearance/departure. Require target and reference support ≥ 0.21 and each reference peak within 0.04 of its best clip. Keep times strictly before all references or after all of them. Rank by `0.75 × target + 0.25 × mean reference peak`.
- **Contact.** For reaches and exchanges, choose the tile whose mean vector best matches the subject. Measure distance from its usual appearance. Add a bounded activity adjustment (−0.01 to +0.02) to neighbouring scores and cap their mean at the centre score + 0.02.
- **Rejection.** Reject an unsupported order, empty subject evidence, a final score below 0.23, a phrase gap above 0.04 across clips or a competing colour ahead by more than 0.01 on the same view. Selected motion verbs also require subject support at the winning time. The [calibration notes](results/stage3/README.md) explain the trade-offs.

Scores rank candidates and have no probability calibration. The English rules can miss complex phrasing, camera motion can distract the crop, and the system cannot track identity through occlusions or reliably separate repeated events.

</details>

## What made search faster?

On the **RTX 3050 Laptop GPU**, encoding ranking and verification prompts in one batch per request cut warm median latency by **39%**. Both runs agreed on every decision, clip and returned timestamp. The largest absolute score change was 0.000189.

![Warm median latency fell from 5.93 to 3.64 ms. The 95th percentile fell from 8.89 to 5.41 ms.](docs/media/latency.png)

The speedup depended on the device. In a separate CPU replay with four OpenMP threads and the same stored image vectors, median latency rose from 66.14 to 68.06 ms. All decisions and timestamps still agreed.

<details>
<summary><strong>Benchmark conditions and reproduction commands</strong></summary>

The Stage 4 build decoded 7,200 frames, sampled 480 and wrote 36,440,446 bytes in **21.603 s**, including feature extraction and disk writes after model setup. Both modes shared that index and the RTX 3050 Laptop GPU. The earlier Stage 2 chart reports a separate build.

Cold time includes imports, cached weight loading, index loading and the first answer. It was **2.634 s** for [separate calls](results/stage4/separate/timings.json) and **2.525 s** for [one batch](results/stage4/batched/timings.json). Each fresh process warmed up on all 24 requests, then timed each request individually over five passes with CUDA synchronisation. The model, tokenizer and index stayed resident. Every request repeated text encoding, ranking and verification. Timings exclude file output and rendering.

Run these after indexing.

```bash
python -m unittest -v
python -m benchmarks.benchmark --index index --queries queries.json --separate --out index/control
python -m benchmarks.benchmark --index index --queries queries.json --out index/batched
```

</details>

## Run locally

Use Python 3.11. Put your own MP4 files in `videos/`. Each filename without the extension becomes its video ID. The first run downloads the weights. On Linux use `cu126` for the tested CUDA build or replace it with `cpu` for CPU-only use.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

Search uses FP16 on CUDA or FP32 on CPU. With cached weights, set `HF_HUB_OFFLINE=1` to run offline. To keep the checked-in results intact, use `--out index/review/answers.json`.

[Queries](queries.json) are a JSON array of objects with `id` and `text`. Answers preserve input order. The [contact sheet](contact_sheet.jpg) shows the strongest candidates, with rejected ones labelled in orange.

```json
[
  {"id": "Q22", "status": "FOUND", "video_id": "V2", "time_s": 19.5, "score": 0.239356},
  {"id": "Q16", "status": "NOT_FOUND"}
]
```

## Where to look

| Folder | Contents |
| --- | --- |
| [retrieval/](retrieval/) | [Model](retrieval/model.py) · [Indexing](retrieval/indexing.py) · [Search](retrieval/search.py) · [Evidence checks](retrieval/evidence.py) · [Event order](retrieval/temporal.py) |
| [tests/](tests/) and [benchmarks/](benchmarks/) | 15 regression tests and the latency comparison |
| [results/](results/) | Frozen runs and measurements for [Stage 2](results/stage2/), [Stage 3](results/stage3/) and [Stage 4](results/stage4/) |
| [docs/](docs/) | [Report](docs/REPORT.md) · [AI assistance and verification](docs/AGENT_LOG.md) · [Demo and figures](docs/media/) |

AI2SEE provided the questions. The clips are excerpts of [MEVA](https://mevadata.org/) by Kitware and IARPA, shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Sources and edits](docs/CREDIT.txt) · [Changelog](CHANGELOG.md)

The demo uses original illustrations, measured scores and synthetic narration. The source videos stay local.

**Anshuman Pati** · [LinkedIn](https://www.linkedin.com/in/anshu2k24/) · [X](https://x.com/anshu2k24) · [GitHub](https://github.com/anshu2k24) · [anshu799pati@gmail.com](mailto:anshu799pati@gmail.com)
