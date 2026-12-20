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

For CPU-only Linux, replace `cu126` with `cpu`. The program selects CUDA automatically when available and uses FP32 on CPU. The sample queries come from the AI2SEE Stage 1 packet. The clips are excerpts from [MEVA](https://mevadata.org/), distributed under CC BY 4.0. See [credits](CREDIT.txt) for the sources and edits.

## Sampling and storage

At 2 Hz, an event lasting several seconds has multiple chances to be retrieved. A shorter event can fall between samples. Sampling by presentation time keeps the spacing independent of frame rate. The index stores each actual timestamp relative to the first displayed frame.

Each sampled frame produces a 512-dimensional unit vector and a JPEG preview. The model sees the whole scene resized to a square so objects near the edges stay visible, at the cost of some distortion. Previews keep their original aspect ratio. A single NumPy archive holds both, with one independently readable JPEG per frame.

## Run

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

The second command accepts a JSON list of objects with `id` and `text`. It reads only the index, query file and model. It writes the strongest match per input in order and a labelled `contact_sheet.jpg` beside the JSON. To repeat a search with cached weights offline, set `HF_HUB_OFFLINE=1`.

The score is the cosine similarity between normalised CLIP text and image vectors. Exact matrix-vector search compares every frame across all clips. Stage 1 always returns the maximum, even when every candidate is weak. Ties go to the first frame in sorted file and timestamp order.

## What went wrong on Q05

On the two supplied clips, the CPU baseline selected the bus at 19.5 s for both Q02 and Q05. Q05 asks for a pedestrian after the bus and bicycle are gone. The model scores single images, so it has no record of which events came earlier.

I tested whether mentioning the vehicles pulled retrieval toward the bus. I held the FP32 index fixed and changed just the text.

| Variation on Q05 | Top result | Visible evidence |
| --- | --- | --- |
| Original query | V2 at 19.5 s | White bus |
| Change “after” to “before” | V2 at 19.5 s | Same bus |
| Replace “the bus and bicycle” with “the vehicles” | V2 at 57.5 s | Pedestrian at left |
| Remove the entire “after …” clause | V1 at 32 s | Indoor waiting area |

The vehicle names seem to help identify the scene while also rewarding frames where those vehicles are visible. Deleting the whole clause loses that scene cue. This is one example. A follow-up experiment would rank the requested action and its reference events separately, then compare their timestamps within each clip.

## Measurements

CLIP ViT-B/32, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Both clips contain 1,800 frames each. The decoder reads 3,600 frames and the vision encoder sees 240 in batches of up to 32. The index includes JPEG previews. The embedding matrix alone occupies 480 KiB.

| Device | Precision | Index size (bytes) | Indexing (s) | Mean warm search (ms/query) |
| --- | --- | ---: | ---: | ---: |
| CPU, 6 OpenMP threads | FP32 | 15,544,795 | 15.724 | 14.25 |
| RTX 3050 Laptop, 6 GB | FP16 | 15,544,795 | 5.194 | 2.63 |

The checked-in results use the GPU run. Peak PyTorch tensor allocation was 350.9 MiB during indexing and 305.8 MiB during search. Both runs chose the same five timestamps. The largest score difference was 0.000243. Image and text encoding use FP16 on the GPU, followed by FP32 normalisation and scoring.

Indexing covers decoding, preprocessing, encoding and writing the archive after model setup. Query timing starts after loading the index and warming up once. It covers tokenisation, text encoding, exact search and reading the winning row and score back to the CPU. The mean covers five queries and excludes writing the JSON and sheet.

[Answers](answers.json) · [Contact sheet](contact_sheet.jpg) · [Verification](AGENT_LOG.md)

## Stage 2 · Four-clip baseline

I ran [the frozen Stage 1 code](https://github.com/anshu2k24/AI2SEE/tree/bb164494018b330b88816fd5e8f74e90b7adf2e5) over all four clips and all 13 queries before changing the pipeline. Adding two clips changed Q01 from the waiting room to a hallway and Q04 from a pink bench to gym seating.

For Q06 the baseline chose V4 at 52.5 s. There is a bag near the snack table. The camouflage backpack on the black bench is visible in V1, for example at 4 s. It occupies roughly 60 × 90 pixels in the original 1920 × 1080 frame, about 7 × 19 pixels in the square model input.

**Prediction.** Magnifying local regions should move a V1 frame above the V4 distractor for Q06. Overlap should keep items near crop borders visible. The risk is losing scene context on room and motion queries, so I will retain a whole-frame score and check Q01–Q05 on the same four clips.

[Frozen answers](results/stage2/baseline/answers.json) · [Top frames](results/stage2/baseline/contact_sheet.jpg)
