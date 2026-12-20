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

I ran [the frozen Stage 1 code](https://github.com/anshu2k24/AI2SEE/tree/bb164494018b330b88816fd5e8f74e90b7adf2e5) over all four clips and all 13 queries before changing the pipeline. Adding two clips changed Q01 from the waiting room to a hallway and Q04 from a pink bench to gym seating.

For Q06 the baseline chose V4 at 52.5 s. There is a bag near the snack table. The camouflage backpack on the black bench is visible in V1, for example at 4 s. It occupies roughly 60 × 90 pixels in the original 1920 × 1080 frame, about 7 × 19 pixels in the square model input.

**Prediction.** Magnifying local regions should move a V1 frame above the V4 distractor for Q06. Overlap should keep items near crop borders visible. The risk is losing scene context on room and motion queries, so I will retain a whole-frame score and check Q01–Q05 on the same four clips.

[Frozen answers](results/stage2/baseline/answers.json) · [Top frames](results/stage2/baseline/contact_sheet.jpg)
