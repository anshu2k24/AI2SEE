# AI2SEE · Semantic video retrieval

Search a collection of silent videos with a natural-language description. Each result identifies a clip and a time in seconds from the start of that clip.

Keep the source videos in a local `videos/` directory. The filename stem is the video ID.

## Setup

Use Python 3.11 in a virtual environment. The first run downloads the pretrained [OpenAI CLIP ViT-B/32 checkpoint](https://huggingface.co/openai/clip-vit-base-patch32).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The sample queries come from the AI2SEE Stage 1 packet. The clips are excerpts from [MEVA](https://mevadata.org/), distributed under CC BY 4.0. See [credits](CREDIT.txt) for the sources and edits.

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
