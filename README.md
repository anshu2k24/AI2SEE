# AI2SEE · Semantic video retrieval

Search a collection of silent videos with a natural-language description. A match gives a clip and a time in seconds from the start of that clip. A rejected query returns only its ID and `"status": "NOT_FOUND"`.

Keep the source videos in a local `videos/` directory. The filename stem is the video ID.

[Stage 4 report](docs/REPORT.md) · [24 answers](answers.json) · [Contact sheet](contact_sheet.jpg) · [Verification log](docs/AGENT_LOG.md)

## Setup

Use Python 3.11 in a virtual environment. The first run downloads the pretrained [OpenAI CLIP ViT-B/32 checkpoint](https://huggingface.co/openai/clip-vit-base-patch32).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
# For the tested CUDA 12.6 build on Linux
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

For CPU-only Linux, replace `cu126` with `cpu`. The program selects CUDA automatically when available and uses FP32 on CPU. The sample queries come from the AI2SEE Stage 1–4 packets. The clips are excerpts from [MEVA](https://mevadata.org/), distributed under CC BY 4.0. See [credits](docs/CREDIT.txt) for the sources and edits.

## Sampling and storage

At 2 Hz, an event lasting several seconds has multiple chances to be retrieved. A shorter event can fall between samples. Sampling by presentation time keeps the spacing independent of frame rate. The index stores each actual timestamp relative to the first displayed frame.

Each sample gets a full-frame embedding, 15 overlapping tiles and a motion crop. All 17 views share a single timestamp and one JPEG preview. The local index stores normalised 512-dimensional vectors in FP16 and loads them as FP32 for ranking.

## Run

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

The second command accepts a JSON list of objects with `id` and `text`. It reads only the index, query file and model. It writes one answer per input in order. The accompanying `contact_sheet.jpg` shows the best candidate for each query, marking rejected candidates in orange. To repeat a search with cached weights offline, set `HF_HUB_OFFLINE=1`.

## Reproduce the experiment

Run these after indexing. Each benchmark writes its own answers and the per-query timings to the selected directory. The first command uses a separate CLIP call for verification. The second uses the same single batch as normal search.

```bash
python -m unittest -v
python -m benchmarks.benchmark --index index --queries queries.json --separate --out index/control
python -m benchmarks.benchmark --index index --queries queries.json --out index/batched
```

## How a match is selected

- [search.py](retrieval/search.py) ranks normalised CLIP features by dot product. The basic score weights the whole scene by one third and the best tile by two thirds. A three-sample window can supply stronger motion evidence. Spatial comparisons retain scene context, and a short location clause can add a separate place score.
- [temporal.py](retrieval/temporal.py) parses a reference event at either end of a request. It restricts candidates to one side of the reference within the same video. The target and each reference need at least 0.21 support. A reference must also be within 0.04 of its best clip. For reaches, the code measures deviation from a tile’s usual appearance and uses the frames around contact.
- [evidence.py](retrieval/evidence.py) rejects a score below 0.23, a phrase that fits another clip better by more than 0.04, or a basic colour alternative that wins by more than 0.01 on the same view. For movement queries it also checks subject evidence at the selected time. Scores indicate relative similarity.

## Earlier checkpoints

[Stage 1 baseline](https://github.com/anshu2k24/AI2SEE/tree/bb164494018b330b88816fd5e8f74e90b7adf2e5) · [Stage 2 crop experiments](https://github.com/anshu2k24/AI2SEE/tree/aca75c291d33eb420c46da98dc763a2862869414) · [Stage 3 calibration](results/stage3/README.md) · [Changelog](CHANGELOG.md)
