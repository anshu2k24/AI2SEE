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
