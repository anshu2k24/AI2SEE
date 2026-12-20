"""Index local MP4s and retrieve the highest-scoring frame for each query."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import av
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn.functional import normalize
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
SAMPLE_HZ = 2
BATCH = 32


def sample(path):
    """Take the first available frame at each half-second boundary."""
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_type = "AUTO"
        origin = None
        next_tick = 0
        for frame in video.decode(stream):
            if frame.pts is None:
                raise ValueError(f"Missing presentation timestamp in {path.name}")
            if origin is None:
                origin = frame.pts
            elapsed = (frame.pts - origin) * frame.time_base
            if elapsed * SAMPLE_HZ < next_tick:
                continue
            next_tick = int(elapsed * SAMPLE_HZ) + 1
            scale = min(640 / frame.width, 360 / frame.height)
            yield float(elapsed), frame.to_image(
                width=round(frame.width * scale), height=round(frame.height * scale)
            )
        if origin is None:
            raise ValueError(f"No frames decoded from {path.name}")


def build_index(model, videos, out):
    processor = CLIPImageProcessor.from_pretrained(
        MODEL, revision=REVISION, size={"height": 224, "width": 224}, do_center_crop=False
    )
    start = perf_counter()
    ids, times, thumbnails = [], [], {}
    batch, features = [], []

    def encode_batch():
        pixels = processor(images=batch, return_tensors="pt").pixel_values
        vectors = model.get_image_features(pixels.to(model.device, model.dtype))
        features.append(normalize(vectors.float(), dim=1).cpu().numpy())
        batch.clear()

    for path in sorted(videos.iterdir()):
        if path.suffix.lower() != ".mp4":
            continue
        before = len(ids)
        for seconds, image in sample(path):
            buffer = BytesIO()
            image.save(buffer, "JPEG", quality=88)
            thumbnails[f"frame_{len(ids)}"] = np.frombuffer(buffer.getvalue(), np.uint8)
            ids.append(path.stem)
            times.append(seconds)
            batch.append(image)
            if len(batch) == BATCH:
                encode_batch()
        print(f"{path.name}: {len(ids) - before} frames sampled")
    if not ids:
        raise ValueError(f"No MP4 files in {videos}")
    if batch:
        encode_batch()

    out.mkdir(parents=True, exist_ok=True)
    target = out / "frames.npz"
    with NamedTemporaryFile(dir=out, delete=False) as tmp:
        np.savez(tmp, revision=REVISION, ids=ids, times=times,
                 features=np.concatenate(features), **thumbnails)
    Path(tmp.name).replace(target)
    print(f"{len(ids)} frames, {target.stat().st_size} bytes, {perf_counter() - start:.3f} s")
