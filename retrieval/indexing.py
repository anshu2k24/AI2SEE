"""Sample clips and persist CLIP vectors and JPEG previews."""

from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import av
import numpy as np
import torch
from PIL import Image, ImageChops, ImageFilter
from torch.nn.functional import normalize
from transformers import CLIPImageProcessor

from .model import MODEL, REVISION, synchronized_time

SAMPLE_HZ = 2
BATCH = 64


def sample(path):
    """Take the first available frame at each half-second boundary."""
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_type = "AUTO"
        origin = None
        next_tick = 0
        previous = None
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
            preview = frame.to_image(
                width=round(frame.width * scale), height=round(frame.height * scale)
            )
            image = frame.to_image()
            small = image.convert("L").resize((160, 90))
            yield float(elapsed), preview, motion_crop(image, small, previous)
            previous = small
        if origin is None:
            raise ValueError(f"No frames decoded from {path.name}")


def motion_crop(image, small, previous):
    """Centre a square on the strongest local change since the last sample."""
    side = max(1, round(min(image.size) * 0.33))
    x, y = 0.5, 0.5
    if previous is not None:
        change = ImageChops.difference(small, previous).filter(ImageFilter.BoxBlur(6))
        if change.getextrema()[1] > 0:
            row, col = np.unravel_index(np.asarray(change).argmax(), (small.height, small.width))
            x, y = col / small.width, row / small.height
    left = int(np.clip(x * image.width - side // 2, 0, image.width - side))
    top = int(np.clip(y * image.height - side // 2, 0, image.height - side))
    return image.crop((left, top, left + side, top + side))


def views(image):
    """Full frame first, then overlapping local views including all four edges."""
    yield image
    width = max(1, round(image.width / 4))
    height = max(1, round(image.height * 4 / 9))
    for top in np.linspace(0, image.height - height, 3).round().astype(int):
        for left in np.linspace(0, image.width - width, 5).round().astype(int):
            yield image.crop((left, top, left + width, top + height))


def build_index(model, videos, out):
    processor = CLIPImageProcessor.from_pretrained(MODEL, revision=REVISION)
    mean = torch.tensor(processor.image_mean, device=model.device)
    std = torch.tensor(processor.image_std, device=model.device)
    start = synchronized_time(model.device)
    ids, times, thumbnails = [], [], {}
    batch, features = [], []

    def encode_batch():
        pixels = torch.from_numpy(np.stack(batch)).to(model.device)
        pixels = ((pixels / 255 - mean) / std).permute(0, 3, 1, 2)
        vectors = model.get_image_features(pixels.to(model.dtype))
        features.append(normalize(vectors.float(), dim=1).half().cpu().numpy())
        batch.clear()

    for path in sorted(videos.iterdir()):
        if path.suffix.lower() != ".mp4":
            continue
        before = len(ids)
        for seconds, preview, moving in sample(path):
            for view in (*views(preview), moving):
                batch.append(np.asarray(view.resize((224, 224), Image.Resampling.BICUBIC)))
                if len(batch) == BATCH:
                    encode_batch()
            buffer = BytesIO()
            preview.save(buffer, "JPEG", quality=88)
            thumbnails[f"frame_{len(ids)}"] = np.frombuffer(buffer.getvalue(), np.uint8)
            ids.append(path.stem)
            times.append(seconds)
        print(f"{path.name}: {len(ids) - before} frames sampled")
    if not ids:
        raise ValueError(f"No MP4 files in {videos}")
    if batch:
        encode_batch()

    out.mkdir(parents=True, exist_ok=True)
    target = out / "frames.npz"
    matrix = np.concatenate(features)
    with NamedTemporaryFile(dir=out, delete=False) as tmp:
        np.savez(tmp, revision=REVISION, ids=ids, times=times,
                 features=matrix.reshape(len(ids), -1, matrix.shape[1]), **thumbnails)
    Path(tmp.name).replace(target)
    elapsed = synchronized_time(model.device) - start
    print(f"{len(ids)} frames, {target.stat().st_size} bytes, {elapsed:.3f} s")
