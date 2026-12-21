"""Index local MP4s and return a supported match or NOT_FOUND for each query."""

import argparse
import json
import re
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import av
import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from torch.nn.functional import normalize
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

from evidence import grid_scores, motion_scores, probes, supported
from temporal import contact_scores, ordered_scores, parse

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
SAMPLE_HZ = 2
BATCH = 64
SPATIAL = re.compile(r"\b(?:left|right) of\b", re.I)
SETTING = re.compile(r"\b(?:in|inside) (the [\w-]+(?: [\w-]+){0,2})[.?!]?$", re.I)
ACTION = re.compile(
    r"\b(?:person|people|someone|man|woman|child|pedestrian|rider)\b.*\b\w+ing\b", re.I
)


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


def frame_scores(features, query, text, ids, *, reference=False, action=False):
    """Rank frames, keeping the temporal window inside a single video."""
    similarity = features @ query
    if similarity.ndim == 1:  # Stage 1 index
        return similarity
    scene = similarity[:, 0]
    if SPATIAL.search(text):
        return scene  # A crop can exclude the other side of a spatial comparison.
    scores = grid_scores(similarity[:, :-1])
    if len(ids) < 3 or not (action or ACTION.search(text)):
        return scores

    return motion_scores(scores, similarity[:, -1], ids, reference=reference)


def retrieve(text, features, ids, encode, *, separate=False):
    req = parse(text)
    target = req.target
    # Separate a subject followed by a comma and a positional qualifier.
    subject = target.split(",", 1)[0] if SPATIAL.search(target) else target
    setting = SETTING.search(target)
    prompts = [subject, *req.references]
    if setting:
        prompts.append(setting[1])
    if subject != target:
        prompts.append(target)
    if req.boundary == "end":
        prompts.append(text)
    parts, variants = probes(target)
    checks = parts + variants
    if separate:  # Benchmark control: encode verification prompts in a second call.
        vectors = dict(zip(prompts, encode(prompts)))
    else:
        batch = encode(prompts + checks)
        vectors = dict(zip(prompts, batch[:len(prompts)]))
        verification = batch[len(prompts):]

    scores = frame_scores(features, vectors[subject], subject, ids, action=bool(req.order))
    if subject != target:
        scene = frame_scores(features, vectors[target], target, ids)
        scores = (scores + scene) / 2
    if setting:
        place = frame_scores(features, vectors[setting[1]], setting[1], ids)
        scores = (2 * scores + place) / 3
    if re.search(r"\b(?:reach(?:es|ing)?|handing|handoff|exchange)\b", target, re.I):
        scores = contact_scores(scores, features, vectors[subject], ids)
    if req.order:
        if req.boundary == "end":
            scores = (scores + frame_scores(features, vectors[text], text, ids)) / 2
        elif features.ndim == 3 and re.search(r"\b(across|in front of)\b", target, re.I):
            scores = (scores + features[:, 0] @ vectors[target]) / 2
        refs = torch.stack([frame_scores(features, vectors[r], r, ids, reference=True)
                            for r in req.references])
        ordered = ordered_scores(scores, refs, ids, req)
        if not ordered.isfinite().any():
            return scores.argmax().item(), None
        scores = ordered
    score, row = scores.max(dim=0)
    row, score = row.item(), score.item()
    if not parts:
        return row, None
    if separate:
        verification = encode(checks)
    found = supported(target, score, features, ids, row, verification, len(parts))
    return row, score if found else None


def synchronized_time(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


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


def contact_sheet(index, rows, answers, path):
    sheet = Image.new("RGB", (660, 410 * len(rows)), "#14212b")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=21)
    ids, times = index["ids"], index["times"]
    for i, (row, answer) in enumerate(zip(rows, answers)):
        y = i * 410
        image = Image.open(BytesIO(index[f"frame_{row}"].tobytes()))
        sheet.paste(image, ((660 - image.width) // 2, y + 40))
        rejected = answer["status"] == "NOT_FOUND"
        status = "NOT_FOUND    rejected" if rejected else "FOUND"
        label = f"{answer['id']}    {status}    {ids[row]}    {times[row]:.3f} s"
        draw.text((12, y + 8), label, fill="#ffba91" if rejected else "white", font=font)
        if not rejected:
            draw.text((510, y + 8), f"{answer['score']:.4f}", fill="#99e5c2", font=font)
    sheet.save(path, quality=92)


def make_lookup(model, index, *, separate=False):
    if index["revision"].item() != REVISION:
        raise ValueError("Rebuild the index with the current model revision")
    tokenizer = CLIPTokenizerFast.from_pretrained(MODEL, revision=REVISION)
    features = torch.from_numpy(index["features"]).to(model.device, torch.float32)
    ids, times = index["ids"], index["times"]

    def encode(texts):
        tokens = tokenizer(texts, padding=True, return_tensors="pt", truncation=True, max_length=77)
        vectors = model.get_text_features(**tokens.to(model.device))
        return normalize(vectors.float(), dim=1)

    def lookup(query):
        row, score = retrieve(query["text"], features, ids, encode, separate=separate)
        if score is None:
            return row, {"id": query["id"], "status": "NOT_FOUND"}
        return row, {
            "id": query["id"], "status": "FOUND", "video_id": str(ids[row]),
            "time_s": round(float(times[row]), 6), "score": round(score, 6),
        }

    return lookup


def search(model, index_dir, query_path, out):
    queries = json.loads(query_path.read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    if not queries:
        out.write_text("[]\n")
        return
    with np.load(index_dir / "frames.npz") as index:
        lookup = make_lookup(model, index)
        lookup(queries[0])
        rows, answers, latencies = [], [], []
        for query in queries:
            start = synchronized_time(model.device)
            row, answer = lookup(query)
            latencies.append((synchronized_time(model.device) - start) * 1000)
            rows.append(row)
            answers.append(answer)
        contact_sheet(index, rows, answers, out.with_name("contact_sheet.jpg"))
    out.write_text(json.dumps(answers, indent=2) + "\n")
    print(f"Warm search: mean {np.mean(latencies):.2f} ms/query over {len(queries)} queries")


def load_model():
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    dtype = torch.float16 if cuda else torch.float32
    print(MODEL, REVISION, torch.cuda.get_device_name() if cuda else device, dtype)
    return CLIPModel.from_pretrained(MODEL, revision=REVISION, dtype=dtype).to(device).eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    index.add_argument("--videos", required=True, type=Path)
    query = commands.add_parser("search")
    query.add_argument("--index", required=True, type=Path)
    query.add_argument("--queries", required=True, type=Path)
    for command in (index, query):
        command.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    model = load_model()
    if args.command == "index":
        build_index(model, args.videos, args.out)
    else:
        search(model, args.index, args.queries, args.out)
    if model.device.type == "cuda":
        print(f"Peak PyTorch allocation: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
