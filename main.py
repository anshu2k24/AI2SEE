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


def contact_sheet(index, rows, answers, path):
    sheet = Image.new("RGB", (660, 410 * len(rows)), "#14212b")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=21)
    for i, (row, answer) in enumerate(zip(rows, answers)):
        y = i * 410
        image = Image.open(BytesIO(index[f"frame_{row}"].tobytes()))
        sheet.paste(image, ((660 - image.width) // 2, y + 40))
        label = f"{answer['id']}    {answer['video_id']}    {answer['time_s']:.3f} s"
        draw.text((12, y + 8), label, fill="white", font=font)
        draw.text((510, y + 8), f"{answer['score']:.4f}", fill="#99e5c2", font=font)
    sheet.save(path, quality=92)


def search(model, index_dir, query_path, out):
    queries = json.loads(query_path.read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    if not queries:
        out.write_text("[]\n")
        return
    tokenizer = CLIPTokenizerFast.from_pretrained(MODEL, revision=REVISION)
    with np.load(index_dir / "frames.npz") as index:
        if index["revision"].item() != REVISION:
            raise ValueError("Rebuild the index with the current model revision")
        features = torch.from_numpy(index["features"]).to(model.device)
        ids, times = index["ids"], index["times"]

        def best_frame(text):
            tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=77)
            vector = model.get_text_features(**tokens.to(model.device))
            scores = features @ normalize(vector.float(), dim=1)[0]
            score, row = scores.max(dim=0)
            return row.item(), score.item()

        best_frame(queries[0]["text"])  # warm up tokenizer and GPU kernels
        rows, answers, latencies = [], [], []
        for query in queries:
            start = perf_counter()
            row, score = best_frame(query["text"])
            latencies.append((perf_counter() - start) * 1000)
            rows.append(row)
            answers.append({
                "id": query["id"], "status": "FOUND", "video_id": str(ids[row]),
                "time_s": round(float(times[row]), 6), "score": round(score, 6),
            })
        contact_sheet(index, rows, answers, out.with_name("contact_sheet.jpg"))
    out.write_text(json.dumps(answers, indent=2) + "\n")
    print(f"Warm search: mean {np.mean(latencies):.2f} ms/query over {len(queries)} queries")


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

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    dtype = torch.float16 if cuda else torch.float32
    print(MODEL, REVISION, torch.cuda.get_device_name() if cuda else device, dtype)
    model = CLIPModel.from_pretrained(MODEL, revision=REVISION, dtype=dtype).to(device).eval()
    if args.command == "index":
        build_index(model, args.videos, args.out)
    else:
        search(model, args.index, args.queries, args.out)
    if cuda:
        print(f"Peak PyTorch allocation: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
