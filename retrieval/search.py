"""Rank frames, check supporting evidence and export results."""

import json
import re
from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn.functional import normalize
from transformers import CLIPTokenizerFast

from .evidence import grid_scores, motion_scores, probes, supported
from .model import MODEL, REVISION, synchronized_time
from .temporal import contact_scores, ordered_scores, parse

SPATIAL = re.compile(r"\b(?:left|right) of\b", re.I)
SETTING = re.compile(r"\b(?:in|inside) (the [\w-]+(?: [\w-]+){0,2})[.?!]?$", re.I)
ACTION = re.compile(
    r"\b(?:person|people|someone|man|woman|child|pedestrian|rider)\b.*\b\w+ing\b", re.I
)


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
