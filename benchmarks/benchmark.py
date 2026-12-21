"""Run once per mode in a fresh process. Both use the normal search path."""

from time import perf_counter

started = perf_counter()  # Include imports, model and index loading in the first result.

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from retrieval.model import load_model, synchronized_time
from retrieval.search import make_lookup


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("index"))
    parser.add_argument("--queries", type=Path, default=Path("queries.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--separate", action="store_true", help="Encode verification separately")
    args = parser.parse_args()
    queries = json.loads(args.queries.read_text())
    if not queries:
        parser.error("Benchmark requires at least one query")
    model = load_model()
    path = args.index / "frames.npz"
    with np.load(path) as index:
        lookup = make_lookup(model, index, separate=args.separate)
        frames = len(index["ids"])
    first = lookup(queries[0])
    cold = synchronized_time(model.device) - started
    expected = [first] + [lookup(q) for q in queries[1:]]  # One full warm-up pass

    timings = []
    for _ in range(5):
        elapsed = []
        for q, reference in zip(queries, expected):
            start = synchronized_time(model.device)
            result = lookup(q)
            elapsed.append((synchronized_time(model.device) - start) * 1000)
            if result != reference:
                raise RuntimeError(f"Unstable result for {q['id']}")
        timings.append(elapsed)

    stats = {
        "mode": "separate" if args.separate else "batched",
        "device": torch.cuda.get_device_name() if model.device.type == "cuda" else "cpu",
        "dtype": str(model.dtype), "frames": frames, "bytes": path.stat().st_size,
        "cold_s": round(cold, 4), "median_ms": round(float(np.median(timings)), 4),
        "p95_ms": round(float(np.percentile(timings, 95)), 4),
    }
    print(stats)
    stats["query_order"] = [q["id"] for q in queries]
    stats["passes_ms"] = np.round(timings, 5).tolist()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "timings.json").write_text(json.dumps(stats, indent=2) + "\n")
    answers = [answer for _, answer in expected]
    (args.out / "answers.json").write_text(json.dumps(answers, indent=2) + "\n")


if __name__ == "__main__":
    main()
