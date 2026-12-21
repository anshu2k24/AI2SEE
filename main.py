"""Index local MP4s and return a supported match or NOT_FOUND for each query."""

import argparse
from pathlib import Path

import torch

from retrieval.indexing import build_index
from retrieval.model import load_model
from retrieval.search import search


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
