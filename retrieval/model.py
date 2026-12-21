"""Pinned CLIP weights, device selection and timing."""

from time import perf_counter

import torch
from transformers import CLIPModel

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def synchronized_time(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def load_model():
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    dtype = torch.float16 if cuda else torch.float32
    print(MODEL, REVISION, torch.cuda.get_device_name() if cuda else device, dtype)
    return CLIPModel.from_pretrained(MODEL, revision=REVISION, dtype=dtype).to(device).eval()
