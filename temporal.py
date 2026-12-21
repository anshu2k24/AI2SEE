"""Turn an ordered request into a target event and same-clip time constraints."""

import re
from typing import NamedTuple

import numpy as np
import torch


class Request(NamedTuple):
    target: str
    order: str = ""
    references: tuple = ()
    boundary: str = ""


def parse(text):
    """'After A, show B' and 'show B after A' both ask for B."""
    split = re.split(r"\b(before|after)\b", text.strip(), maxsplit=1, flags=re.I)
    if len(split) == 1:
        return Request(text)
    target, order, reference = split
    if not target.strip():
        leading = re.split(r",\s*|\s+(?=(?:show|find)\b)", reference.strip(), maxsplit=1, flags=re.I)
        if len(leading) != 2:
            return Request(text)
        reference, target = leading
    target, reference = target.strip(" ,"), reference.strip(" .?!")
    if not target or not reference:
        return Request(text)

    # Resolve "arrived there" against a destination in the requested action.
    destination = re.search(r"\btowards?\s+(.+)$", target, re.I)
    if destination:
        reference = re.sub(r"\bthere$", "at " + destination[1], reference, flags=re.I)
    if re.match(r"^\w+ing\b", reference, re.I):
        reference = "a person " + reference

    gone = re.search(r"\s+(?:(?:is|are|has|have) )?(?:gone|left|disappeared)$", reference, re.I)
    if gone:
        items = re.split(r"\s+and\s+", reference[:gone.start()], flags=re.I)
        return Request(target, order.lower(), tuple(items), "end")
    boundary = "start" if re.search(r"\bappears?\b", reference, re.I) else ""
    return Request(target, order.lower(), (reference,), boundary)


def ordered_scores(target, refs, ids, request):
    """Rows are in presentation order. Constrain each clip independently."""
    result = torch.full_like(target, -torch.inf)
    boundaries = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    minimum = (refs.amax(dim=1) - 0.04).clamp_min(0.21)
    for rows in np.split(np.arange(len(ids)), boundaries):
        span = slice(rows[0], rows[-1] + 1)
        scores = refs[:, span]
        peak, position = scores.max(dim=1)
        if request.boundary:
            # Use the edge of the high-scoring samples for appearance/departure.
            near = (scores >= peak[:, None] - 0.01).int()
            if request.boundary == "start":
                position = near.argmax(dim=1)
            else:
                position = len(rows) - 1 - near.flip(1).argmax(dim=1)
        t = torch.arange(len(rows), device=target.device)
        valid = t > position.max() if request.order == "after" else t < position.min()
        valid &= (peak >= minimum).all() & (target[span] >= 0.21)
        joint = (3 * target[span] + peak.mean()) / 4
        result[span] = joint.masked_fill(~valid, -torch.inf)
    return result
