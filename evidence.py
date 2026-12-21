"""Check the Stage 2 winner against simpler descriptions of the same scene."""

import re

import torch


MIN_SCORE = 0.23
CLIP_GAP = 0.04
COLOR_GAP = 0.01
COLORS = "black white grey red orange yellow green blue purple pink brown".split()
COLOR = re.compile(r"\b(?:" + "|".join(COLORS) + r")\b")
MOVING = re.compile(r"\b(?:riding|driving|walking|running|cycling|jogging|flying)\b", re.I)
LOCATION = re.compile(
    r"\b(?:in|on|by|at|beside|near|above|below|behind|under|across|between|"
    r"past|towards?|through|next to|with)\b"
)


def probes(text):
    """Keep the requested event separate from any before/after reference."""
    text = re.sub(r"^(show|find)( me)? ", "", text.lower().strip(" .?!"))
    event = re.split(r"\b(?:before|after)\b", text, maxsplit=1)[0]
    scene, _, worn = event.partition(" wearing ")
    subject, *context = LOCATION.split(scene, maxsplit=1)
    subject = re.sub(r"\s+\w+ing$", "", subject.strip())
    parts = [s.strip() for s in [worn, subject, *context] if s.strip()]

    # Change one colour on a single item. A scene can describe several colours.
    item = parts[0] if parts else ""
    variants = []
    colors = COLOR.findall(item)
    if len(colors) == 1 and not re.search(r"\b(and|or)\b", item):
        variants = [COLOR.sub(c, item) for c in COLORS if c != colors[0]]
    return parts, variants


def grid_scores(similarity):
    """Combine the scene and its best tile, excluding the separate motion view."""
    scene = similarity[:, 0]
    if similarity.shape[1] == 1:
        return scene
    return (scene + 2 * similarity[:, 1:].amax(dim=1)) / 3


def motion_scores(scores, change, ids, *, reference=False):
    """Only use a three-sample motion window when it stays within one clip."""
    if len(ids) < 3:
        return scores
    motion = change.unfold(0, 3, 1).mean(dim=1)
    same = (ids[:-2] == ids[1:-1]) & (ids[1:-1] == ids[2:])
    valid = torch.as_tensor(same, device=scores.device)
    center = scores[1:-1]
    combined = (center + motion) / 2 if reference else torch.maximum(center, motion)
    scores[1:-1] = torch.where(valid, combined, center)
    return scores


def evidence_gaps(features, ids, row, phrases, variants, *, moving=False):
    """Return the largest cross-clip disagreement and same-view colour advantage."""
    views = features[:, None, :] if features.ndim == 2 else features[:, :-1, :]
    support = views @ phrases.T
    same_clip = torch.as_tensor(ids == ids[row], device=features.device)
    scores = grid_scores(support)
    best = scores.amax(dim=0)
    local = scores.masked_fill(~same_clip[:, None], -torch.inf).amax(dim=0)
    clip_gap = (best - local).max()
    if moving and features.ndim == 3:
        # A moving subject must be visible at this time, not just elsewhere in the clip.
        actor = motion_scores(scores[:, 0], features[:, -1] @ phrases[0], ids)
        clip_gap = torch.maximum(clip_gap, actor.max() - actor[row])

    color_gap = features.new_zeros(())
    if len(variants):
        # Compare all colour alternatives on the exact view that supports the item.
        item = support[row, :, 0]
        color_gap = (variants @ views[row, item.argmax()]).max() - item.max()
    return clip_gap.item(), color_gap.item()


def supported(text, score, features, ids, row, encode):
    if score < MIN_SCORE:
        return False
    parts, variants = probes(text)
    if not parts:
        return False
    vectors = encode(parts + variants)
    clip, color = evidence_gaps(features, ids, row, vectors[:len(parts)], vectors[len(parts):],
                                moving=MOVING.search(text) and " wearing " not in text.lower())
    return clip <= CLIP_GAP and color <= COLOR_GAP
