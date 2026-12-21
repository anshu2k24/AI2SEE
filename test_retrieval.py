import unittest

import numpy as np
import torch
from torch.nn.functional import normalize

from evidence import evidence_gaps, probes, supported
from main import frame_scores


class RegionSearchTest(unittest.TestCase):
    def test_small_object_evidence_stays_with_its_frame(self):
        # Scene, two grid cells, then motion. The backpack fills one cell in B.
        query = torch.tensor([1.0, 0.0])
        ids = np.array(["A", "B"])
        frames = normalize(torch.tensor([
            [[0.6, 0.8], [0.3, 0.9], [0.3, 0.9], [1.0, 0.0]],
            [[0.4, 0.9], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]],
        ]), dim=-1)
        text = "a backpack on a bench"
        self.assertEqual(frame_scores(frames[:, 0], query, text, ids).argmax().item(), 0)
        self.assertEqual(frame_scores(frames, query, text, ids).argmax().item(), 1)
        reversed_scores = frame_scores(frames.flip(0), query, text, ids[::-1])
        self.assertEqual(reversed_scores.argmax().item(), 0)

    def test_motion_never_crosses_a_clip_boundary(self):
        features = torch.zeros(4, 3, 2)
        features[:, -1, 0] = 1
        query = torch.tensor([1.0, 0.0])
        ids = np.array(["A", "B", "B", "B"])
        scores = frame_scores(features, query, "someone moving a box", ids)
        self.assertEqual(scores.tolist(), [0, 0, 1, 0])

    def test_spatial_comparison_keeps_the_entire_reference_object(self):
        # Frame B has a convincing close-up but cuts out most of the queue.
        frames = torch.tensor([[[0.8], [0.2], [0.0]], [[0.3], [0.9], [0.0]]])
        scores = frame_scores(frames, torch.ones(1), "left of the queue", np.array(["A", "B"]))
        self.assertEqual(scores.argmax().item(), 0)


class EvidenceTest(unittest.TestCase):
    def test_one_distractor_tile_does_not_outvote_the_scene(self):
        # Clip B has a better isolated tile, but the whole scene favours A.
        frames = torch.tensor([[[0.6], [0.7], [0.]], [[0.1], [0.9], [0.]]])
        clip, _ = evidence_gaps(frames, np.array(["A", "B"]), 0, torch.ones(1, 1), [])
        self.assertEqual(clip, 0)

    def test_two_good_matches_in_different_clips_do_not_make_one_event(self):
        frames = torch.eye(2)
        vectors = {"a canoe": frames[0], "the desert": frames[1]}

        def encode(parts):
            return torch.stack([vectors[p] for p in parts])

        for row in (0, 1):
            self.assertFalse(supported("A canoe in the desert", 0.35, frames,
                                       np.array(["lake", "dunes"]), row, encode))

    def test_color_comparison_stays_on_the_same_view(self):
        # The first tile favours red. A different tile is entirely blue.
        features = torch.tensor([[[0.8, 0.6], [0., 1.], [0., 1.]]])
        red, blue = torch.eye(2).split(1)
        ids = np.array(["clip"])
        _, gap = evidence_gaps(features, ids, 0, red, blue)
        self.assertAlmostEqual(gap, -0.2, places=5)
        _, gap = evidence_gaps(features[:, 0], ids, 0, blue, red)
        self.assertGreater(gap, 0)

    def test_probe_targets_the_item_and_ignores_the_reference_event(self):
        parts, alternatives = probes("Find a person wearing a red hat after the train leaves.")
        self.assertEqual(parts, ["a red hat", "a person"])
        self.assertIn("a blue hat", alternatives)
        self.assertNotIn("a red hat", alternatives)
        self.assertFalse(probes("a red or blue hat")[1])
