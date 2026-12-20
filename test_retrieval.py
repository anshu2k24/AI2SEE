import unittest

import numpy as np
import torch
from torch.nn.functional import normalize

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
