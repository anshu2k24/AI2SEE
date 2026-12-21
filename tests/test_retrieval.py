import unittest

import numpy as np
import torch
from torch.nn.functional import normalize

from retrieval.evidence import evidence_gaps, probes, supported
from retrieval.search import frame_scores, retrieve
from retrieval.temporal import contact_scores, ordered_scores, parse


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
        for row in (0, 1):
            self.assertFalse(supported("A canoe in the desert", 0.35, frames,
                                       np.array(["lake", "dunes"]), row, frames, 2))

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


class TemporalTest(unittest.TestCase):
    def test_leading_reference_and_trailing_reference_agree(self):
        leading = parse("After picking up the keys, find the driver")
        trailing = parse("find the driver after picking up the keys.")
        self.assertEqual(leading, trailing)
        self.assertEqual(leading.target, "find the driver")
        self.assertEqual(leading.references, ("a person picking up the keys",))
        self.assertFalse(parse("Find the afternoon bus").order)

    def test_strict_order_inside_one_clip(self):
        # An earlier clip contains a stronger target but no reference.
        ids = np.array(["A", "B", "B", "B"])
        target = torch.tensor([0.5, 0.3, 0.6, 0.4])
        ref = torch.tensor([[0.1, 0.1, 0.3, 0.1]])
        for order, expected in [("before", 1), ("after", 3)]:
            req = parse(f"show a runner {order} a horn sounds")
            scores = ordered_scores(target, ref, ids, req)
            self.assertEqual(scores.argmax().item(), expected)
            self.assertEqual(scores.isfinite().sum().item(), 1)

    def test_wait_for_both_departures(self):
        req = parse("Find a dog after the van and truck are gone.")
        self.assertEqual(req.references, ("the van", "truck"))
        refs = torch.tensor([[0.3, 0.1, 0.1, 0.1], [0.1, 0.3, 0.299, 0.1]])
        scores = ordered_scores(torch.full((4,), 0.3), refs, np.array(["A"] * 4), req)
        self.assertEqual(scores.isfinite().tolist(), [False, False, False, True])

    def test_missing_reference_rejects_all_frames(self):
        req = parse("Show a cat before a dog appears.")
        scores = ordered_scores(torch.tensor([0.4, 0.3]), torch.tensor([[0.1, 0.1]]),
                                np.array(["A", "A"]), req)
        self.assertFalse(scores.isfinite().any())

    def test_contact_uses_only_neighbors_in_its_clip(self):
        frames = torch.ones(6, 3, 1)
        ids = np.array(["left"] * 3 + ["right"] * 3)
        scores = torch.tensor([0.31, 0.30, 0.31, 0.10, 0.10, 0.10])
        refined = contact_scores(scores, frames, torch.ones(1), ids)
        self.assertTrue(torch.allclose(refined, torch.tensor([0.31] * 3 + [0.10] * 3)))

    def test_moving_subject_must_match_at_the_winning_time(self):
        frames = torch.zeros(4, 3, 1)
        frames[0, :, 0] = 0.3
        gap, _ = evidence_gaps(frames, np.array(["A"] * 4), 3, torch.ones(1, 1), [], moving=True)
        self.assertAlmostEqual(gap, 0.3)

    def test_batching_preserves_the_target_and_verification(self):
        # The bus matches better before the train. Only the later bus is valid.
        frames = torch.tensor([[0.9, 0.0], [0.1, 0.8], [0.7, 0.0]])
        ids = np.array(["road"] * 3)
        calls = []

        def encode(texts):
            calls.append(texts)
            return torch.tensor([[0., 1.] if "train" in t else [1., 0.] for t in texts])

        query = "After a train passes, find a bus."
        control = retrieve(query, frames, ids, encode, separate=True)
        self.assertEqual(len(calls), 2)
        combined = calls[0] + calls[1]
        calls.clear()
        result = retrieve(query, frames, ids, encode)
        self.assertEqual(calls, [combined])
        self.assertEqual(control, result)
        self.assertEqual(result[0], 2)
        self.assertIsNotNone(result[1])

    def test_appearance_uses_leading_edge_of_peak(self):
        req = parse("Show a van before a runner appears.")
        scores = ordered_scores(torch.tensor([0.3, 0.4, 0.5]), torch.tensor([[0.1, 0.295, 0.3]]),
                                np.array(["A"] * 3), req)
        self.assertEqual(scores.isfinite().tolist(), [True, False, False])
