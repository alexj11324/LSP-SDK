import tempfile
from pathlib import Path
from unittest import TestCase

import torch

from lsp import MODELS, Capability, Inputs
from lsp.memory import SceneMemory, SubjectView
from lsp.scene import Sample


class IdentityTests(TestCase):
    def setUp(self):
        data = Capability.load(
            Path(__file__).resolve().parents[1] / "examples/wan"
        ).model_dump()
        data["program"].update(start=data["steps"] - 1, stop=data["steps"])
        self.cap = Capability.model_validate(data)
        self.left = Inputs(prompt="prop", target_region=(0, 0, 0.25, 0.25))
        self.right = Inputs(prompt="other", target_region=(0.75, 0, 1, 0.25))
        self.opening = Sample(self.cap.model, torch.zeros(1, 16, 5, 32, 48))
        self.opening.grid[:, 1, 0, :8, :12] = 4  # hidden lookalike
        self.opening.grid[:, 0, 1, :8, :12] = 2
        self.memory = SceneMemory()
        self.memory.remember(
            "prop",
            self.opening,
            SubjectView(self.left, ((1, 5),)),
            state={"lid": "open"},
        )
        self.later = Sample(self.cap.model, torch.zeros_like(self.opening.grid))
        self.later.grid[:, 1, 3, :8, :12] = 4
        self.later.grid[:, 0, 3, :8, 36:] = 5
        self.views = {
            "prop": SubjectView(self.left, ((9, 13),)),
            "other": SubjectView(self.right, ((9, 13),)),
        }

    def test_visible_reference_survives_snapshot_and_reuses_only_the_winner(self):
        self.opening.grid.zero_()
        self.memory.save("empty", self.opening)
        self.memory.swap("prop", "empty")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot"
            self.memory.dump(path, names=["empty"])
            memory = SceneMemory.load(path)
        _, facts = memory.recall("empty")
        self.assertEqual(facts["state"], {"lid": "open"})
        self.assertEqual(facts["subject_visible"], [[1, 5]])
        before = self.later.grid.clone()
        match = memory.match("empty", self.later, self.views)
        self.assertIsNone(match.reason)
        self.assertEqual(match.candidate, "other")
        self.assertEqual(match.target, self.right)
        self.assertEqual(match.scores, (("other", 1.0), ("prop", 0.0)))
        self.assertEqual((match.source_frame, match.target_frame), (1, 3))
        memory.save("empty", self.opening)
        hook = match.reuse(self.cap, strength=0.5)
        expected = before.clone()
        expected[:, 0, 3, :8, 36:] = 3.5
        result = hook(self.later.grid, self.cap.steps - 1, 0, self.right)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(self.later.grid, before)
        with self.assertRaisesRegex(ValueError, "matched target"):
            hook(self.later.grid, self.cap.steps - 1, 0, self.left)

    def test_does_not_match_by_name_or_select_one_good_frame_from_a_bad_track(self):
        self.later.grid[:, 1, 4, :8, 36:] = 2
        views = dict(self.views, other=SubjectView(self.right, ((9, 17),)))
        match = self.memory.match("prop", self.later, views)
        self.assertEqual(match.scores, (("other", 0.5), ("prop", 0.0)))
        self.assertEqual(match.reason, "low_similarity")
        self.assertIsNone(match.candidate)
        with self.assertRaisesRegex(ValueError, "low_similarity"):
            match.reuse(self.cap)

    def test_close_second_and_exact_tie_abstain_independently_of_order(self):
        self.later.grid[:, 0, 3, :8, :12] = 20
        for offset in (4, 0):
            self.later.grid[:, 1, 3, :8, :12] = offset
            views = dict(reversed(self.views.items()))
            match = self.memory.match("prop", self.later, views)
            self.assertEqual(match.reason, "ambiguous")
            self.assertIsNone(match.candidate)
            self.assertEqual(
                match.scores, self.memory.match("prop", self.later, self.views).scores
            )
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                match.reuse(self.cap)

    def test_partial_windows_and_zero_patches_do_not_provide_evidence(self):
        for spans in ((), ((10, 13),), ((13, 17),)):
            views = {"prop": SubjectView(self.right, spans)}
            match = self.memory.match("prop", self.later, views)
            self.assertEqual(
                (match.candidate, match.scores, match.reason), (None, (), "no_evidence")
            )
            with self.assertRaisesRegex(ValueError, "no_evidence"):
                match.reuse(self.cap)
            with self.assertRaisesRegex(ValueError, "visible subject evidence"):
                self.memory.remember("prop", self.later, views["prop"])
        self.assertEqual(
            self.memory.match("prop", self.later, self.views).candidate, "other"
        )

    def test_paths_and_h3_causal_window_reset(self):
        model = MODELS["minimax-h3"]
        opening = Sample(model, torch.zeros(model.grid_shape(self.left.size)))
        later = Sample(model, torch.zeros_like(opening.grid))
        moving = Inputs(
            prompt="prop",
            target_region=self.left.target_region,
            path=((0, 0.125, 0.125), (17 / 123, 0.875, 0.125), (1, 0.875, 0.125)),
        )
        opening.grid[:, 2, 5, :4, 18:] = 1
        later.grid[:, 2, 36, :4, :6] = 1
        self.memory.remember("prop", opening, SubjectView(moving, ((17, 18),)))
        match = self.memory.match(
            "prop", later, {"new": SubjectView(self.left, ((120, 124),))}
        )
        self.assertEqual(
            (match.candidate, match.source_frame, match.target_frame), ("new", 5, 36)
        )

    def test_still_preserves_spatial_evidence_and_rejects_video_controls(self):
        model = MODELS["qwen-image"]
        sample = Sample(model, torch.zeros(model.grid_shape(self.left.size)))
        sample.grid[:, 0, 0, :2, :6] = 1
        sample.grid[:, 0, 0, 2:4, 18:] = 1
        view = SubjectView(self.left, ((0, 1),))
        self.memory.remember("still", sample, view)
        views = {"top": view, "bottom": SubjectView(self.right, view.visible)}
        match = self.memory.match("still", sample, views, min_similarity=1)
        self.assertEqual(match.candidate, "top")
        self.assertAlmostEqual(match.scores[0][1], 1.0)
        self.assertEqual(match.scores[1], ("bottom", 0.0))
        for controls in (
            {"path": ((0, 0, 0), (1, 1, 1))},
            {"protect": ((0, 0, 0, 1, 1),)},
        ):
            invalid = Inputs(
                prompt="prop", target_region=self.left.target_region, **controls
            )
            with self.assertRaises(ValueError):
                self.memory.match(
                    "still", sample, {"x": SubjectView(invalid, view.visible)}
                )

    def test_rejects_invalid_or_missing_evidence_and_incompatible_samples(self):
        for spans in (
            ((True, 5),),
            ((0, 18),),
            ((3, 3),),
            ((1, 5), (4, 6)),
            ((-1, 5),),
        ):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                self.memory.match(
                    "prop", self.later, {"x": SubjectView(self.right, spans)}
                )
        for invalid in (
            {"min_margin": 0},
            {"min_similarity": True},
            {"min_similarity": float("nan")},
        ):
            with self.assertRaises(ValueError):
                self.memory.match("prop", self.later, self.views, **invalid)
        for views in (
            {"": self.views["prop"]},
            {"named": self.right},
            {"named": "prop"},
        ):
            with self.assertRaises(ValueError):
                self.memory.match("prop", self.later, views)
        self.memory.save("text", self.opening, source=self.left, identity="prop")
        with self.assertRaises(ValueError):
            self.memory.match("text", self.later, self.views)
        other = Sample(MODELS["qwen-image"], torch.ones(1, 64, 1, 16, 24))
        with self.assertRaisesRegex(ValueError, "matching supported samples"):
            self.memory.match("prop", other, self.views)
