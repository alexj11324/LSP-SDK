from pathlib import Path
from unittest import TestCase

import torch

from lsp import Capability, Inputs
from lsp.memory import SceneMemory, reuse_span
from lsp.scene import Sample


def final_step(model="wan"):
    root = Path(__file__).resolve().parents[1] / "examples" / model
    data = Capability.load(root).model_dump()
    data["program"]["stop"] = data["steps"]
    return Capability.model_validate(data)


class MemoryTests(TestCase):
    def test_hidden_swaps_keep_facts_and_appearance_together(self):
        memory = SceneMemory()
        cup = Sample(final_step().model, torch.ones(1, 16, 5, 32, 48))
        contents = ["ball"]
        memory.save("left", cup, contents=contents)
        contents.clear()
        cup.grid.zero_()
        memory.save("middle", cup, contents=contents)
        memory.save("right", cup, contents=contents)

        memory.swap("left", "middle")
        memory.swap("middle", "right")
        with self.assertRaises(KeyError):
            memory.swap("right", "missing")
        self.assertEqual(memory.recall("left")[1]["contents"], [])
        saved, facts = memory.recall("right")
        self.assertEqual(facts["contents"], ["ball"])
        self.assertTrue((saved.grid == 1).all())
        saved.grid.zero_()
        facts["contents"].clear()
        saved, facts = memory.recall("right")
        self.assertEqual(facts["contents"], ["ball"])
        self.assertTrue((saved.grid == 1).all())
        with self.assertRaises(ValueError):
            memory.save(" ", cup)

    def test_span_follows_independent_paths_at_different_times(self):
        cap = final_step()
        grid = torch.zeros(1, 16, 5, 32, 48)
        grid[:, :, 1, :8, 6:18] = 2
        grid[:, :, 2, :8, 12:24] = 4
        source = Inputs(
            prompt="cup",
            target_region=(0, 0, 0.25, 0.25),
            path=((0, 0.125, 0.125), (1, 0.625, 0.125)),
        )
        target = Inputs(
            prompt="reveal",
            target_region=(0, 0, 0.25, 0.25),
            path=((0, 0.875, 0.875), (1, 0.375, 0.875)),
        )
        insert = reuse_span(
            Sample(cap.model, grid),
            cap,
            source=source,
            source_frame=1,
            target_frame=3,
            length=2,
            strength=0.5,
        )
        x = torch.full_like(grid, -2, dtype=torch.bfloat16)
        expected = x.clone()
        expected[:, :, 3, 24:, 18:30] = 0
        expected[:, :, 4, 24:, 12:24] = 1
        self.assertTrue(torch.equal(insert(x, cap.steps - 2, 0.2, target), x))
        with self.assertRaises(ValueError):
            insert(x, cap.steps - 1, 0.1, target)
        torch.testing.assert_close(insert(x, cap.steps - 1, 0, target), expected)
        self.assertTrue((x == -2).all())

    def test_keyframe_resizes_and_places_source_patch(self):
        cap = final_step("qwen-image")
        grid = torch.zeros(1, 64, 1, 16, 24)
        grid[..., :4, 3:6] = 4
        source = Inputs(prompt="cup", target_region=(0, 0, 0.25, 0.25))
        target = Inputs(prompt="cup", target_region=(0.5, 0.5, 1, 1))
        insert = reuse_span(
            Sample(cap.model, grid), cap, source=source, source_frame=0, target_frame=0
        )
        x = torch.full_like(grid, -1)
        expected = x.clone()
        expected[..., 8:, 12:] = torch.tensor([0, 0, 0, 0, 0, 1, 3, 4, 4, 4, 4, 4])
        torch.testing.assert_close(insert(x, cap.steps - 1, 0, target), expected)
        moving = Inputs(
            prompt="cup",
            target_region=target.target_region,
            path=((0, 0, 0), (1, 1, 1)),
        )
        with self.assertRaises(ValueError):
            insert(x, cap.steps - 1, 0, moving)
        with self.assertRaises(ValueError):
            reuse_span(
                Sample(cap.model, grid),
                cap,
                source=moving,
                source_frame=0,
                target_frame=0,
            )

    def test_rejects_invalid_span_or_incompatible_run(self):
        cap = final_step()
        sample = Sample(cap.model, torch.zeros(1, 16, 5, 32, 48))
        args = {
            "source": Inputs(prompt="cup", target_region=(0, 0, 1, 1)),
            "source_frame": 0,
            "target_frame": 0,
        }
        for invalid in (
            {"source_frame": -1},
            {"source_frame": 4, "length": 2},
            {"target_frame": 4, "length": 2},
            {"target_frame": True},
            {"length": 0},
            {"length": 1.5},
            {"strength": float("nan")},
            {"strength": 0},
            {"strength": 1.1},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                reuse_span(sample, cap, **(args | invalid))
        with self.assertRaises(ValueError):
            reuse_span(sample, final_step("qwen-image"), **args)
        with self.assertRaises(ValueError):
            reuse_span(
                sample,
                Capability.load(Path(__file__).resolve().parents[1] / "examples/wan"),
                **args,
            )
