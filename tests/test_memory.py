import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import torch

from lsp import Capability, Inputs
from lsp.contracts import ShotProgram
from lsp.memory import SceneMemory, reuse_span, stitch_shots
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

    def test_portable_selection_follows_track_in_new_shot(self):
        cap = final_step()
        grid = torch.zeros(1, 16, 5, 32, 48)
        grid[:, :, 1, :8, 6:18] = 2
        grid[:, :, 2, :8, 12:24] = 4
        source = Inputs(
            prompt="cup",
            target_region=(0, 0, 0.25, 0.25),
            path=((0, 0.125, 0.125), (1, 0.625, 0.125)),
        )
        sample = Sample(cap.model, grid)
        memory = SceneMemory()
        memory.save("kitchen", sample, light="morning")
        memory.save("private", sample, note="not for export")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret = root / "personal.txt"
            secret.write_text("must stay outside the archive")
            memory.save(
                "杯/子",
                sample,
                source=source,
                identity="chipped cup",
                pose={"handle": "left"},
                references=[str(secret)],
            )
            folder = root / "snapshot"
            memory.dump(folder, names=["kitchen", "杯/子"])
            self.assertEqual(
                {f.name for f in folder.iterdir()},
                {"memory.json", "0.safetensors", "1.safetensors"},
            )
            manifest = (folder / "memory.json").read_text()
            self.assertNotIn("not for export", manifest)
            self.assertNotIn(secret.read_text(), manifest)
            secret.unlink()
            moved = folder.rename(root / "new-project")
            restored = SceneMemory.load(moved)
            with self.assertRaises(FileExistsError):
                memory.dump(moved, names=["private"])

        self.assertEqual(restored.names, ("kitchen", "杯/子"))
        loaded, facts = restored.recall("杯/子")
        self.assertEqual(loaded.model, sample.model)
        self.assertEqual(loaded.grid.device.type, "cpu")
        self.assertEqual(facts["source"], source)
        self.assertEqual(facts["references"], [str(secret)])
        self.assertEqual(facts["identity"], "chipped cup")
        self.assertEqual(facts["pose"], {"handle": "left"})
        loaded.grid.zero_()
        with self.assertRaises(ValueError):
            restored.reuse("kitchen", cap)
        with self.assertRaises(ValueError):
            restored.reuse("杯/子", final_step("qwen-image"))
        hook = restored.reuse("杯/子", cap, source_frame=1, target_frame=3, length=2)
        target = Inputs(prompt="cup", target_region=(0.5, 0.75, 0.75, 1))
        blank = torch.zeros_like(grid)
        expected = blank.clone()
        expected[:, :, 3, 24:, 24:36] = 2
        expected[:, :, 4, 24:, 24:36] = 4
        torch.testing.assert_close(hook(blank, cap.steps - 1, 0, target), expected)

    def test_invalid_snapshots(self):
        sample = Sample(final_step().model, torch.zeros(1, 16, 5, 32, 48))
        memory = SceneMemory()
        memory.save("scene", sample)
        memory.save("bad", sample, weight=float("nan"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "snapshot"
            for names in ([], ["scene", "scene"], ["bad"]):
                with self.assertRaises(ValueError):
                    memory.dump(root, names=names)
                self.assertFalse(root.exists())
            memory.dump(root, names=["scene"])
            manifest = root / "memory.json"
            original = json.loads(manifest.read_text())
            slot = original["slots"][0]
            for patch in (
                {"version": 2},
                {"format": "other"},
                {"slots": [slot, slot]},
                {"slots": [slot | {"path": "../other.safetensors"}]},
                {"slots": [slot | {"source": {"target_region": [1, 0, 0, 1]}}]},
                {"slots": [slot | {"facts": {"bad": float("inf")}}]},
            ):
                manifest.write_text(json.dumps(original | patch))
                with self.subTest(patch=patch), self.assertRaises(ValueError):
                    SceneMemory.load(root)
            manifest.write_text(json.dumps(original))
            data = root / "0.safetensors"
            outside = data.rename(root.parent / "outside")
            data.symlink_to(outside)
            with self.assertRaises(ValueError):
                SceneMemory.load(root)
            data.unlink()
            data.write_bytes(outside.read_bytes() + b"changed")
            with self.assertRaises(ValueError):
                SceneMemory.load(root)

    def test_continuation_chain_skips_each_overlap_once(self):
        a, b, c = (list(range(i, i + 124)) for i in (0, 200, 400))
        full = ShotProgram(op="continue", overlap=22)
        cut = ShotProgram(op="continue", overlap=5, after_frames=90)
        self.assertEqual(stitch_shots(a, [(full, b), (cut, c)]), a + b[22:90] + c[5:])
        self.assertEqual(len(stitch_shots(a, [(full, b), (full, c)])), 328)
        small = SimpleNamespace(size=(384, 256))
        large = SimpleNamespace(size=(1344, 768))
        for first, rest in (
            ([small] * 124, [(full, [large] * 124)]),
            (a[:-1], []),
            (a, [(full, b[:-1])]),
            (a, [(ShotProgram(op="reframe"), b)]),
            (a, [(full.model_copy(update={"overlap": 7}), b)]),
            (
                a,
                [
                    (full, b),
                    (ShotProgram(op="continue", overlap=5, after_frames=12), c),
                ],
            ),
        ):
            with self.assertRaises(ValueError):
                stitch_shots(first, rest)
