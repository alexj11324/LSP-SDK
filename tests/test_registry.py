"""Offline checks for immutable versions, shot preflight and local execution."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from lsp import MODELS, Capability, Runtime
from lsp.cli import main
from lsp.registry import Registry, ShotSequence, ShotStep
from lsp.runtime import Result
from lsp.scene import Sample

if __package__:
    from .test_runtime import Fixture
else:
    from test_runtime import Fixture


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def inputs(name):
    return json.loads((EXAMPLES / name / "inputs.json").read_text())


class RegistryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Registry(self.root / "library")
        self.cap = Capability.load(EXAMPLES / "qwen-image")

    def cli(self, *args):
        argv = [
            "lsp",
            "registry",
            *map(str, args),
            "--directory",
            str(self.store.directory),
        ]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()) as out:
            main()
        return out.getvalue().strip()

    def test_cli_and_python_reuse_program_with_new_inputs(self):
        cap = self.cap
        digest = self.cli("export", EXAMPLES / "qwen-image")
        self.assertEqual(digest, cap.digest)
        key = (cap.id, cap.version, "--sha256", digest)
        self.assertEqual(Capability.model_validate_json(self.cli("load", *key)), cap)
        runtime = Runtime(Fixture("qwen-image"))
        with patch.object(Runtime, "local", return_value=runtime):
            media = self.cli(
                "run",
                *key,
                "--inputs",
                EXAMPLES / "qwen-image/inputs.json",
                "--output",
                self.root / "first",
                "--max-steps",
                "12",
            )
        self.assertTrue(Path(media).is_file())
        result = self.store.run(
            cap.id,
            cap.version,
            expected_digest=digest,
            inputs=inputs("qwen-image") | {"prompt": "A second object"},
            seed=4,
            budget={"max_inference_steps": 12},
            runtime=runtime,
        )
        self.assertEqual(result.metrics["capability_digest"], digest)
        self.assertEqual(
            result.metrics["request"]["inputs"]["prompt"], "A second object"
        )

    def test_immutable_versions_and_pinned_lookup(self):
        cap = self.cap
        self.store.export(cap)
        newer = cap.model_copy(update={"version": "0.2.0"})
        self.store.export(newer)
        with self.assertRaises(FileExistsError):
            self.store.export(cap.model_copy(update={"steps": 13}))
        for name, version, digest in (
            (cap.id, cap.version, newer.digest),
            (cap.id, cap.version, None),
            ("../outside", cap.version, cap.digest),
            (cap.id, "1/../../0.1.0", cap.digest),
        ):
            with self.assertRaises(ValueError):
                self.store.load(name, version, expected_digest=digest)
        self.assertEqual(
            self.store.load(cap.id, cap.version, expected_digest=cap.digest), cap
        )
        path = self.store.directory / f"{cap.id}@{cap.version}" / "capability.lsp"
        path.unlink()
        newer.export(path)
        with self.assertRaisesRegex(ValueError, "identity"):
            self.store.load(cap.id, cap.version, expected_digest=newer.digest)
        path.unlink()
        path.symlink_to(self.store.directory / f"{cap.id}@{newer.version}" / path.name)
        with self.assertRaises(ValueError):
            self.store.load(cap.id, cap.version, expected_digest=newer.digest)

    def sequence(self):
        steps = []
        for name in ("change-setting", "continue-shot"):
            cap = Capability.load(EXAMPLES / name)
            steps.append(
                ShotStep(
                    id=cap.id,
                    version=cap.version,
                    input=name,
                    sha256=self.store.export(cap),
                )
            )
        return ShotSequence(
            id="compose",
            version="1.0.0",
            schema_id="lsp.shot-sequence/v1",
            sdk="0.1.0",
            model=MODELS["minimax-h3"],
            total_steps=60,
            steps=tuple(steps),
        )

    def test_only_declared_shot_dependencies(self):
        seq = self.sequence()
        step = seq.steps[1]
        cap = self.cap
        self.store.export(cap)
        wrong = ShotStep(
            id=cap.id, version=cap.version, input="still", sha256=cap.digest
        )
        for bad in (
            {"total_steps": 30},
            {"model": MODELS["wan"]},
            {"steps": (seq.steps[0], wrong)},
            {"steps": (seq.steps[0], step.model_copy(update={"sha256": "0" * 64}))},
            {"sdk": "2.0.0"},
        ):
            with self.assertRaises((TypeError, ValueError)):
                self.store.export(seq.model_copy(update=bad))
        path = self.root / "sequence.json"
        raw = seq.model_dump(mode="json")
        raw["steps"][1]["code"] = "import os"
        path.write_text(json.dumps(raw))
        with self.assertRaises(ValueError):
            self.cli("export", path, "--sequence")
        self.assertFalse((self.store.directory / "compose@1.0.0").exists())

    def test_preflight_all_inputs_and_pins_before_execution(self):
        seq = self.sequence()
        digest = self.store.export(seq)
        args = {s.input: inputs(s.input) for s in seq.steps}
        options = {
            "inputs": args,
            "seed": 7,
            "source": "original.mp4",
            "expected_digest": digest,
            "budget": {"max_inference_steps": 60},
        }
        with patch.object(Runtime, "local") as local:
            for bad in (
                {"expected_digest": "0" * 64},
                {"budget": {"max_inference_steps": 59}},
                {"source": None},
                {"budget": {"max_inference_steps": True}},
                {"inputs": args | {"extra": {}}},
                {"inputs": {}},
                {
                    "inputs": args
                    | {"continue-shot": args["continue-shot"] | {"prompt": ""}}
                },
                {
                    "inputs": args
                    | {
                        "change-setting": args["change-setting"]
                        | {"resolution": "384x256"}
                    }
                },
            ):
                with self.subTest(fields=bad.keys()), self.assertRaises(ValueError):
                    self.store.run(seq.id, seq.version, **(options | bad))
            last = seq.steps[-1]
            dep = self.store.directory / f"{last.id}@{last.version}" / "capability.lsp"
            dep.unlink()
            cap = Capability.load(EXAMPLES / last.id)
            cap.model_copy(update={"steps": 31}).export(dep)
            with self.assertRaisesRegex(ValueError, "untrusted"):
                self.store.run(seq.id, seq.version, **options)
            local.assert_not_called()

    def test_sequence_handoff_and_capture(self):
        seq = self.sequence()
        path = self.root / "sequence.json"
        path.write_text(seq.model_dump_json())
        digest = self.cli("export", path, "--sequence")
        self.assertEqual(
            self.store.load(seq.id, seq.version, expected_digest=digest), seq
        )
        seen = []

        def edit(runtime, request, source, *, capture):
            seen.append(
                (request.capability.id, source, capture, request.max_inference_steps)
            )
            if len(seen) == 2:
                self.assertEqual(
                    Sample.load(source / "sample.safetensors").model, seq.model
                )
                self.assertTrue((source / "run.json").is_file())
            sample = (
                Sample(seq.model, torch.zeros(request.latent_shape))
                if capture
                else None
            )
            return Result(
                [Image.new("RGB", (8, 8))],
                {"source_sha256": "original", "source_sample_sha256": None},
                seq.model.revision,
                sample,
            )

        with patch("lsp.shot.edit", side_effect=edit):
            result = self.store.run(
                seq.id,
                seq.version,
                expected_digest=digest,
                inputs={s.input: inputs(s.input) for s in seq.steps},
                seed=7,
                budget={"max_inference_steps": 60},
                source="original.mp4",
            )
        self.assertEqual(seen[0], ("change-setting", "original.mp4", True, 30))
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[1][0], "continue-shot")
        self.assertEqual(seen[1][2:], (False, 30))
        self.assertFalse(seen[1][1].exists())
        self.assertIsNone(result.sample)
        self.assertEqual(result.metrics["shot_sequence"]["sha256"], digest)

        report = self.root / "run.json"
        report.write_text(json.dumps(result.metrics))
        argv = [
            "lsp",
            "replay",
            str(report),
            "--output",
            str(self.root / "out"),
            "--max-steps",
            "60",
        ]
        with (
            patch("sys.argv", argv),
            redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("registry run", err.getvalue())

    def test_failed_sequence_cleans_staging(self):
        seq = self.sequence()
        digest = self.store.export(seq)
        path = self.root / "inputs.json"
        path.write_text(json.dumps({s.input: inputs(s.input) for s in seq.steps}))
        output = self.root / "failed"
        staged = []

        def fail(result, directory):
            staged.append(directory)
            directory.mkdir()
            raise OSError("disk full")

        sample = Sample(seq.model, torch.zeros(seq.model.grid_shape((384, 256))))
        with (
            patch(
                "lsp.shot.edit", return_value=Result([], {}, seq.model.revision, sample)
            ) as edit,
            patch.object(Result, "save", fail),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            self.cli(
                "run",
                seq.id,
                seq.version,
                "--sha256",
                digest,
                "--inputs",
                path,
                "--source",
                "original.mp4",
                "--output",
                output,
                "--max-steps",
                60,
            )
        edit.assert_called_once()
        self.assertFalse(staged[0].exists())
        self.assertFalse(output.exists())
