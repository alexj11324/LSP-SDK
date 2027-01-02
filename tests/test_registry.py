"""Offline checks for immutable versions, shot preflight and local execution."""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from lsp import (
    MODELS,
    Capability,
    LocalProgram,
    Runtime,
    h3_frames,
    h3_model,
    is_h3,
)
from lsp.audio import _inspect, join_audio
from lsp.cli import main
from lsp.contracts import Contract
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


class _VariableDurationInputs(Contract):
    prompt: str


def _variable_duration_local_fn(
    data, *, source=None, seed=0, budget=None, capture=False, runtime=None
):
    return Result(
        [],
        {"prompt": data.prompt, "adapter_frames": runtime.adapter.model.frames},
        h3_model(seconds=10).revision,
    )


def _shot_frames(shot_id, count=124, size=(16, 16)):
    return [
        Image.new("RGB", size, (20 + shot_id * 60, i * 2, (i * 3) % 256))
        for i in range(count)
    ]


def _stereo_tone(freq_l, freq_r, *, frames=124, fps=24, rate=32000):
    n = round(frames * rate / fps)
    t = torch.arange(n, dtype=torch.float32) / rate
    left = 0.25 * torch.sin(2 * math.pi * freq_l * t)
    right = 0.25 * torch.sin(2 * math.pi * freq_r * t)
    return torch.stack((left, right), dim=0)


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
        self.assertEqual(
            result.metrics["shot_sequence"]["origin"]["source_sha256"], "original"
        )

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

    def _export_cap(self, cap):
        entry = self.store.directory / f"{cap.id}@{cap.version}"
        if entry.exists():
            return cap.digest
        return self.store.export(cap)

    def _build_sequence(self, seq_id, cap_specs):
        steps = []
        total_steps = 0
        for cap, input_name in cap_specs:
            digest = self._export_cap(cap)
            steps.append(
                ShotStep(
                    id=cap.id,
                    version=cap.version,
                    input=input_name,
                    sha256=digest,
                )
            )
            total_steps += cap.steps
        seq = ShotSequence(
            id=seq_id,
            version="1.0.0",
            schema_id="lsp.shot-sequence/v1",
            sdk="0.1.0",
            model=MODELS["minimax-h3"],
            total_steps=total_steps,
            steps=tuple(steps),
        )
        return seq, self.store.export(seq)

    def test_chained_continue_preserves_prefix_frames_and_audio(self):
        cont = Capability.load(EXAMPLES / "continue-shot")
        seq, digest = self._build_sequence(
            "double-continue", [(cont, "part1"), (cont, "part2")]
        )
        shot0 = _shot_frames(0)
        shot1 = _shot_frames(1)
        shot2 = _shot_frames(2)
        audio0 = _stereo_tone(220.0, 330.0)
        audio1 = _stereo_tone(440.0, 550.0)
        audio2 = _stereo_tone(660.0, 880.0)
        calls = []

        def edit(runtime, request, source, *, capture):
            calls.append((request.capability.id, source, capture))
            sample = (
                Sample(seq.model, torch.zeros(request.latent_shape))
                if capture
                else None
            )
            if len(calls) == 1:
                seq_audio, seq_rate = join_audio(
                    (audio0, 32000), (audio1, 32000), cut=124, overlap=22, fps=24
                )
                return Result(
                    shot1,
                    {
                        "source_sha256": "orig0",
                        "source_sample_sha256": None,
                        "fps": 24,
                    },
                    seq.model.revision,
                    sample,
                    sequence=shot0 + shot1[22:],
                    audio=audio1,
                    sample_rate=32000,
                    sequence_audio=seq_audio,
                    sequence_sample_rate=seq_rate,
                )
            self.assertTrue((source / "video.mp4").is_file())
            self.assertFalse((source / "sequence.mp4").exists())
            seq_audio, seq_rate = join_audio(
                (audio1, 32000), (audio2, 32000), cut=124, overlap=22, fps=24
            )
            return Result(
                shot2,
                {
                    "source_sha256": "step0",
                    "source_sample_sha256": "sample0",
                    "fps": 24,
                },
                seq.model.revision,
                sample,
                sequence=shot1 + shot2[22:],
                audio=audio2,
                sample_rate=32000,
                sequence_audio=seq_audio,
                sequence_sample_rate=seq_rate,
            )

        cont_inputs = inputs("continue-shot")
        with patch("lsp.shot.edit", side_effect=edit):
            result = self.store.run(
                seq.id,
                seq.version,
                expected_digest=digest,
                inputs={"part1": cont_inputs, "part2": cont_inputs},
                seed=7,
                budget={"max_inference_steps": 60},
                source="original.mp4",
            )
        self.assertEqual(len(result.sequence), 328)
        self.assertEqual(
            [f.tobytes() for f in result.sequence[:124]],
            [f.tobytes() for f in shot0],
        )
        self.assertEqual(
            [f.tobytes() for f in result.sequence[124:226]],
            [f.tobytes() for f in shot1[22:]],
        )
        self.assertEqual(
            [f.tobytes() for f in result.sequence[226:328]],
            [f.tobytes() for f in shot2[22:]],
        )
        s0 = round(124 * 32000 / 24)
        s1 = round(226 * 32000 / 24)
        s2 = round(328 * 32000 / 24)
        ov = round(22 * 32000 / 24)
        self.assertEqual(result.sequence_sample_rate, 32000)
        self.assertEqual(tuple(result.sequence_audio.shape), (2, s2))
        self.assertTrue(torch.equal(result.sequence_audio[:, :s0], audio0))
        self.assertTrue(torch.equal(result.sequence_audio[:, s0:s1], audio1[:, ov:]))
        self.assertTrue(torch.equal(result.sequence_audio[:, s1:s2], audio2[:, ov:]))
        meta = result.metrics["shot_sequence"]
        self.assertEqual(meta["sequence_frames"], 328)
        self.assertEqual(
            meta["segments"],
            [
                {
                    "step": 0,
                    "op": "continue",
                    "cut": 124,
                    "overlap": 22,
                    "global_cut": 124,
                    "active_start": 102,
                    "sequence_frames": 226,
                },
                {
                    "step": 1,
                    "op": "continue",
                    "cut": 124,
                    "overlap": 22,
                    "global_cut": 226,
                    "active_start": 204,
                    "sequence_frames": 328,
                },
            ],
        )

        out = self.root / "chained-out"
        result.save(out)
        video, audio = _inspect(out / "sequence.mp4")
        self.assertEqual(len(video), 328)
        self.assertEqual(
            [p[0] for p in sorted(video)], [Fraction(i, 24) for i in range(328)]
        )
        self.assertIsNotNone(audio)
        self.assertEqual((audio.channels, audio.rate), (2, 32000))
        self.assertLessEqual(abs(audio.start), 0.05)
        self.assertLessEqual(
            abs(audio.samples / audio.rate - 328 / 24), 1024 / 32000 + 0.001
        )
        report = json.loads((out / "run.json").read_text())
        self.assertEqual(report["sequence"], "sequence.mp4")
        self.assertEqual(report["sequence_frames"], 328)
        self.assertEqual(report["sequence_audio"]["status"], "muxed")
        self.assertEqual(report["sequence_audio"]["source"], "sequence")

    def test_continue_followed_by_single_segment_edit_preserves_prefix(self):
        cont = Capability.load(EXAMPLES / "continue-shot")
        for edit_name in ("change-setting", "reframe"):
            with self.subTest(edit=edit_name):
                edit_cap = Capability.load(EXAMPLES / edit_name)
                seq, digest = self._build_sequence(
                    f"continue-then-{edit_name}",
                    [(cont, "extend"), (edit_cap, "finish")],
                )
                shot0 = _shot_frames(0)
                shot1 = _shot_frames(1)
                edited1 = _shot_frames(3)
                audio0 = _stereo_tone(220.0, 330.0)
                audio1 = _stereo_tone(440.0, 550.0)
                edited_audio1 = _stereo_tone(770.0, 990.0)
                calls = []

                def edit(
                    runtime,
                    request,
                    source,
                    *,
                    capture,
                    calls=calls,
                    seq=seq,
                    shot0=shot0,
                    shot1=shot1,
                    edited1=edited1,
                    audio0=audio0,
                    audio1=audio1,
                    edited_audio1=edited_audio1,
                ):
                    calls.append(request.capability.program.op)
                    sample = (
                        Sample(seq.model, torch.zeros(request.latent_shape))
                        if capture
                        else None
                    )
                    if len(calls) == 1:
                        seq_audio, seq_rate = join_audio(
                            (audio0, 32000),
                            (audio1, 32000),
                            cut=124,
                            overlap=22,
                            fps=24,
                        )
                        return Result(
                            shot1,
                            {
                                "source_sha256": "orig0",
                                "source_sample_sha256": None,
                                "fps": 24,
                            },
                            seq.model.revision,
                            sample,
                            sequence=shot0 + shot1[22:],
                            audio=audio1,
                            sample_rate=32000,
                            sequence_audio=seq_audio,
                            sequence_sample_rate=seq_rate,
                        )
                    return Result(
                        edited1,
                        {
                            "source_sha256": "step0",
                            "source_sample_sha256": "sample0",
                            "fps": 24,
                        },
                        seq.model.revision,
                        sample,
                        audio=edited_audio1,
                        sample_rate=32000,
                    )

                with patch("lsp.shot.edit", side_effect=edit):
                    result = self.store.run(
                        seq.id,
                        seq.version,
                        expected_digest=digest,
                        inputs={
                            "extend": inputs("continue-shot"),
                            "finish": inputs(edit_name),
                        },
                        seed=7,
                        budget={"max_inference_steps": seq.total_steps},
                        source="original.mp4",
                    )
                self.assertEqual(len(result.sequence), 226)
                self.assertEqual(
                    [f.tobytes() for f in result.sequence[:102]],
                    [f.tobytes() for f in shot0[:102]],
                )
                self.assertEqual(
                    [f.tobytes() for f in result.sequence[102:226]],
                    [f.tobytes() for f in edited1],
                )
                prefix_samples = round(102 * 32000 / 24)
                total_samples = round(226 * 32000 / 24)
                self.assertEqual(result.sequence_sample_rate, 32000)
                self.assertEqual(tuple(result.sequence_audio.shape), (2, total_samples))
                self.assertTrue(
                    torch.equal(
                        result.sequence_audio[:, :prefix_samples],
                        audio0[:, :prefix_samples],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        result.sequence_audio[:, prefix_samples:], edited_audio1
                    )
                )
                meta = result.metrics["shot_sequence"]
                self.assertEqual(meta["sequence_frames"], 226)
                self.assertEqual(
                    meta["segments"][-1],
                    {
                        "step": 1,
                        "op": edit_name,
                        "active_start": 102,
                        "sequence_frames": 226,
                    },
                )
                out = self.root / f"out-{edit_name}"
                result.save(out)
                video, audio = _inspect(out / "sequence.mp4")
                self.assertEqual(len(video), 226)
                self.assertIsNotNone(audio)
                self.assertEqual((audio.channels, audio.rate), (2, 32000))
                self.assertLessEqual(
                    abs(audio.samples / audio.rate - 226 / 24),
                    1024 / 32000 + 0.001,
                )

    def test_single_segment_edit_followed_by_two_continues(self):
        setting = Capability.load(EXAMPLES / "change-setting")
        cont = Capability.load(EXAMPLES / "continue-shot")
        seq, digest = self._build_sequence(
            "edit-then-double-continue",
            [(setting, "restyle"), (cont, "part1"), (cont, "part2")],
        )
        edited0 = _shot_frames(0)
        shot1 = _shot_frames(1)
        shot2 = _shot_frames(2)
        edited_audio0 = _stereo_tone(220.0, 330.0)
        audio1 = _stereo_tone(440.0, 550.0)
        audio2 = _stereo_tone(660.0, 880.0)
        step_index = 0

        def edit(runtime, request, source, *, capture):
            nonlocal step_index
            idx = step_index
            step_index += 1
            sample = (
                Sample(seq.model, torch.zeros(request.latent_shape))
                if capture
                else None
            )
            if idx == 0:
                return Result(
                    edited0,
                    {
                        "source_sha256": "orig0",
                        "source_sample_sha256": None,
                        "fps": 24,
                    },
                    seq.model.revision,
                    sample,
                    audio=edited_audio0,
                    sample_rate=32000,
                )
            if idx == 1:
                seq_audio, seq_rate = join_audio(
                    (edited_audio0, 32000),
                    (audio1, 32000),
                    cut=124,
                    overlap=22,
                    fps=24,
                )
                return Result(
                    shot1,
                    {
                        "source_sha256": "step0",
                        "source_sample_sha256": "sample0",
                        "fps": 24,
                    },
                    seq.model.revision,
                    sample,
                    sequence=edited0 + shot1[22:],
                    audio=audio1,
                    sample_rate=32000,
                    sequence_audio=seq_audio,
                    sequence_sample_rate=seq_rate,
                )
            seq_audio, seq_rate = join_audio(
                (audio1, 32000), (audio2, 32000), cut=124, overlap=22, fps=24
            )
            return Result(
                shot2,
                {
                    "source_sha256": "step1",
                    "source_sample_sha256": "sample1",
                    "fps": 24,
                },
                seq.model.revision,
                sample,
                sequence=shot1 + shot2[22:],
                audio=audio2,
                sample_rate=32000,
                sequence_audio=seq_audio,
                sequence_sample_rate=seq_rate,
            )

        cont_inputs = inputs("continue-shot")
        with patch("lsp.shot.edit", side_effect=edit):
            result = self.store.run(
                seq.id,
                seq.version,
                expected_digest=digest,
                inputs={
                    "restyle": inputs("change-setting"),
                    "part1": cont_inputs,
                    "part2": cont_inputs,
                },
                seed=7,
                budget={"max_inference_steps": 90},
                source="original.mp4",
            )
        self.assertEqual(len(result.sequence), 328)
        self.assertEqual(
            [f.tobytes() for f in result.sequence[:124]],
            [f.tobytes() for f in edited0],
        )
        self.assertEqual(
            [f.tobytes() for f in result.sequence[124:226]],
            [f.tobytes() for f in shot1[22:]],
        )
        self.assertEqual(
            [f.tobytes() for f in result.sequence[226:328]],
            [f.tobytes() for f in shot2[22:]],
        )
        s0 = round(124 * 32000 / 24)
        s1 = round(226 * 32000 / 24)
        s2 = round(328 * 32000 / 24)
        ov = round(22 * 32000 / 24)
        self.assertEqual(tuple(result.sequence_audio.shape), (2, s2))
        self.assertTrue(torch.equal(result.sequence_audio[:, :s0], edited_audio0))
        self.assertTrue(torch.equal(result.sequence_audio[:, s0:s1], audio1[:, ov:]))
        self.assertTrue(torch.equal(result.sequence_audio[:, s1:s2], audio2[:, ov:]))
        meta = result.metrics["shot_sequence"]
        self.assertEqual(meta["sequence_frames"], 328)
        self.assertEqual(
            [seg["active_start"] for seg in meta["segments"]], [0, 102, 204]
        )
        self.assertEqual(
            [seg["sequence_frames"] for seg in meta["segments"]], [124, 226, 328]
        )

    def test_muted_runtime_produces_silent_chained_sequence(self):
        cont = Capability.load(EXAMPLES / "continue-shot")
        seq, digest = self._build_sequence(
            "muted-double-continue", [(cont, "part1"), (cont, "part2")]
        )
        shot0 = _shot_frames(0)
        shot1 = _shot_frames(1)
        shot2 = _shot_frames(2)
        calls = 0

        def edit(runtime, request, source, *, capture):
            nonlocal calls
            calls += 1
            sample = (
                Sample(seq.model, torch.zeros(request.latent_shape))
                if capture
                else None
            )
            if calls == 1:
                return Result(
                    shot1,
                    {
                        "source_sha256": "orig0",
                        "source_sample_sha256": None,
                        "fps": 24,
                    },
                    seq.model.revision,
                    sample,
                    sequence=shot0 + shot1[22:],
                )
            return Result(
                shot2,
                {
                    "source_sha256": "step0",
                    "source_sample_sha256": "sample0",
                    "fps": 24,
                },
                seq.model.revision,
                sample,
                sequence=shot1 + shot2[22:],
            )

        runtime = Runtime.local(
            MODELS["minimax-h3"].id, MODELS["minimax-h3"].revision, audio=False
        )
        cont_inputs = inputs("continue-shot")
        with patch("lsp.shot.edit", side_effect=edit):
            result = self.store.run(
                seq.id,
                seq.version,
                expected_digest=digest,
                inputs={"part1": cont_inputs, "part2": cont_inputs},
                seed=7,
                budget={"max_inference_steps": 60},
                source="original.mp4",
                runtime=runtime,
            )
        self.assertEqual(len(result.sequence), 328)
        self.assertIsNone(result.sequence_audio)
        self.assertIsNone(result.sequence_sample_rate)
        out = self.root / "muted-out"
        result.save(out)
        video, audio = _inspect(out / "sequence.mp4")
        self.assertEqual(len(video), 328)
        self.assertIsNone(audio)

    def test_preflight_rejects_continuation_cut_inside_preceding_overlap(self):
        base = Capability.load(EXAMPLES / "continue-shot")
        wide = base.model_copy(
            update={
                "id": "continue-wide",
                "attention": None,
                "program": base.program.model_copy(update={"overlap": 56}),
            }
        )
        too_early = base.model_copy(
            update={
                "id": "continue-early",
                "attention": None,
                "program": base.program.model_copy(
                    update={"overlap": 22, "after_frames": 39}
                ),
            }
        )
        bad_seq, bad_digest = self._build_sequence(
            "bad-overlap-chain", [(wide, "part1"), (too_early, "part2")]
        )
        cont_inputs = inputs("continue-shot")
        with (
            patch.object(Runtime, "local") as local,
            patch("lsp.shot.edit") as edit,
            self.assertRaisesRegex(ValueError, "preceding overlap"),
        ):
            self.store.run(
                bad_seq.id,
                bad_seq.version,
                expected_digest=bad_digest,
                inputs={"part1": cont_inputs, "part2": cont_inputs},
                seed=7,
                budget={"max_inference_steps": 60},
                source="original.mp4",
            )
        local.assert_not_called()
        edit.assert_not_called()

        # Verify valid custom cuts: cut=100 (overlap=22) then cut=80 (overlap=22) -> 260 frames.
        cut_100 = base.model_copy(
            update={
                "id": "continue-cut-100",
                "attention": None,
                "program": base.program.model_copy(
                    update={"overlap": 22, "after_frames": 100}
                ),
            }
        )
        cut_80 = base.model_copy(
            update={
                "id": "continue-cut-80",
                "attention": None,
                "program": base.program.model_copy(
                    update={"overlap": 22, "after_frames": 80}
                ),
            }
        )
        ok_seq, ok_digest = self._build_sequence(
            "custom-cut-chain", [(cut_100, "part1"), (cut_80, "part2")]
        )
        shot0, shot1, shot2 = _shot_frames(0), _shot_frames(1), _shot_frames(2)
        audio0 = _stereo_tone(220.0, 330.0)
        audio1 = _stereo_tone(440.0, 550.0)
        audio2 = _stereo_tone(660.0, 880.0)
        calls = 0

        def run_custom(runtime, request, source, *, capture):
            nonlocal calls
            calls += 1
            sample = (
                Sample(ok_seq.model, torch.zeros(request.latent_shape))
                if capture
                else None
            )
            if calls == 1:
                seq_audio, seq_rate = join_audio(
                    (audio0, 32000), (audio1, 32000), cut=100, overlap=22, fps=24
                )
                return Result(
                    shot1,
                    {"source_sha256": "orig0", "source_sample_sha256": None, "fps": 24},
                    ok_seq.model.revision,
                    sample,
                    sequence=shot0[:100] + shot1[22:],
                    audio=audio1,
                    sample_rate=32000,
                    sequence_audio=seq_audio,
                    sequence_sample_rate=seq_rate,
                )
            return Result(
                shot2,
                {"source_sha256": "step0", "source_sample_sha256": "s0", "fps": 24},
                ok_seq.model.revision,
                sample,
                sequence=shot1[:80] + shot2[22:],
                audio=audio2,
                sample_rate=32000,
            )

        with patch("lsp.shot.edit", side_effect=run_custom):
            result = self.store.run(
                ok_seq.id,
                ok_seq.version,
                expected_digest=ok_digest,
                inputs={"part1": cont_inputs, "part2": cont_inputs},
                seed=7,
                budget={"max_inference_steps": 60},
                source="original.mp4",
            )
        self.assertEqual(len(result.sequence), 260)
        self.assertEqual(
            [f.tobytes() for f in result.sequence[:100]],
            [f.tobytes() for f in shot0[:100]],
        )
        self.assertEqual(
            [f.tobytes() for f in result.sequence[100:158]],
            [f.tobytes() for f in shot1[22:80]],
        )
        self.assertEqual(
            [f.tobytes() for f in result.sequence[158:260]],
            [f.tobytes() for f in shot2[22:]],
        )
        self.assertEqual(
            tuple(result.sequence_audio.shape), (2, round(260 * 32000 / 24))
        )

    def test_chained_continue_recovers_source_audio_when_step0_omits_sequence_audio(
        self,
    ):
        cont = Capability.load(EXAMPLES / "continue-shot")
        seq, digest = self._build_sequence(
            "fallback-audio-chain", [(cont, "part1"), (cont, "part2")]
        )
        shot0, shot1, shot2 = _shot_frames(0), _shot_frames(1), _shot_frames(2)
        audio0 = _stereo_tone(220.0, 330.0)
        audio1 = _stereo_tone(440.0, 550.0)
        audio2 = _stereo_tone(660.0, 880.0)
        source_dir = self.root / "source-clip"
        Result(
            shot0,
            {"fps": 24},
            seq.model.revision,
            audio=audio0,
            sample_rate=32000,
        ).save(source_dir)
        calls = 0

        def edit(runtime, request, source, *, capture):
            nonlocal calls
            calls += 1
            sample = (
                Sample(seq.model, torch.zeros(request.latent_shape))
                if capture
                else None
            )
            if calls == 1:
                return Result(
                    shot1,
                    {"source_sha256": "orig0", "source_sample_sha256": None, "fps": 24},
                    seq.model.revision,
                    sample,
                    sequence=shot0 + shot1[22:],
                    audio=audio1,
                    sample_rate=32000,
                )
            return Result(
                shot2,
                {"source_sha256": "step0", "source_sample_sha256": "s0", "fps": 24},
                seq.model.revision,
                sample,
                sequence=shot1 + shot2[22:],
                audio=audio2,
                sample_rate=32000,
            )

        cont_inputs = inputs("continue-shot")
        with patch("lsp.shot.edit", side_effect=edit):
            result = self.store.run(
                seq.id,
                seq.version,
                expected_digest=digest,
                inputs={"part1": cont_inputs, "part2": cont_inputs},
                seed=7,
                budget={"max_inference_steps": 60},
                source=source_dir,
            )
        s0 = round(124 * 32000 / 24)
        s1 = round(226 * 32000 / 24)
        s2 = round(328 * 32000 / 24)
        ov = round(22 * 32000 / 24)
        self.assertEqual(len(result.sequence), 328)
        self.assertEqual(tuple(result.sequence_audio.shape), (2, s2))
        self.assertGreater(float(result.sequence_audio[:, :s0].abs().mean()), 0.05)
        self.assertTrue(torch.equal(result.sequence_audio[:, s0:s1], audio1[:, ov:]))
        self.assertTrue(torch.equal(result.sequence_audio[:, s1:s2], audio2[:, ov:]))

    def test_top_level_h3_duration_exports_and_local_program_support(self):
        model_10s = h3_model(seconds=10)
        self.assertEqual(h3_frames(10), 243)
        self.assertEqual(model_10s.frames, 243)
        self.assertTrue(is_h3(model_10s))
        self.assertFalse(is_h3(MODELS["wan"]))

        program = LocalProgram(
            id="variable-h3-local",
            version="0.1.0",
            model=model_10s,
            scope="10s variable duration local check",
            total_steps=30,
            function=_variable_duration_local_fn,
            input_schema=_VariableDurationInputs,
        )
        digest = self.store.export(program)
        loaded = self.store.load(program.id, program.version, expected_digest=digest)
        self.assertEqual(loaded.model, model_10s)

        runtime = Runtime.local(MODELS["minimax-h3"].id, MODELS["minimax-h3"].revision)
        result = self.store.run(
            program.id,
            program.version,
            expected_digest=digest,
            inputs={"prompt": "ten second shot"},
            seed=11,
            budget={"max_inference_steps": 30},
            runtime=runtime,
            local=program,
        )
        self.assertEqual(result.metrics["prompt"], "ten second shot")
        self.assertEqual(result.metrics["adapter_frames"], 124)

    def test_source_audio_fails_closed_on_corrupted_or_multichannel_media(self):
        import subprocess

        import imageio_ffmpeg

        from lsp.registry import _source_audio

        harbor = Path(__file__).resolve().parents[1] / "docs" / "assets" / "harbor.mp4"
        # Silent clip genuinely lacking audio still returns (None, None).
        self.assertEqual(_source_audio(harbor, frames=124, fps=24), (None, None))

        # Corrupted media file must fail closed instead of returning silent audio.
        corrupt = self.root / "corrupt.mp4"
        corrupt.write_bytes(b"not a valid mp4 container")
        with self.assertRaises((OSError, ValueError, RuntimeError)):
            _source_audio(corrupt, frames=124, fps=24)

        # 5.1 surround audio must fail closed instead of silently dropping audio.
        surround = self.root / "surround51.mp4"
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-loglevel",
                "error",
                "-xerror",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=384x256:r=24:d=0.5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.5,aformat=channel_layouts=5.1",
                "-frames:v",
                "12",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "aac",
                "-ac",
                "6",
                "-shortest",
                str(surround),
            ],
            check=True,
        )
        with self.assertRaisesRegex(ValueError, "mono or stereo"):
            _source_audio(surround, frames=12, fps=24)

    def test_registry_run_passes_model_frames_to_runtime_local_for_h3(self):
        model_243 = h3_model(frames=243)
        base = Capability.load(EXAMPLES / "minimax-h3")
        cap_243 = base.model_copy(
            update={"id": "h3-ten-sec", "model": model_243, "attention": None}
        )
        digest = self.store.export(cap_243)
        dummy_rt = Runtime.local(model_243.id, model_243.revision, frames=243)
        fake_res = Result([], {"ok": True}, model_243.revision)
        with (
            patch.object(Runtime, "local", return_value=dummy_rt) as local_mock,
            patch.object(Runtime, "execute", return_value=fake_res),
        ):
            self.store.run(
                cap_243.id,
                cap_243.version,
                expected_digest=digest,
                inputs=inputs("minimax-h3"),
                seed=7,
                budget={"max_inference_steps": cap_243.steps},
            )
        local_mock.assert_called_once_with(model_243.id, model_243.revision, frames=243)
