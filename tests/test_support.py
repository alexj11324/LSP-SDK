"""The planner, adapter, CLI and inline worker share one compatibility boundary."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import lsp
from lsp.cli import main
from lsp.keyframes import parse_request

ROOT = Path(__file__).resolve().parents[1] / "examples"


def request(name, **params):
    cap = lsp.Capability.load(ROOT / name)
    data = json.loads((ROOT / name / "inputs.json").read_text()) | params
    return lsp.Request.model_validate_json(
        json.dumps(
            {
                "capability": cap.model_dump(mode="json"),
                "inputs": data,
                "seed": 42,
                "max_inference_steps": cap.steps,
            }
        )
    )


class SupportTests(unittest.TestCase):
    def test_all_shipped_examples_match_their_advertised_workflow(self):
        from PIL import Image

        cases = {
            "camera-return": ("vae", {"source": True}),
            "change-setting": ("t2va", {"source": True}),
            "continue-shot": ("t2va", {"source": True}),
            "minimax-h3": ("t2va", {}),
            "move-object": ("vae", {"source": True}),
            "night-mail": ("fl2va", {"first_frame": True}),
            "qwen-image": ("image", {}),
            "references": ("ref2va", {"references": 2}),
            "reframe": ("vae", {"source": True}),
            "repair-occlusion": ("t2va", {"source": True}),
            "wan": ("t2v", {}),
        }
        self.assertEqual(
            {f.parent.name for f in ROOT.glob("*/capability.json")}, set(cases)
        )
        image = Image.new("RGB", (16, 16))
        for name, (workflow, flags) in cases.items():
            with self.subTest(example=name):
                req = request(name)
                model = req.capability.model
                options = {}
                if flags.get("first_frame"):
                    options["first_frame"] = image
                if flags.get("references"):
                    options["references"] = [image] * flags["references"]
                runtime = lsp.Runtime.local(model.id, model.revision, **options)
                plan = lsp.preflight(req, **flags)
                self.assertEqual(plan["workflow"], workflow)
                self.assertEqual(
                    plan,
                    runtime.plan(req, source="clip" if flags.get("source") else None),
                )
                if flags.get("source") or flags.get("references"):
                    with self.assertRaises((ValueError, TypeError)):
                        lsp.preflight(req, backend="runpod", **flags)
                else:
                    remote = lsp.preflight(req, backend="runpod", **flags)
                    self.assertEqual(remote, plan | {"backend": "runpod"})

    def test_unbound_media_and_bypassed_step_limits_fail_before_loading(self):
        req = request("references")
        with self.assertRaisesRegex(ValueError, "Picture 2"):
            lsp.preflight(req, references=1)
        lsp.preflight(req, pictures=1, last_frame=True)
        for label in ("<Picture 0>", "<Audio 1>", "<Video 1>"):
            with (
                self.subTest(label=label),
                self.assertRaisesRegex(ValueError, "no input bound"),
            ):
                lsp.preflight(request("references", prompt=label), references=2)
        req = request("minimax-h3").model_copy(update={"max_inference_steps": 0})
        model = req.capability.model
        rt = lsp.Runtime.local(model.id, model.revision)
        with (
            patch.object(rt.adapter, "load") as load,
            self.assertRaisesRegex(ValueError, "budget"),
        ):
            rt.execute(req)
        load.assert_not_called()

    def test_planner_matches_cli_without_loading_weights(self):
        goal = lsp.MotionGoal(
            min_span_x=0.5,
            targets=(lsp.PathTarget(seconds=3, xy=(0.12, 0.13), tolerance_px=0.01),),
        )
        req = request("move-object", goal=goal.model_dump(mode="json"))
        plan = lsp.preflight(req, source=True)
        self.assertTrue(plan["motion"]["passed"])
        self.assertEqual(plan["motion"]["kind"], "planned")
        self.assertEqual(plan["motion"]["targets"][0]["frame"], 72)
        with tempfile.TemporaryDirectory() as temp:
            inputs = Path(temp) / "inputs.json"
            inputs.write_text(req.inputs.model_dump_json())
            cmd = [
                "lsp",
                "plan",
                str(ROOT / "move-object"),
                "--source",
                "--max-steps",
                "0",
                "--inputs",
                str(inputs),
            ]
            with (
                patch("sys.argv", cmd),
                patch.object(lsp.Runtime, "local") as load,
                redirect_stdout(StringIO()) as out,
            ):
                main()
            load.assert_not_called()
            self.assertEqual(json.loads(out.getvalue()), plan)
        with self.assertRaisesRegex(ValueError, "planned motion"):
            request(
                "move-object",
                path=[[0, 0.45, 0.5], [1, 0.56, 0.5]],
                goal={"min_span_x": 0.5},
            )

    def test_modalities_have_different_capabilities(self):
        h3 = request("references")
        with self.assertRaisesRegex(ValueError, "attention"):
            lsp.preflight(request("minimax-h3"), references=1)
        self.assertEqual(lsp.preflight(h3, references=9)["workflow"], "ref2va")
        self.assertEqual(
            lsp.preflight(h3, pictures=2, first_frame=True)["workflow"], "fl2va"
        )
        for config in (
            {"references": 10},
            {"references": 1, "pictures": 1},
            {"references": 1, "first_frame": True},
            {"references": 1, "backend": "runpod"},
            {"pictures": 2, "backend": "runpod"},
            {"hook": True, "backend": "runpod"},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                lsp.preflight(h3, **config)
        with self.assertRaisesRegex(ValueError, "first frame"):
            parse_request(
                request("night-mail").model_dump(mode="json"), with_frames=False
            )
        with self.assertRaisesRegex(ValueError, "denoising"):
            lsp.preflight(request("move-object"), source=True, pictures=2)
        with self.assertRaises(TypeError):
            lsp.preflight(request("reframe"), source=True, backend="runpod")
        self.assertEqual(lsp.capabilities("wan")["source_operations"], [])
        self.assertEqual(
            lsp.capabilities("minimax-h3", backend="runpod")["native_reference_images"],
            0,
        )

    def test_visibility_policy_and_transforms_cannot_leak_to_other_workflows(self):
        points = [[0, 0.5, 0.5], [0.5, 1.5, 0.5], [1, 0.1, 0.5]]
        with self.assertRaisesRegex(ValueError, "clip framing"):
            request("move-object", path=points)
        req = request(
            "move-object",
            path=points,
            framing="clip",
            angles=[15],
            scales=[0.8],
            goal=None,
        )
        self.assertEqual(req.inputs.path[1][1], 1.5)
        for bad in (
            {"scales": [0]},
            {"angles": [0, 90]},
            {"camera_offsets": [[0.01, 0.2]]},
        ):
            with self.assertRaises(ValueError):
                request("move-object", **bad)
        for name in ("wan", "qwen-image", "minimax-h3", "reframe"):
            with self.assertRaisesRegex(ValueError, "move-object"):
                request(name, angles=[6])

    def test_registry_roundtrip_keeps_order_and_fails_closed_on_unavailable_role(self):
        req = request("minimax-h3")
        with tempfile.TemporaryDirectory() as tmp:
            sha = lsp.export(req.capability, directory=tmp)
            runtime = lsp.Runtime.local(
                req.capability.model.id, req.capability.model.revision
            )
            with (
                patch.object(runtime.adapter, "load") as load,
                self.assertRaisesRegex(ValueError, "untrusted"),
            ):
                lsp.run(
                    req.capability.id,
                    req.capability.version,
                    directory=tmp,
                    expected_digest="0" * 64,
                    inputs=req.inputs,
                    runtime=runtime,
                    seed=42,
                    budget={"max_inference_steps": 50},
                )
            load.assert_not_called()
            self.assertEqual(sha, req.capability.digest)

    def test_large_unicode_manifest_roundtrip_or_rejection_before_writing(self):
        cap = request("minimax-h3").capability.model_dump(mode="json")
        cap["cues"] = [
            {
                "phrase": "🌏" * 1000,
                "frames": [0, 1],
                "mask_xyxy": [0, 0, 1, 1],
                "start": 0,
                "stop": 1,
                "layers": [i],
                "bias": 1,
            }
            for i in range(8)
        ]
        program = lsp.Capability.model_validate_json(json.dumps(cap))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "program.lsp"
            program.export(path)
            self.assertEqual(lsp.Capability.load(path), program)

    def test_invalid_anchor_cannot_open_a_model(self):
        import torch

        from lsp.scene import Sample

        req = request("minimax-h3")
        runtime = lsp.Runtime.local(
            req.capability.model.id, req.capability.model.revision
        )
        sample = Sample(req.capability.model, torch.zeros(req.latent_shape))
        hook = sample.guide(torch.ones(req.latent_shape[2:]), seed=0, clean=True)
        with (
            patch.object(runtime.adapter, "load") as load,
            self.assertRaisesRegex(ValueError, "seed"),
        ):
            runtime.execute(req, hook=hook)
        load.assert_not_called()

    def test_int8_offload_weights_source_and_cli_plan_flags(self):
        import os

        from lsp.community import community_source

        h3_req = request("minimax-h3")
        vae_req = request("reframe")
        wan_req = request("wan")

        # Reject int8_offload on non-H3, runpod, or non-bool.
        with self.assertRaisesRegex(ValueError, "INT8"):
            lsp.preflight(wan_req, int8_offload=True)
        with self.assertRaisesRegex(ValueError, "INT8"):
            lsp.preflight(h3_req, backend="runpod", int8_offload=True)
        with self.assertRaises(TypeError):
            lsp.preflight(h3_req, int8_offload=1)
        wan_rt = lsp.Runtime.local(
            wan_req.capability.model.id, wan_req.capability.model.revision
        )
        with self.assertRaisesRegex(ValueError, "INT8"):
            lsp.support.adapter_plan(wan_rt.adapter, wan_req, int8_offload=True)

        # Local H3 with explicit int8_offload=True and audio=False.
        rt = lsp.Runtime.local(
            h3_req.capability.model.id,
            h3_req.capability.model.revision,
            int8_offload=True,
            audio=False,
        )
        plan = rt.plan(h3_req)
        self.assertTrue(plan["int8_offload"])
        self.assertFalse(plan["audio"])
        self.assertEqual(
            plan["weights_source"],
            {
                "repo": h3_req.capability.model.id,
                "revision": h3_req.capability.model.revision,
            },
        )
        self.assertEqual(plan, lsp.preflight(h3_req, int8_offload=True, audio=False))

        # Under community_only: local denoising -> int8 True, local VAE-only -> int8 False, runpod -> upstream/False.
        with patch.dict(os.environ, {"LSP_H3_COMMUNITY_ONLY": "1"}):
            comm_denoise = lsp.preflight(h3_req)
            self.assertTrue(comm_denoise["int8_offload"])
            self.assertEqual(comm_denoise["weights_source"], community_source())

            comm_vae = lsp.preflight(vae_req, source=True)
            self.assertFalse(comm_vae["int8_offload"])
            self.assertEqual(comm_vae["weights_source"], community_source())

            remote_h3 = lsp.preflight(h3_req, backend="runpod")
            self.assertFalse(remote_h3["int8_offload"])
            self.assertEqual(
                remote_h3["weights_source"],
                {
                    "repo": h3_req.capability.model.id,
                    "revision": h3_req.capability.model.revision,
                },
            )

        # CLI `lsp plan --no-audio --int8-offload` matches preflight without loading weights.
        with tempfile.TemporaryDirectory() as temp:
            inputs = Path(temp) / "inputs.json"
            inputs.write_text(h3_req.inputs.model_dump_json())
            cmd = [
                "lsp",
                "plan",
                str(ROOT / "minimax-h3"),
                "--max-steps",
                str(h3_req.capability.steps),
                "--inputs",
                str(inputs),
                "--no-audio",
                "--int8-offload",
            ]
            with (
                patch("sys.argv", cmd),
                patch.object(lsp.Runtime, "local") as load,
                redirect_stdout(StringIO()) as out,
            ):
                main()
            load.assert_not_called()
            self.assertEqual(json.loads(out.getvalue()), plan)

    def test_h3_quality_tier_and_warnings_distinguish_smoke_from_acceptance(self):
        # Smoke H3 canvas (384x256) with steps >= 16 -> smoke tier + canvas warning.
        h3_base = request("minimax-h3")
        cap20 = h3_base.capability.model_copy(
            update={
                "steps": 20,
                "attention": None,
                "program": h3_base.capability.program.model_copy(
                    update={"start": 0, "stop": 20}
                ),
            }
        )
        req_canvas_smoke = h3_base.model_copy(
            update={
                "capability": cap20,
                "inputs": h3_base.inputs.model_copy(update={"resolution": "384x256"}),
                "max_inference_steps": 20,
            }
        )
        plan_canvas = lsp.preflight(req_canvas_smoke)
        self.assertEqual(plan_canvas["quality_tier"], "smoke")
        self.assertEqual(len(plan_canvas["quality_warnings"]), 1)
        self.assertIn("384x256", plan_canvas["quality_warnings"][0])

        # Native 1344x768 with under-sampled steps=4 -> smoke tier + terminal jump warning.
        cap4 = cap20.model_copy(
            update={
                "steps": 4,
                "program": cap20.program.model_copy(update={"start": 0, "stop": 4}),
            }
        )
        req_low_steps = req_canvas_smoke.model_copy(
            update={
                "capability": cap4,
                "inputs": req_canvas_smoke.inputs.model_copy(
                    update={"resolution": "1344x768"}
                ),
                "max_inference_steps": 4,
            }
        )
        plan_low_steps = lsp.preflight(req_low_steps)
        self.assertEqual(plan_low_steps["quality_tier"], "smoke")
        self.assertEqual(len(plan_low_steps["quality_warnings"]), 1)
        self.assertIn("steps=4 (< 16)", plan_low_steps["quality_warnings"][0])
        self.assertIn("Euler jump", plan_low_steps["quality_warnings"][0])

        # Both 384x256 and steps=4 -> smoke tier with both warnings.
        req_both = req_low_steps.model_copy(
            update={
                "inputs": req_low_steps.inputs.model_copy(
                    update={"resolution": "384x256"}
                )
            }
        )
        plan_both = lsp.preflight(req_both)
        self.assertEqual(plan_both["quality_tier"], "smoke")
        self.assertEqual(len(plan_both["quality_warnings"]), 2)

        # Native 1344x768 with steps=16 -> acceptance tier, zero warnings.
        cap16 = cap20.model_copy(
            update={
                "steps": 16,
                "program": cap20.program.model_copy(update={"start": 0, "stop": 16}),
            }
        )
        req_accept = req_low_steps.model_copy(
            update={"capability": cap16, "max_inference_steps": 16}
        )
        plan_accept = lsp.preflight(req_accept)
        self.assertEqual(plan_accept["quality_tier"], "acceptance")
        self.assertEqual(plan_accept["quality_warnings"], [])
        rt = lsp.Runtime.local(cap16.model.id, cap16.model.revision)
        self.assertEqual(rt.plan(req_accept), plan_accept)

        # Native 1344x768 VAE-only (steps=0) -> acceptance tier, zero warnings.
        req_vae = request("reframe", resolution="1344x768")
        plan_vae = lsp.preflight(req_vae, source=True)
        self.assertEqual(plan_vae["quality_tier"], "acceptance")
        self.assertEqual(plan_vae["quality_warnings"], [])

        # Non-H3 models remain acceptance tier with zero H3 warnings.
        for name in ("wan", "qwen-image"):
            plan_other = lsp.preflight(request(name))
            self.assertEqual(plan_other["quality_tier"], "acceptance")
            self.assertEqual(plan_other["quality_warnings"], [])
