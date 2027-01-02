"""Offline request isolation and attention-only sampler checks."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import torch

from lsp import Capability, Request, Runtime

if __package__:
    from . import test_h3_keyframes as fixture
    from .test_runtime import Fixture, payload
else:
    import test_h3_keyframes as fixture
    from test_runtime import Fixture, payload


class RuntimeIsolationTests(unittest.TestCase):
    def setUp(self):
        self.adapter = Fixture("qwen-image")
        self.runtime = Runtime(self.adapter)
        self.request = Request.model_validate_json(json.dumps(payload("qwen-image")))

    def test_single_pipeline_is_exclusive_but_independent_runtimes_can_run(self):
        entered, release, waiting, loaded = Event(), Event(), Event(), Event()

        def hold(x, *_):
            entered.set()
            self.assertTrue(release.wait(10))
            return x + 1

        def second():
            waiting.set()
            return self.runtime.execute(self.request)

        def load():
            loaded.set()
            return Fixture.load(self.adapter)

        with ThreadPoolExecutor(3) as pool:
            first = pool.submit(self.runtime.execute, self.request, hook=hold)
            try:
                self.assertTrue(entered.wait(5))
                with patch.object(self.adapter, "load", side_effect=load):
                    other = pool.submit(second)
                    self.assertTrue(waiting.wait(5))
                    independent = Runtime(Fixture("qwen-image"))
                    pool.submit(independent.execute, self.request).result(timeout=5)
                    self.assertFalse(loaded.is_set())
                    release.set()
                    other.result(timeout=5)
                    self.assertTrue(loaded.is_set())
            finally:
                release.set()
            first.result(timeout=5)

    def test_shot_can_reenter_the_same_runtime_on_its_thread(self):
        from lsp.runtime import Result

        request = Request.model_validate_json(json.dumps(payload("reframe")))
        model = request.capability.model
        runtime = Runtime.local(model.id, model.revision)

        def edit(rt, req, source, *, capture):
            if source == "outer":
                return rt.execute(req, source="inner")
            return Result([], {}, model.revision)

        with patch("lsp.shot.edit", side_effect=edit) as dispatch:
            result = runtime.execute(request, source="outer")
        self.assertEqual(dispatch.call_count, 2)
        self.assertFalse(result.metrics["external_attention"])

    def test_weight_mutation_poisoning_survives_the_failed_call(self):
        def mutate(x, *_):
            self.adapter.layer.weight.add_(1)
            raise ValueError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "parameters changed"):
            self.runtime.execute(self.request, hook=mutate)
        with patch.object(self.adapter, "load") as load:
            with self.assertRaisesRegex(RuntimeError, "fresh runtime"):
                self.runtime.execute(self.request)
            load.assert_not_called()

    def test_cached_weights_cannot_change_between_requests(self):
        result = self.runtime.execute(self.request, hook=lambda x, *_: x + 1)
        self.assertTrue(result.metrics["custom_hook"])
        self.assertFalse(result.metrics["external_attention"])
        with torch.no_grad():
            self.adapter.layer.weight.add_(1)
        with patch.object(self.adapter, "generate") as generate:
            with self.assertRaisesRegex(RuntimeError, "parameters changed"):
                self.runtime.execute(self.request)
            generate.assert_not_called()

    def test_old_attention_does_not_make_a_noop_effective(self):
        pipe = self.adapter.load()
        pipe._lsp_attention_events = [(0, 0)]
        with patch.object(self.adapter, "load", return_value=pipe):
            with self.assertRaisesRegex(RuntimeError, "ineffective"):
                self.runtime.execute(self.request, hook=lambda x, *_: x)
            pipe._lsp_attention_slots = {(0, 0)}
            with self.assertRaisesRegex(RuntimeError, "missing or repeated"):
                self.runtime.execute(self.request, hook=lambda x, *_: x)

    @unittest.skipUnless(fixture.HAS_H3, "requires Diffusers with MiniMax-H3")
    def test_zero_terminal_delta_accepts_only_this_runs_attention(self):
        from PIL import Image

        from lsp.h3_attention import temporal_attention

        fixture.H3KeyframeTests.setUp(self)
        data = payload("night-mail")["capability"]
        data["program"].update(start=1, stop=2)
        data["attention"].update(layers=(0,), start=1, stop=2, mask_xyxy=(1, 2, 3, 4))
        cap = Capability.model_validate(data | {"steps": 2})
        runtime = Runtime.local(
            cap.model.id, cap.model.revision, first_frame=Image.new("RGB", (384, 256))
        )
        runtime.adapter.pipe = self.pipe
        options = {
            "inputs": {"prompt": "test", "target_region": [0, 0, 1, 1]},
            "seed": 42,
            "budget": {"max_inference_steps": 2},
        }
        portable = runtime.run(cap, **options).metrics
        self.assertEqual(portable["events"][0]["delta"], 0)
        self.assertEqual(portable["attention_events"], [(1, 0)])
        self.assertFalse(portable["external_attention"])
        self.assertFalse(portable["custom_hook"])
        cap = cap.model_copy(update={"attention": None})
        mask = torch.zeros(37, 8, 12, dtype=torch.bool)
        mask[:, 2:4, 1:3] = True
        with temporal_attention(
            self.pipe, layers=(0,), start=1, stop=2, mask=mask, bias=1.25
        ) as history:
            history.append((0, 0))
            external = runtime.run(cap, **options).metrics
        self.assertEqual(external["attention_events"], [(1, 0)])
        self.assertTrue(external["external_attention"])
        self.assertTrue(external["custom_hook"])
        with self.assertRaisesRegex(RuntimeError, "ineffective"):
            runtime.run(cap, **options)
