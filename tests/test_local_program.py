import json
import tempfile
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from pydantic import BaseModel, Field

from lsp import MODELS, Capability
from lsp.contracts import Contract
from lsp.registry import LocalProgram, Registry


class Edit(Contract):
    amount: float = Field(ge=0, le=1)


class Other(Edit):
    count: int = 1


def apply_edit(inputs, *, source, seed, budget, capture, runtime):
    return source, inputs.amount, seed, budget, capture, runtime


def wrong_edit(inputs, **kwargs):
    raise AssertionError("another binding was called")


class LocalTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.registry = Registry(root / "library")
        self.helper = root / "helper.py"
        self.helper.write_text("raise AssertionError('never import dependencies')")
        self.local = LocalProgram(
            id="appearance",
            version="1.0.0",
            model=MODELS["minimax-h3"],
            scope="Single H3 shot with a tracked matte",
            total_steps=6,
            function=apply_edit,
            input_schema=Edit,
            dependencies={"helper": self.helper},
        )
        self.digest = self.registry.export(self.local)
        self.folder = self.registry.directory / "appearance@1.0.0"

    def invoke(self, **changes):
        options = {
            "expected_digest": self.digest,
            "local": self.local,
            "source": "first",
            "seed": 7,
            "inputs": {"amount": 0.5},
            "budget": {"max_inference_steps": 10},
        }
        return self.registry.run("appearance", "1.0.0", **(options | changes))

    def test_new_inputs_same_pins_and_no_implicit_runtime(self):
        self.assertEqual([p.name for p in self.folder.iterdir()], ["local.json"])
        manifest = self.registry.load(
            "appearance", "1.0.0", expected_digest=self.digest
        )
        self.assertEqual(manifest.digest, self.digest)
        self.assertNotIn(str(self.helper), manifest.model_dump_json())
        self.assertNotIn("never import", manifest.model_dump_json())
        with self.assertRaises(FileExistsError):
            self.registry.export(self.local)
        with patch("lsp.registry.Runtime.local", side_effect=AssertionError):
            self.assertEqual(
                self.invoke(),
                ("first", 0.5, 7, {"max_inference_steps": 6}, False, None),
            )
            self.assertEqual(
                self.invoke(source="second", inputs={"amount": 0.1}, seed=12)[:3],
                ("second", 0.1, 12),
            )

    def test_reject_before_function(self):
        for change in (
            {"local": None},
            {"expected_digest": "f" * 64},
            {"local": replace(self.local, function=wrong_edit)},
            {"local": replace(self.local, input_schema=Other)},
            {"local": replace(self.local, version="2.0.0")},
            {"local": replace(self.local, scope="Other")},
            {"local": replace(self.local, total_steps=1)},
            {"local": replace(self.local, dependencies={})},
            {"runtime": SimpleNamespace(adapter=SimpleNamespace(model=MODELS["wan"]))},
            {"seed": True},
            {"budget": {"max_inference_steps": 5}},
            {"budget": {"max_inference_steps": True}},
            {"inputs": {"amount": "0.1"}},
            {"inputs": {"amount": 2}},
            {"inputs": {"amount": 0.4, "extra": 42}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.invoke(**change)
        with (
            patch("lsp.registry._sdk_digest", return_value="f" * 64),
            self.assertRaises(ValueError),
        ):
            self.invoke()
        self.helper.write_text("changed")
        with self.assertRaises(ValueError):
            self.invoke()

    def test_changed_live_code_under_same_name(self):
        original = apply_edit.__code__
        try:
            apply_edit.__code__ = wrong_edit.__code__
            with self.assertRaisesRegex(ValueError, "matching trusted"):
                self.invoke()
        finally:
            apply_edit.__code__ = original

    def test_copying_an_unchanged_program_with_nested_code_keeps_the_binding(self):
        def copy_to(name):
            path = self.helper.with_name(name)
            path.write_text(
                "def run(inputs, **opts):\n    return sum(i for i in [inputs.amount])\n"
            )
            spec = spec_from_file_location("example", path)
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            return replace(self.local, function=module.run).manifest()

        self.assertEqual(copy_to("first.py"), copy_to("second.py"))

    def test_no_executable_manifest_or_implicit_binding(self):
        for bad in ({"input_schema": BaseModel}, {"function": lambda x: x}):
            with self.assertRaises(ValueError):
                self.registry.export(replace(self.local, **bad))
        path = self.folder / "local.json"
        raw = json.loads(path.read_text())
        path.write_text(json.dumps(raw | {"function": "other.module.fn"}))
        with self.assertRaises(ValueError):
            self.invoke()
        path.write_text(json.dumps(raw | {"path": str(self.helper)}))
        with self.assertRaises(ValueError):
            self.invoke()
        cap = Capability.load(Path(__file__).resolve().parents[1] / "examples/wan")
        digest = self.registry.export(cap)
        with self.assertRaisesRegex(ValueError, "portable"):
            self.registry.run(
                cap.id,
                cap.version,
                expected_digest=digest,
                local=self.local,
                inputs={},
                seed=0,
                budget={"max_inference_steps": 30},
            )
