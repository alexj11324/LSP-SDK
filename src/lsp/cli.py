import argparse
import json
import os
from pathlib import Path

from .contracts import MODELS, Capability, Request, ShotProgram
from .runtime import Runtime


def _runtime(model, args):
    def read(path):
        from PIL import Image, ImageOps

        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    images = {
        name: read(path)
        for name in ("first_frame", "last_frame")
        if (path := getattr(args, name))
    }
    if args.picture:
        images["pictures"] = [read(path) for path in args.picture]
    if args.reference:
        images["references"] = [read(path) for path in args.reference]
    return Runtime.local(model.id, model.revision, **images)


def _registry(parser, args):
    from .registry import Registry, ShotSequence

    registry = Registry(args.directory)
    if args.action == "export":
        program = (ShotSequence if args.sequence else Capability).load(args.path)
        print(registry.export(program))
        return
    if args.action == "load":
        program = registry.load(args.name, args.version, expected_digest=args.sha256)
        print(program.model_dump_json(indent=2))
        return
    if args.output.exists():
        parser.error("output directory already exists")
    runtime = None
    if args.first_frame or args.last_frame or args.picture or args.reference:
        program = registry.load(args.name, args.version, expected_digest=args.sha256)
        runtime = _runtime(program.model, args)
    result = registry.run(
        args.name,
        args.version,
        expected_digest=args.sha256,
        inputs=json.loads(args.inputs.read_text()),
        seed=args.seed,
        budget={"max_inference_steps": args.max_steps},
        source=args.source,
        capture=args.capture,
        runtime=runtime,
    )
    print(result.save(args.output))


def _options(sub, name):
    if name == "import":
        sub.add_argument("--sha256", required=True)
    if name in ("export", "import", "run", "replay"):
        sub.add_argument("--output", type=Path, required=True)
    if name in ("run", "replay", "submit"):
        sub.add_argument("--first-frame", type=Path)
        sub.add_argument("--last-frame", type=Path)
    if name in ("run", "replay"):
        sub.add_argument(
            "--reference",
            type=Path,
            action="append",
            help="H3 Ref2VA image, repeat in prompt order (1 to 9)",
        )
        sub.add_argument(
            "--picture",
            type=Path,
            action="append",
            help="H3 semantic reference image, repeat in prompt order",
        )
        sub.add_argument(
            "--source",
            type=Path,
            help="captured H3 run directory or a compatible MP4",
        )
        sub.add_argument(
            "--capture", action="store_true", help="save final clean latents"
        )
    if name in ("run", "submit"):
        sub.add_argument("--inputs", required=True, type=Path)
        sub.add_argument("--seed", type=int, default=42)
    if name in ("run", "submit", "replay"):
        sub.add_argument("--max-steps", type=int, required=True)
    if name == "submit":
        sub.add_argument("--timeout-ms", type=int, required=True)


def main():
    parser = argparse.ArgumentParser(prog="lsp")
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models").add_subparsers(dest="action", required=True)
    models.add_parser("list")
    models.add_parser("inspect").add_argument("name", choices=MODELS)
    commands.add_parser("schema")
    registry = commands.add_parser("registry").add_subparsers(
        dest="action", required=True
    )
    for name in ("export", "load", "run"):
        sub = registry.add_parser(name)
        sub.add_argument("--directory", type=Path, required=True)
        if name == "export":
            sub.add_argument("path", type=Path)
            sub.add_argument("--sequence", action="store_true")
        else:
            sub.add_argument("name")
            sub.add_argument("version")
            sub.add_argument("--sha256", required=True)
        if name == "run":
            _options(sub, name)
    for name in ("validate", "export", "import", "run", "submit", "replay"):
        sub = commands.add_parser(name)
        sub.add_argument("path", type=Path)
        _options(sub, name)
    args = parser.parse_args()
    cmd = args.command
    if getattr(args, "reference", None) and (
        len(args.reference) > 9 or args.picture or args.first_frame or args.last_frame
    ):
        parser.error("provide 1 to 9 --reference images without --picture or keyframes")
    if cmd == "registry":
        return _registry(parser, args)
    if cmd == "models":
        print(
            "\n".join(MODELS)
            if args.action == "list"
            else MODELS[args.name].model_dump_json(indent=2)
        )
        return
    if cmd == "schema":
        print(json.dumps(Request.model_json_schema(), indent=2))
        return
    if cmd == "replay":
        report = json.loads(args.path.read_text())
        if "shot_sequence" in report:
            parser.error(
                "rerun this sequence via registry run with its original source"
            )
        if report["custom_hook"]:
            parser.error("custom hooks must be supplied by trusted local Python code")
        data = report["request"]
        data["max_inference_steps"] = args.max_steps
        req = Request.model_validate_json(json.dumps(data))
        if req.capability.digest != report["capability_digest"]:
            parser.error("capability changed")
    else:
        cap = Capability.load(args.path, expected_digest=getattr(args, "sha256", None))
        if cmd in ("validate", "export", "import"):
            if cmd == "export":
                if args.output.suffix != ".lsp":
                    parser.error("export requires .lsp")
                cap.export(args.output)
            if cmd == "import":
                if args.path.suffix != ".lsp":
                    parser.error("import requires .lsp")
                args.output.mkdir(parents=True)
                (args.output / "capability.json").write_text(
                    cap.model_dump_json(indent=2)
                )
            print(cap.digest)
            return
        data = {
            "capability": cap.model_dump(mode="json"),
            "inputs": json.loads(args.inputs.read_text()),
            "seed": args.seed,
            "max_inference_steps": args.max_steps,
        }
        req = Request.model_validate_json(json.dumps(data))
    if cmd == "submit":
        from lsp_client import RunPod

        if isinstance(req.capability.program, ShotProgram):
            parser.error("source clips must run locally on the GPU host")
        if (
            req.capability.attention
            and req.capability.attention.require_first_frame
            and not args.first_frame
        ):
            parser.error("this capability requires --first-frame")

        provider = RunPod(
            os.environ["RUNPOD_ENDPOINT_ID"], os.environ["RUNPOD_API_KEY"]
        )
        print(
            provider.submit(
                req.model_dump(mode="json"),
                timeout_ms=args.timeout_ms,
                first_frame=args.first_frame,
                last_frame=args.last_frame,
            )
        )
        return
    if args.output.exists():
        parser.error("output directory already exists")
    if isinstance(req.capability.program, ShotProgram):
        if not args.source:
            parser.error("provide --source for this shot program")
        if cmd == "replay":
            from .shot import source_digests

            if any(report.get(k) != v for k, v in source_digests(args.source).items()):
                parser.error("supply the exact source used for the original edit")
    model = req.capability.model
    runtime = _runtime(model, args)
    if cmd == "replay" and runtime.adapter.keyframe_digests != report.get(
        "keyframes", {}
    ):
        parser.error("supply the same keyframes as the original run")
    if cmd == "replay" and runtime.adapter.picture_digests != report.get(
        "pictures", []
    ):
        parser.error("supply the same pictures in the original order")
    if cmd == "replay" and runtime.adapter.reference_digests != report.get(
        "references", []
    ):
        parser.error("supply the same references in the original order")
    print(
        runtime.execute(req, capture=args.capture, source=args.source).save(args.output)
    )
