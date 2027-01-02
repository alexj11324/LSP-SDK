import argparse
import json
import os
from pathlib import Path

from .contracts import Capability, Request, ShotProgram, is_h3
from .runtime import Runtime, _sdk_digest
from .specs import (
    get_codec,
    get_model,
    get_registration,
    list_registered_models,
    model_with_frames,
)
from .support import capabilities, preflight


def _apply_duration(cap, args, parser):
    frames = getattr(args, "frames", None)
    seconds = getattr(args, "seconds", None)
    if frames is None and seconds is None:
        return cap
    if frames is not None and seconds is not None:
        parser.error("specify either --frames or --seconds, not both")
    codec = get_codec(cap.model)
    if not codec.variable_duration:
        parser.error(
            f"--frames and --seconds require a variable-duration model, not {codec.name}"
        )
    try:
        model = model_with_frames(cap.model, frames=frames, seconds=seconds)
        return Capability.model_validate(cap.model_dump() | {"model": model})
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))


def _is_weights_source(value) -> bool:
    return (
        isinstance(value, dict)
        and set(value.keys()) == {"repo", "revision"}
        and all(isinstance(v, str) and bool(v) for v in value.values())
    )


def _runtime(model, args):
    def read(path):
        from PIL import Image, ImageOps

        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    options = {
        name: read(path)
        for name in ("first_frame", "last_frame")
        if (path := getattr(args, name))
    }
    reg = get_registration(model)
    if reg.codec.variable_duration and model.frames != reg.model.frames:
        options["frames"] = model.frames
    if args.picture:
        options["pictures"] = [read(path) for path in args.picture]
    if args.reference:
        options["references"] = [read(path) for path in args.reference]
    if getattr(args, "no_audio", False):
        options["audio"] = False
    if getattr(args, "int8_offload", False):
        options["int8_offload"] = True
    return Runtime.local(model.id, model.revision, **options)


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
    if (
        args.first_frame
        or args.last_frame
        or args.picture
        or args.reference
        or args.no_audio
        or args.int8_offload
    ):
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
        sub.add_argument(
            "--no-audio",
            action="store_true",
            help="disable H3 audio decoding and output",
        )
    if name in ("run", "replay"):
        sub.add_argument(
            "--int8-offload",
            action="store_true",
            help="use local H3 INT8 weight offload",
        )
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
    model_names = list_registered_models()
    models = commands.add_parser("models").add_subparsers(dest="action", required=True)
    models.add_parser("list")
    models.add_parser("inspect").add_argument("name", choices=model_names)
    support = models.add_parser("support")
    support.add_argument("name", choices=model_names)
    support.add_argument("--backend", choices=("local", "runpod"), default="local")
    plan = commands.add_parser("plan")
    plan.add_argument("path", type=Path)
    plan.add_argument("--inputs", type=Path, required=True)
    plan.add_argument("--max-steps", type=int, required=True)
    plan.add_argument("--seed", type=int, default=42)
    plan.add_argument("--backend", choices=("local", "runpod"), default="local")
    plan.add_argument("--source", action="store_true")
    plan.add_argument("--first-frame", action="store_true")
    plan.add_argument("--last-frame", action="store_true")
    plan.add_argument("--pictures", type=int, default=0)
    plan.add_argument("--references", type=int, default=0)
    plan.add_argument("--no-audio", action="store_true")
    plan.add_argument("--int8-offload", action="store_true")
    plan.add_argument(
        "--frames", type=int, help="frame count for variable-duration models"
    )
    plan.add_argument(
        "--seconds",
        type=float,
        help="duration in seconds for variable-duration models",
    )
    observe = commands.add_parser("observe")
    observe.add_argument("path", type=Path)
    observe.add_argument("--source", type=Path, required=True)
    observe.add_argument("--box", type=float, nargs=4)
    observe.add_argument("--subject")
    observe.add_argument("--device", default="cuda")
    observe.add_argument("--save", action="store_true")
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
        if name in ("run", "submit"):
            sub.add_argument(
                "--frames", type=int, help="frame count for variable-duration models"
            )
            sub.add_argument(
                "--seconds",
                type=float,
                help="duration in seconds for variable-duration models",
            )
    args = parser.parse_args()
    cmd = args.command
    if getattr(args, "reference", None) and (
        len(args.reference) > 9 or args.picture or args.first_frame or args.last_frame
    ):
        parser.error("provide 1 to 9 --reference images without --picture or keyframes")
    if cmd == "registry":
        return _registry(parser, args)
    if cmd == "models":
        if args.action == "support":
            print(json.dumps(capabilities(args.name, backend=args.backend), indent=2))
            return
        print(
            "\n".join(list_registered_models())
            if args.action == "list"
            else get_model(args.name).model_dump_json(indent=2)
        )
        return
    if cmd == "observe":
        from .observation import observe_motion

        report = observe_motion(
            args.source,
            args.path,
            box=args.box,
            subject=args.subject,
            device=args.device,
            save=args.save,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
        if not report.get("evaluation", {}).get("passed", report["complete"]):
            raise SystemExit(1)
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
        if (
            "sdk_source_sha256" in report
            and report["sdk_source_sha256"] != _sdk_digest()
        ):
            parser.error("replay requires the SDK implementation recorded by the run")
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
        cap = _apply_duration(cap, args, parser)
        data = {
            "capability": cap.model_dump(mode="json"),
            "inputs": json.loads(args.inputs.read_text()),
            "seed": args.seed,
            "max_inference_steps": args.max_steps,
        }
        req = Request.model_validate_json(json.dumps(data))
    if cmd == "plan":
        result = preflight(
            req,
            backend=args.backend,
            source=args.source,
            first_frame=args.first_frame,
            last_frame=args.last_frame,
            pictures=args.pictures,
            references=args.references,
            audio=False if args.no_audio else None,
            int8_offload=args.int8_offload,
        )
        print(json.dumps(result, indent=2))
        return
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
        preflight(
            req,
            backend="runpod",
            first_frame=bool(args.first_frame),
            last_frame=bool(args.last_frame),
            audio=False if args.no_audio else None,
        )

        provider = RunPod(
            os.environ["RUNPOD_ENDPOINT_ID"], os.environ["RUNPOD_API_KEY"]
        )
        print(
            provider.submit(
                req.model_dump(mode="json"),
                timeout_ms=args.timeout_ms,
                first_frame=args.first_frame,
                last_frame=args.last_frame,
                audio=False if args.no_audio else None,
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
    if cmd == "replay":
        from .community import community_only

        if runtime.adapter.keyframe_digests != report.get("keyframes", {}):
            parser.error("supply the same keyframes as the original run")
        if runtime.adapter.picture_digests != report.get("pictures", []):
            parser.error("supply the same pictures in the original order")
        if runtime.adapter.reference_digests != report.get("references", []):
            parser.error("supply the same references in the original order")

        if "execution_plan" in report:
            if not isinstance(report["execution_plan"], dict):
                parser.error("replay report has invalid execution_plan")
            exec_plan = report["execution_plan"]
        else:
            exec_plan = {}

        try:
            current_plan = runtime.plan(req, source=args.source, capture=args.capture)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))

        h3 = is_h3(model)
        has_audio = get_codec(model).audio is not None
        community = h3 and community_only()

        if "weights_source" in report and not _is_weights_source(
            report["weights_source"]
        ):
            parser.error("replay report has invalid weights_source")
        if "weights_source" in exec_plan and not _is_weights_source(
            exec_plan["weights_source"]
        ):
            parser.error("replay report has invalid weights_source")
        if (
            "weights_source" in report
            and "weights_source" in exec_plan
            and report["weights_source"] != exec_plan["weights_source"]
        ):
            parser.error("replay report has inconsistent weights_source")

        current_weights_source = current_plan.get(
            "weights_source", {"repo": model.id, "revision": model.revision}
        )
        recorded_weights_source = (
            report["weights_source"]
            if "weights_source" in report
            else exec_plan.get("weights_source")
        )
        if recorded_weights_source is not None:
            if recorded_weights_source != current_weights_source:
                parser.error("replay requires the weights source recorded by the run")
        elif community:
            parser.error("replay requires the weights source recorded by the run")

        if "int8_offload" in report and type(report["int8_offload"]) is not bool:
            parser.error("replay report has invalid int8_offload")
        if "int8_offload" in exec_plan and type(exec_plan["int8_offload"]) is not bool:
            parser.error("replay report has invalid int8_offload")
        if (
            "int8_offload" in report
            and "int8_offload" in exec_plan
            and report["int8_offload"] != exec_plan["int8_offload"]
            and not (
                report.get("repair_skipped")
                and report["int8_offload"] is False
                and exec_plan["int8_offload"] is True
            )
        ):
            parser.error("replay report has inconsistent int8_offload")

        current_int8 = current_plan["int8_offload"]
        recorded_int8 = (
            exec_plan["int8_offload"]
            if "int8_offload" in exec_plan
            else report.get("int8_offload")
        )
        if recorded_int8 is not None:
            if recorded_int8 != current_int8:
                parser.error(
                    "replay requires the INT8 offload mode recorded by the run"
                )
        elif current_int8:
            parser.error("replay requires the INT8 offload mode recorded by the run")

        if "audio" in report and not isinstance(report["audio"], dict):
            parser.error("replay report has invalid audio metadata")
        if "audio" in exec_plan and type(exec_plan["audio"]) is not bool:
            parser.error("replay report has invalid audio metadata")
        if "audio_source" in report and report["audio_source"] not in (
            "generated",
            "source",
            "silent",
        ):
            parser.error("replay report has invalid audio metadata")

        current_audio = current_plan["audio"]
        recorded_audio = exec_plan.get("audio") if "audio" in exec_plan else None
        recorded_audio_source = report.get("audio_source")
        if recorded_audio is not None:
            if recorded_audio != current_audio:
                parser.error("replay requires the audio mode recorded by the run")
            if recorded_audio is False and (
                recorded_audio_source not in (None, "silent") or "audio" in report
            ):
                parser.error("replay report has inconsistent audio metadata")
        elif recorded_audio_source is not None:
            if recorded_audio_source in ("generated", "source") and not current_audio:
                parser.error("replay requires the audio mode recorded by the run")
            if (
                recorded_audio_source == "silent"
                and current_audio
                and has_audio
                and not isinstance(req.capability.program, ShotProgram)
            ):
                parser.error("replay requires the audio mode recorded by the run")
        elif ("audio" in report and not current_audio) or (args.no_audio and has_audio):
            parser.error("replay requires the audio mode recorded by the run")
    print(
        runtime.execute(req, capture=args.capture, source=args.source).save(args.output)
    )
