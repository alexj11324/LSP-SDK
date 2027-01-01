import argparse
import json
import os
from pathlib import Path

from .contracts import MODELS, Capability, Request
from .runtime import Runtime


def main():
    parser = argparse.ArgumentParser(prog="lsp")
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models").add_subparsers(dest="action", required=True)
    models.add_parser("list")
    models.add_parser("inspect").add_argument("name", choices=MODELS)
    commands.add_parser("schema")
    for name in ("validate", "export", "import", "run", "submit", "replay"):
        sub = commands.add_parser(name)
        sub.add_argument("path", type=Path)
        if name == "import":
            sub.add_argument("--sha256", required=True)
        if name in ("export", "import", "run", "replay"):
            sub.add_argument("--output", type=Path, required=True)
        if name in ("run", "submit"):
            sub.add_argument("--inputs", required=True, type=Path)
            sub.add_argument("--seed", type=int, default=42)
        if name in ("run", "submit", "replay"):
            sub.add_argument("--max-steps", type=int, required=True)
        if name == "submit":
            sub.add_argument("--timeout-ms", type=int, required=True)
    args = parser.parse_args()
    cmd = args.command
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

        provider = RunPod(
            os.environ["RUNPOD_ENDPOINT_ID"], os.environ["RUNPOD_API_KEY"]
        )
        print(provider.submit(req.model_dump(mode="json"), timeout_ms=args.timeout_ms))
        return
    if args.output.exists():
        parser.error("output directory already exists")
    model = req.capability.model
    print(Runtime.local(model.id, model.revision).execute(req).save(args.output))
