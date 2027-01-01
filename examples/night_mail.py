"""Animate the supplied artwork with H3, steering the face toward its reference."""

import argparse
import json
from pathlib import Path

from PIL import Image

from lsp import Capability, Runtime


def render(output, seed=1701):
    root = Path(__file__).parent / "night-mail"
    cap = Capability.load(root)
    inputs = json.loads((root / "inputs.json").read_text())
    with Image.open(root / "first.png") as image:
        runtime = Runtime.local(cap.model.id, cap.model.revision, first_frame=image)
    result = runtime.run(
        cap,
        inputs=inputs,
        seed=seed,
        budget={"max_inference_steps": cap.steps},
        capture=True,
    )
    return result.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists")
    print(render(args.output, seed=args.seed))
