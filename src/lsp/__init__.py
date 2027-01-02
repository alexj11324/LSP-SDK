from .contracts import MODELS, Capability, Inputs, Request, h3_frames, h3_model, is_h3
from .goals import MotionGoal, PathTarget
from .registry import LocalProgram, Registry, ShotSequence, ShotStep
from .runtime import ModelAdapter, Runtime
from .specs import (
    AudioCodecSpec,
    CodecSpec,
    ModelRegistration,
    PixelNormSpec,
    find_registration,
    get_codec,
    get_model,
    register_model,
    unregister_model,
)
from .support import capabilities, preflight


def analyze(source, **options):
    """Create an editable scene from a video or a THWC RGB array."""
    from .control import Scene

    return Scene(source, **options)


def from_views(views, cameras, *, min_coverage=0.0):
    """Project calibrated references along a camera path before loading H3."""
    from .viewguide import ViewPlan

    return ViewPlan(views, cameras, min_coverage=min_coverage)


def export(program, *, directory):
    """Register a capability or a sequence at its declared name and version."""
    return Registry(directory).export(program)


def run(name, version, *, directory, expected_digest, **options):
    """Execute a registered program with new inputs and an explicit step budget."""
    return Registry(directory).run(
        name, version, expected_digest=expected_digest, **options
    )


__all__ = [
    "MODELS",
    "AudioCodecSpec",
    "Capability",
    "CodecSpec",
    "Inputs",
    "LocalProgram",
    "ModelAdapter",
    "ModelRegistration",
    "MotionGoal",
    "PathTarget",
    "PixelNormSpec",
    "Registry",
    "Request",
    "Runtime",
    "ShotSequence",
    "ShotStep",
    "analyze",
    "capabilities",
    "export",
    "find_registration",
    "from_views",
    "get_codec",
    "get_model",
    "h3_frames",
    "h3_model",
    "is_h3",
    "preflight",
    "register_model",
    "run",
    "unregister_model",
]
