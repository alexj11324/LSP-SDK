"""One preflight contract for planners, local adapters and the inline worker."""

import re
from typing import get_args

from .community import community_only, community_source
from .contracts import Model, Program, Request, ShotProgram, is_h3
from .specs import get_denoiser_adapter, get_registration


def capabilities(model, *, backend="local"):
    """Describe SDK routes, not hardware availability or observed output quality."""
    if backend not in ("local", "runpod"):
        raise ValueError("unknown model or backend")
    try:
        reg = get_registration(model)
    except (TypeError, ValueError):
        raise ValueError("unknown model or backend") from None
    resolved_model = model if isinstance(model, Model) else reg.model
    local = backend == "local"
    codec = reg.codec
    has_audio = codec.audio is not None
    info = {
        "backend": backend,
        "model": resolved_model.model_dump(mode="json"),
        "resolutions": [f"{w}x{h}" for w, h in codec.supported_resolutions],
        "variable_duration": codec.variable_duration,
        "operations": list(get_args(Program.model_fields["op"].annotation)),
        "source_operations": [],
        "keyframes": [],
        "semantic_pictures": False,
        "native_reference_images": 0,
        "calibrated_views": False,
        "resume_workflows": [],
        "int8_offload": False,
        "audio": has_audio,
        "audio_hooks": has_audio and local,
        "python_hooks": local,
        "capture": local,
        "max_output_bytes": None if local else 6_000_000,
    }
    if reg.capabilities_fn is not None:
        overrides = reg.capabilities_fn(resolved_model, backend=backend)
        if not isinstance(overrides, dict):
            raise TypeError("capabilities_fn must return a dict")
        info.update(overrides)
    return info


def preflight(
    request,
    *,
    backend="local",
    source=False,
    first_frame=False,
    last_frame=False,
    pictures=0,
    references=0,
    hook=False,
    audio=None,
    audio_hook=False,
    clean_anchor=False,
    schedule_plan=False,
    capture=False,
    int8_offload=False,
):
    """Check the requested input roles before loading weights or submitting a job."""
    if not isinstance(request, Request):
        raise TypeError("expected a validated Request")
    # Pydantic model_copy(update=...) trusts its caller, including a changed budget.
    request = Request.model_validate(request.model_dump())
    cap = request.capability
    reg = get_registration(cap.model)
    codec = reg.codec
    h3 = is_h3(cap.model)
    if audio is not None and type(audio) is not bool:
        raise TypeError("expected boolean input flags")
    if not all(
        type(v) is bool
        for v in (
            source,
            first_frame,
            last_frame,
            hook,
            audio_hook,
            clean_anchor,
            schedule_plan,
            capture,
            int8_offload,
        )
    ):
        raise TypeError("expected boolean input flags")
    if any(type(v) is not int or v < 0 for v in (pictures, references)):
        raise ValueError("expected nonnegative integer reference counts")
    support = capabilities(cap.model, backend=backend)
    has_audio = bool(support["audio"])
    if audio is not None:
        if not has_audio:
            raise ValueError(
                "audio control is only supported on audio-capable models (e.g. MiniMax H3)"
            )
    else:
        audio = has_audio
    shot = isinstance(cap.program, ShotProgram)
    if int8_offload and not support["int8_offload"]:
        raise ValueError("INT8 offload requires local MiniMax H3")
    if audio and not has_audio:
        raise ValueError(
            "audio control is only supported on audio-capable models (e.g. MiniMax H3)"
        )
    if audio_hook and (not audio or not support["audio_hooks"] or shot):
        raise ValueError("audio hooks require local H3 generation with audio enabled")
    timed = [
        name
        for name, present in (("first_frame", first_frame), ("last_frame", last_frame))
        if present
    ]
    unsupported_keyframes = [name for name in timed if name not in support["keyframes"]]
    if unsupported_keyframes:
        if not support["keyframes"]:
            raise ValueError("keyframes require MiniMax H3")
        raise ValueError(
            f"unsupported keyframe(s) {', '.join(unsupported_keyframes)} "
            f"for {codec.name} (supported: {', '.join(support['keyframes'])})"
        )
    if references > support["native_reference_images"]:
        raise ValueError("unsupported number of native Ref2VA references")
    if pictures and not support["semantic_pictures"]:
        raise ValueError("semantic pictures require local MiniMax H3")
    if (hook and not support["python_hooks"]) or (capture and not support["capture"]):
        raise ValueError("hooks and capture require local execution")
    if references and (
        timed or pictures or shot or cap.selections or clean_anchor or schedule_plan
    ):
        raise ValueError(
            "Ref2VA does not support keyframes, pictures, shot programs, attention selections or clean anchors"
        )
    if schedule_plan and not hook:
        raise ValueError("scheduled anchors require a local hook")
    if schedule_plan and not h3:
        if reg.denoiser is None and reg.denoiser_factory is None:
            raise ValueError(
                "scheduled anchors require a registered DenoiserHookAdapter"
            )
    elif clean_anchor:
        if not hook:
            raise ValueError("clean anchors require a local H3 hook")
        if not h3:
            has_clean_context = False
            if reg.denoiser is not None:
                has_clean_context = callable(
                    getattr(reg.denoiser, "clean_context", None)
                )
            elif reg.denoiser_factory is not None:
                try:
                    denoiser = get_denoiser_adapter(cap.model)
                except ImportError:
                    denoiser = None
                has_clean_context = callable(getattr(denoiser, "clean_context", None))
            if not has_clean_context:
                raise ValueError("clean anchors require a local H3 hook")
    if shot:
        if cap.program.op not in support["source_operations"]:
            raise TypeError("source clips must run locally on the GPU host")
        if not source or hook or timed:
            raise ValueError("provide a source clip without custom hooks or keyframes")
        if pictures and not cap.steps:
            raise ValueError("pictures require a denoising pass")
    elif source:
        raise ValueError("only shot programs accept a source clip")
    if cap.attention:
        if timed and (cap.attention.history or 1) > 1:
            raise ValueError(
                "multi-frame history requires video context without stills"
            )
        if (cap.attention.require_first_frame or last_frame) and not first_frame:
            raise ValueError("attention requires a first frame for this run")
    workflow = "image" if cap.model.frames == 1 else ("t2va" if has_audio else "t2v")
    if h3:
        # Diffusers numbers semantic pictures first, followed by timed keyframes.
        for role, number in re.findall(
            r"<(Picture|Video|Audio) ([0-9]+)>", request.inputs.prompt
        ):
            if role != "Picture" or not 1 <= int(number) <= references + pictures + len(
                timed
            ):
                raise ValueError(f"no input bound to <{role} {number}>")
        if references:
            workflow = "ref2va"
        elif not cap.steps:
            workflow = "vae"
        else:
            workflow = "fl2va" if timed else "t2va"
    elif references:
        workflow = "ref2va" if has_audio else "ref2v"
    elif not cap.steps:
        workflow = "vae"
    elif timed:
        workflow = "fl2va" if has_audio else "fl2v"
    effective_int8 = bool(
        (int8_offload or (h3 and backend == "local" and community_only()))
        and workflow != "vae"
    )
    quality_warnings: list[str] = []
    native_res = f"{codec.native_resolution[0]}x{codec.native_resolution[1]}"
    if request.inputs.size != codec.native_resolution:
        if h3:
            quality_warnings.append(
                f"H3 resolution '{request.inputs.resolution}' is a smoke/wiring canvas, "
                f"not native '{native_res}' acceptance resolution"
            )
        else:
            quality_warnings.append(
                f"{codec.name} resolution '{request.inputs.resolution}' is not native "
                f"'{native_res}' acceptance resolution"
            )
    if reg.min_acceptance_steps > 0 and 0 < cap.steps < reg.min_acceptance_steps:
        if h3:
            terminal_sigma = 12.0 / (cap.steps + 11.0)
            quality_warnings.append(
                f"un-distilled H3 steps={cap.steps} (< {reg.min_acceptance_steps}) "
                f"produces a large terminal Euler jump "
                f"(sigma={terminal_sigma:.2f} -> 0.0); "
                f"use steps >= {reg.min_acceptance_steps} for visual acceptance"
            )
        else:
            prefix = "distilled" if reg.distilled else "un-distilled"
            quality_warnings.append(
                f"{prefix} {codec.name} steps={cap.steps} "
                f"(< {reg.min_acceptance_steps}); "
                f"use steps >= {reg.min_acceptance_steps} for visual acceptance"
            )
    quality_tier = "smoke" if quality_warnings else "acceptance"
    plan = {
        "backend": backend,
        "workflow": workflow,
        "operation": cap.program.op,
        "model": cap.model.id,
        "revision": cap.model.revision,
        "source": source,
        "keyframes": timed,
        "pictures": pictures,
        "references": references,
        "capture": capture,
        "audio": audio,
        "audio_hook": audio_hook,
        "int8_offload": effective_int8,
        "steps": cap.steps,
        "max_inference_steps": request.max_inference_steps,
        "conditional_repair": shot and cap.program.repair is not None,
        "quality_tier": quality_tier,
        "quality_warnings": quality_warnings,
    }
    if h3:
        plan["weights_source"] = (
            community_source()
            if backend == "local" and community_only()
            else {"repo": cap.model.id, "revision": cap.model.revision}
        )
    if request.inputs.goal:
        begin, end = cap.program.motion_frames or (0, cap.model.frames)
        plan["motion"] = request.inputs.goal.require_path(
            request.inputs.path,
            frames=end - begin,
            size=request.inputs.size,
            start=begin,
        )
    return plan


def adapter_plan(
    adapter,
    request,
    *,
    source=None,
    hook=None,
    audio_hook=None,
    capture=False,
    int8_offload=False,
):
    model = getattr(adapter, "model", None)
    if model is not None and model != request.capability.model:
        if not isinstance(model, Model):
            raise ValueError("adapter mismatch")
        try:
            adapter_reg = get_registration(model)
            req_reg = get_registration(request.capability.model)
        except (TypeError, ValueError):
            raise ValueError("adapter mismatch") from None
        if adapter_reg.key != req_reg.key or not adapter_reg.codec.variable_duration:
            raise ValueError("adapter mismatch")
    if hook is not None and not callable(hook):
        raise TypeError("hook must be a trusted local callable")
    if audio_hook is not None and not callable(audio_hook):
        raise TypeError("audio_hook must be a trusted local callable")
    if type(int8_offload) is not bool:
        raise TypeError("expected boolean input flags")
    anchor = False
    has_schedule_plan = False
    if hook is not None:
        from .scene import _clean_anchor

        state = _clean_anchor(hook)
        anchor = state is not None
        has_schedule_plan = (
            anchor and getattr(state, "_schedule_plan", None) is not None
        )
        program = request.capability.program
        if anchor and (
            state.seed != request.seed
            or getattr(program, "stop", None) != request.capability.steps
        ):
            raise ValueError(
                "clean anchors need the request seed and a window ending at the final step"
            )
    keys = getattr(adapter, "keyframes", {})
    adapter_audio = getattr(adapter, "audio", None)
    if (
        not capabilities(request.capability.model, backend="local")["audio"]
        and adapter_audio is False
    ):
        adapter_audio = None
    return preflight(
        request,
        source=source is not None,
        first_frame="first_frame" in keys,
        last_frame="last_frame" in keys,
        pictures=len(getattr(adapter, "pictures", ())),
        references=len(getattr(adapter, "references", ())),
        hook=hook is not None,
        audio=adapter_audio,
        audio_hook=audio_hook is not None,
        clean_anchor=anchor,
        schedule_plan=has_schedule_plan,
        capture=capture,
        int8_offload=bool(int8_offload or getattr(adapter, "int8_offload", False)),
    )
