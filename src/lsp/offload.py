"""Generic byte-budget hybrid VRAM offload, N-phase GPU coordination, and H3 INT8 loading."""

import logging
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType

import torch

_LOGGER = logging.getLogger(__name__)

DEFAULT_VRAM_HEADROOM_GIB = 12.0
DEFAULT_VAE_BACKWARD_EXTRA_GIB = 8.0
VRAM_HEADROOM_ENV = "LSP_H3_VRAM_HEADROOM_GIB"
VRAM_HEADROOM_ENV_GENERIC = "LSP_VRAM_HEADROOM_GIB"
DEFAULT_BLOCK_ATTRS: tuple[str, ...] = (
    "transformer_blocks",
    "blocks",
    "single_transformer_blocks",
)
DEFAULT_PHASES: tuple[str, ...] = ("text_encoder", "dit", "video_vae")
H3_PHASES: tuple[str, ...] = ("text_encoder", "dit", "video_vae", "audio_vae")
DEFAULT_COMPONENT_ATTRS: tuple[tuple[str, str], ...] = (
    ("text_encoder", "text_encoder"),
    ("dit", "transformer"),
    ("video_vae", "vae"),
    ("audio_vae", "audio_vae"),
)
_PHASE_SUBMODULE_HOOKS: dict[str, tuple[str, ...]] = {
    "video_vae": ("encoder", "quant_conv", "post_quant_conv", "decoder"),
    "audio_vae": ("encoder", "dec_in_proj", "decoder"),
}
_DEFAULT_PARKABLE_SUBMODULES: tuple[str, ...] = (
    "encoder",
    "quant_conv",
    "post_quant_conv",
    "dec_in_proj",
    "decoder",
)
_GIB = 1024**3
_CPU = torch.device("cpu")


@dataclass(frozen=True)
class OffloadSpec:
    """Declarative specification for byte-budget hybrid offload and N-phase coordination."""

    block_attr: str | None = None
    phases: tuple[str, ...] = DEFAULT_PHASES
    component_attrs: tuple[tuple[str, str], ...] = DEFAULT_COMPONENT_ATTRS
    require_quantized: bool = False
    reserve_gib: float | None = None

    def __post_init__(self) -> None:
        if self.block_attr is not None:
            if not isinstance(self.block_attr, str) or not self.block_attr.strip():
                raise ValueError(
                    f"block_attr must be None or a non-empty string, got {self.block_attr!r}"
                )
            object.__setattr__(self, "block_attr", self.block_attr.strip())

        if isinstance(self.phases, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.phases, Iterable
        ):
            raise TypeError(
                f"phases must be an iterable of non-empty strings, got {self.phases!r}"
            )
        normalized_phases: list[str] = []
        seen_phases: set[str] = set()
        for phase in self.phases:
            if not isinstance(phase, str) or not phase.strip():
                raise ValueError(
                    f"each phase must be a non-empty string, got {phase!r}"
                )
            clean = phase.strip()
            if clean in seen_phases:
                raise ValueError(f"duplicate phase in OffloadSpec: {clean!r}")
            seen_phases.add(clean)
            normalized_phases.append(clean)
        if not normalized_phases:
            raise ValueError("phases must not be empty")
        object.__setattr__(self, "phases", tuple(normalized_phases))

        raw_attrs = self.component_attrs
        if isinstance(raw_attrs, Mapping):
            pairs = list(raw_attrs.items())
        elif isinstance(raw_attrs, (str, bytes, bytearray)) or not isinstance(
            raw_attrs, Iterable
        ):
            raise TypeError(
                "component_attrs must be a mapping or iterable of (phase, attr) pairs"
            )
        else:
            pairs = list(raw_attrs)

        normalized_attrs: list[tuple[str, str]] = []
        seen_keys: set[str] = set()
        for entry in pairs:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError(
                    f"component_attrs entries must be (phase, attr) pairs, got {entry!r}"
                )
            key, attr = entry
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    f"component_attrs phase key must be a non-empty string, got {key!r}"
                )
            if not isinstance(attr, str) or not attr.strip():
                raise ValueError(
                    f"component_attrs attribute name must be a non-empty string, got {attr!r}"
                )
            clean_key = key.strip()
            clean_attr = attr.strip()
            if clean_key in seen_keys:
                raise ValueError(
                    f"duplicate phase key in component_attrs: {clean_key!r}"
                )
            seen_keys.add(clean_key)
            normalized_attrs.append((clean_key, clean_attr))
        object.__setattr__(self, "component_attrs", tuple(normalized_attrs))

        seen_resolved: dict[str, str] = {}
        for phase in self.phases:
            resolved = self.attr_for_phase(phase)
            if resolved in seen_resolved:
                raise ValueError(
                    f"phases {seen_resolved[resolved]!r} and {phase!r} alias the same "
                    f"component attribute {resolved!r}"
                )
            seen_resolved[resolved] = phase

        if type(self.require_quantized) is not bool:
            raise TypeError(
                f"require_quantized must be a bool, got {self.require_quantized!r}"
            )

        if self.reserve_gib is not None:
            if (
                isinstance(self.reserve_gib, bool)
                or not isinstance(self.reserve_gib, (int, float))
                or not math.isfinite(self.reserve_gib)
                or self.reserve_gib < 0
            ):
                raise ValueError(
                    f"reserve_gib must be a finite non-negative number, got {self.reserve_gib!r}"
                )
            object.__setattr__(self, "reserve_gib", float(self.reserve_gib))

    def component_attr_map(self) -> Mapping[str, str]:
        """Return an immutable mapping from phase name to pipeline attribute name."""
        return MappingProxyType(dict(self.component_attrs))

    def attr_for_phase(self, phase: str) -> str:
        """Return the pipeline attribute name configured for ``phase``."""
        for key, attr in self.component_attrs:
            if key == phase:
                return attr
        return phase


def _h3_offload_spec(
    *, transformer_attr: str = "transformer", reserve_gib: float | None = None
) -> OffloadSpec:
    return OffloadSpec(
        block_attr="transformer_blocks",
        phases=H3_PHASES,
        component_attrs=(
            ("text_encoder", "text_encoder"),
            ("dit", transformer_attr),
            ("video_vae", "vae"),
            ("audio_vae", "audio_vae"),
        ),
        require_quantized=True,
        reserve_gib=reserve_gib,
    )


H3_OFFLOAD_SPEC = _h3_offload_spec()


def hash_parameter(digest, parameter):
    """Hash the stored weights, including a torchao wrapper's scales and zero points."""
    if hasattr(parameter, "__tensor_flatten__"):
        names, context = parameter.__tensor_flatten__()
        if not names:
            raise RuntimeError("no stored tensors to verify")
        digest.update(f"{type(parameter).__qualname__}:{context!r}".encode())
        for name in names:
            value = getattr(parameter, name)
            digest.update(f"{name}:{value.shape}:{value.dtype}".encode())
            hash_parameter(digest, value)
        return
    for chunk in parameter.detach().reshape(-1).split(16 * 1024**2):
        digest.update(chunk.contiguous().view(torch.uint8).cpu().numpy())


def _tensor_bytes(tensor, seen):
    if tensor is None:
        return 0
    tid = id(tensor)
    if tid in seen:
        return 0
    seen.add(tid)
    if hasattr(tensor, "__tensor_flatten__"):
        names, _ = tensor.__tensor_flatten__()
        if not names:
            raise RuntimeError("no stored tensors to measure")
        return sum(_tensor_bytes(getattr(tensor, name), seen) for name in names)
    return int(tensor.numel()) * int(tensor.element_size())


def module_bytes(module) -> int:
    """Measure exact parameter and buffer storage bytes, unpacking torchao wrapper tensors."""
    if not isinstance(module, torch.nn.Module):
        raise TypeError("expected a torch.nn.Module")
    seen = set()
    total = 0
    for param in module.parameters():
        total += _tensor_bytes(param, seen)
    for buf in module.buffers():
        total += _tensor_bytes(buf, seen)
    return total


def _parse_gib_env(env_name: str, raw: str) -> float:
    stripped = raw.strip()
    if not stripped:
        raise ValueError(
            f"{env_name} must be a finite non-negative number of GiB, got {raw!r}"
        )
    try:
        gib = float(stripped)
    except ValueError as exc:
        raise ValueError(
            f"{env_name} must be a finite non-negative number of GiB, got {raw!r}"
        ) from exc
    if not math.isfinite(gib) or gib < 0:
        raise ValueError(
            f"{env_name} must be a finite non-negative number of GiB, got {raw!r}"
        )
    return gib


def resolve_vram_reserve_bytes(reserve_gib=None) -> int:
    """Resolve the activation/headroom VRAM reserve in bytes from argument or env."""
    if reserve_gib is None:
        raw_h3 = os.environ.get(VRAM_HEADROOM_ENV)
        if raw_h3 is not None:
            gib = _parse_gib_env(VRAM_HEADROOM_ENV, raw_h3)
        else:
            raw_generic = os.environ.get(VRAM_HEADROOM_ENV_GENERIC)
            if raw_generic is not None:
                gib = _parse_gib_env(VRAM_HEADROOM_ENV_GENERIC, raw_generic)
            else:
                gib = DEFAULT_VRAM_HEADROOM_GIB
    else:
        if (
            isinstance(reserve_gib, bool)
            or not isinstance(reserve_gib, (int, float))
            or not math.isfinite(reserve_gib)
            or reserve_gib < 0
        ):
            raise ValueError(
                f"reserve_gib must be a finite non-negative number, got {reserve_gib!r}"
            )
        gib = float(reserve_gib)
    return round(gib * _GIB)


def _resolve_block_list(
    transformer: torch.nn.Module,
    block_attr: str | None = None,
) -> tuple[str, torch.nn.ModuleList]:
    """Locate the transformer's repeating block ModuleList, failing closed if absent/empty."""
    if not isinstance(transformer, torch.nn.Module):
        raise TypeError("expected a torch.nn.Module")
    if block_attr is not None:
        if not isinstance(block_attr, str) or not block_attr.strip():
            raise ValueError(
                f"block_attr must be None or a non-empty string, got {block_attr!r}"
            )
        attr = block_attr.strip()
        blocks = getattr(transformer, attr, None)
        if not isinstance(blocks, torch.nn.ModuleList) or len(blocks) == 0:
            raise ValueError(
                f"{type(transformer).__name__}.{attr} must be a non-empty nn.ModuleList"
            )
        return attr, blocks

    for attr in DEFAULT_BLOCK_ATTRS:
        blocks = getattr(transformer, attr, None)
        if isinstance(blocks, torch.nn.ModuleList) and len(blocks) > 0:
            return attr, blocks

    raise ValueError(
        f"no non-empty nn.ModuleList found on {type(transformer).__name__} "
        f"among {DEFAULT_BLOCK_ATTRS}"
    )


def _measure_transformer_blocks(transformer, block_attr: str | None = None):
    _, blocks = _resolve_block_list(transformer, block_attr=block_attr)
    block_list = list(blocks)

    block_seen = set()
    block_sizes = []
    for block in block_list:
        size = 0
        for param in block.parameters():
            size += _tensor_bytes(param, block_seen)
        for buf in block.buffers():
            size += _tensor_bytes(buf, block_seen)
        block_sizes.append(size)

    non_block_seen = set(block_seen)
    non_block_bytes = 0
    for param in transformer.parameters():
        non_block_bytes += _tensor_bytes(param, non_block_seen)
    for buf in transformer.buffers():
        non_block_bytes += _tensor_bytes(buf, non_block_seen)
    return block_list, block_sizes, non_block_bytes


def plan_resident_blocks(
    transformer,
    *,
    total_bytes,
    reserve_bytes=None,
    block_attr: str | None = None,
) -> dict:
    """Deterministically select the maximum prefix of transformer blocks fitting in VRAM."""
    if not isinstance(transformer, torch.nn.Module):
        raise TypeError("expected a torch.nn.Module")
    if (
        isinstance(total_bytes, bool)
        or not isinstance(total_bytes, int)
        or total_bytes < 0
    ):
        raise ValueError(
            f"total_bytes must be a non-negative integer, got {total_bytes!r}"
        )
    if reserve_bytes is None:
        reserve_bytes = resolve_vram_reserve_bytes()
    elif (
        isinstance(reserve_bytes, bool)
        or not isinstance(reserve_bytes, int)
        or reserve_bytes < 0
    ):
        raise ValueError(
            f"reserve_bytes must be a non-negative integer, got {reserve_bytes!r}"
        )

    resolved_attr, _ = _resolve_block_list(transformer, block_attr=block_attr)
    block_list, block_sizes, non_block_bytes = _measure_transformer_blocks(
        transformer, block_attr=resolved_attr
    )
    total_blocks = len(block_list)
    total_model_bytes = non_block_bytes + sum(block_sizes)
    budget_bytes = max(0, total_bytes - reserve_bytes)

    if total_model_bytes <= budget_bytes:
        mode = "full_gpu"
        resident_blocks = total_blocks
        offloaded_blocks = 0
        resident_bytes = total_model_bytes
        offloaded_bytes = 0
    elif total_blocks > 0 and non_block_bytes + block_sizes[0] <= budget_bytes:
        used = non_block_bytes
        resident_blocks = 0
        for size in block_sizes:
            if used + size > budget_bytes:
                break
            used += size
            resident_blocks += 1
        mode = "hybrid"
        offloaded_blocks = total_blocks - resident_blocks
        resident_bytes = used
        offloaded_bytes = total_model_bytes - used
    else:
        mode = "block_offload"
        resident_blocks = 0
        offloaded_blocks = total_blocks
        resident_bytes = 0
        offloaded_bytes = total_model_bytes

    return {
        "mode": mode,
        "block_attr": resolved_attr,
        "resident_blocks": resident_blocks,
        "offloaded_blocks": offloaded_blocks,
        "total_blocks": total_blocks,
        "resident_bytes": resident_bytes,
        "offloaded_bytes": offloaded_bytes,
        "non_block_bytes": non_block_bytes,
        "budget_bytes": budget_bytes,
        "reserve_bytes": reserve_bytes,
        "total_bytes": total_bytes,
    }


def _normalize_device(device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _same_device(a: torch.device, b: torch.device) -> bool:
    if a.type != b.type:
        return False
    if a.index is None or b.index is None:
        return True
    return a.index == b.index


def _device_total_bytes(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(device).total_memory)
    return 0


def _empty_cuda_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _module_device(module: torch.nn.Module) -> torch.device | None:
    for param in module.parameters():
        return param.device
    for buf in module.buffers():
        return buf.device
    return None


def _vae_device(vae: torch.nn.Module) -> torch.device | None:
    dev = getattr(vae, "device", None)
    if isinstance(dev, torch.device):
        return dev
    return _module_device(vae)


def ensure_vae_onloaded(vae, *, backward: bool = False):
    """Ensure a coordinated Video- or Audio-VAE is onloaded before reading its device."""
    ensure = getattr(vae, "_lsp_ensure_onloaded", None)
    if callable(ensure):
        if backward:
            try:
                ensure(backward=True)
            except TypeError:
                ensure()
        else:
            ensure()


def ensure_audio_vae_onloaded(audio_vae, *, backward: bool = False):
    """Ensure a coordinated Audio-VAE is onloaded before reading its device."""
    ensure_vae_onloaded(audio_vae, backward=backward)


def _tensor_on_device(tensor, target: torch.device) -> bool:
    if hasattr(tensor, "__tensor_flatten__"):
        names, _ = tensor.__tensor_flatten__()
        return all(_tensor_on_device(getattr(tensor, n), target) for n in names)
    return _same_device(tensor.device, target)


def _block_all_on_device(block: torch.nn.Module, target: torch.device) -> bool:
    for param in block.parameters():
        if not _tensor_on_device(param, target):
            return False
    for buf in block.buffers():
        if not _tensor_on_device(buf, target):
            return False
    return True


def _apply_wrapper_tensor(tensor, fn):
    names, context = tensor.__tensor_flatten__()
    inner = {}
    for name in names:
        value = getattr(tensor, name)
        inner[name] = (
            _apply_wrapper_tensor(value, fn)
            if hasattr(value, "__tensor_flatten__")
            else fn(value)
        )
    return type(tensor).__tensor_unflatten__(
        inner, context, tensor.shape, tensor.stride()
    )


def _swap_param(param, replacement):
    if isinstance(param, torch.nn.Parameter):
        replacement = torch.nn.Parameter(replacement, requires_grad=param.requires_grad)
    torch.utils.swap_tensors(param, replacement)


def _tensor_needs_offload(tensor, offload_device: torch.device) -> bool:
    if hasattr(tensor, "__tensor_flatten__"):
        names, _ = tensor.__tensor_flatten__()
        return any(
            _tensor_needs_offload(getattr(tensor, n), offload_device) for n in names
        )
    return tensor.device.type != "meta" and not _same_device(
        tensor.device, offload_device
    )


def _has_accelerator_tensors(
    module: torch.nn.Module, offload_device: torch.device = _CPU
) -> bool:
    for param in module.parameters():
        if _tensor_needs_offload(param, offload_device):
            return True
    for buf in module.buffers():
        if _tensor_needs_offload(buf, offload_device):
            return True
    return False


def _move_module_to_device(module: torch.nn.Module, device, *, recurse=True):
    """Move parameters and buffers to device, handling torchao wrapper subclasses safely."""
    target = torch.device(device)
    with torch.inference_mode(False), torch.no_grad():

        def move_one(mod):
            for param in mod._parameters.values():
                if param is None:
                    continue
                if hasattr(param, "__tensor_flatten__"):
                    moved = _apply_wrapper_tensor(
                        param,
                        lambda t: t if _same_device(t.device, target) else t.to(target),
                    )
                    _swap_param(param, moved)
                elif not _same_device(param.device, target):
                    _swap_param(param, param.detach().to(target))
            for key, buf in list(mod._buffers.items()):
                if buf is None:
                    continue
                if hasattr(buf, "__tensor_flatten__"):
                    mod._buffers[key] = _apply_wrapper_tensor(
                        buf,
                        lambda t: t if _same_device(t.device, target) else t.to(target),
                    )
                elif not _same_device(buf.device, target):
                    mod._buffers[key] = buf.to(target)

        if recurse:
            for submodule in module.modules():
                move_one(submodule)
        else:
            move_one(module)
    return module


class _ResidentBlockStager:
    """Temporarily yield tail resident blocks to CPU while VAE runs on tight GPUs.

    Retains references to the original frozen CPU/mmap tensors so yielding back to
    CPU drops GPU allocations immediately without PCIe D2H copies or extra host RAM.
    Supports two yield tiers:
    - forward (``backward=False``): yields ``blocks[forward_offset:]``
    - backward (``backward=True``): yields all managed ``blocks`` for FP32 autograd.
    """

    def __init__(
        self,
        blocks,
        *,
        onload_device,
        offload_device=_CPU,
        forward_offset: int = 0,
    ):
        self.blocks = list(blocks)
        self.forward_offset = max(0, min(int(forward_offset), len(self.blocks)))
        self.onload_device = torch.device(onload_device)
        self.offload_device = torch.device(offload_device)
        self._cpu_params = {}
        self._cpu_buffers = {}
        with torch.inference_mode(False), torch.no_grad():
            for block in self.blocks:
                for param in block.parameters():
                    self._cpu_params[param] = (
                        _apply_wrapper_tensor(
                            param, lambda t: t.data.to(self.offload_device)
                        )
                        if hasattr(param, "__tensor_flatten__")
                        else param.data.to(self.offload_device)
                    )
                for buf in block.buffers():
                    self._cpu_buffers[buf] = (
                        _apply_wrapper_tensor(
                            buf, lambda t: t.data.to(self.offload_device)
                        )
                        if hasattr(buf, "__tensor_flatten__")
                        else buf.data.to(self.offload_device)
                    )

    @property
    def forward_blocks(self):
        return self.blocks[self.forward_offset :]

    @property
    def backward_only_blocks(self):
        return self.blocks[: self.forward_offset]

    def _restore_block_to_offload(self, block) -> None:
        with torch.inference_mode(False), torch.no_grad():
            for param in block.parameters():
                if _tensor_on_device(param, self.offload_device):
                    continue
                src = self._cpu_params[param]
                if hasattr(param, "__tensor_flatten__"):
                    # Rebuild outer wrapper so swap_tensors drops GPU inner tensors
                    # instead of moving them into self._cpu_params.
                    fresh = _apply_wrapper_tensor(src, lambda t: t)
                    _swap_param(param, fresh)
                else:
                    _swap_param(param, src.detach())
            for buf in block.buffers():
                if _tensor_on_device(buf, self.offload_device):
                    continue
                src = self._cpu_buffers[buf]
                if hasattr(buf, "__tensor_flatten__"):
                    fresh = _apply_wrapper_tensor(src, lambda t: t)
                    torch.utils.swap_tensors(buf, fresh)
                else:
                    torch.utils.swap_tensors(buf, src.detach())

    def _onload_blocks(self, targets) -> bool:
        moved_any = False
        moved_blocks = []
        with torch.inference_mode(False), torch.no_grad():
            for block in targets:
                if _block_all_on_device(block, self.onload_device):
                    continue
                moved_any = True
                try:
                    for param in block.parameters():
                        if _tensor_on_device(param, self.onload_device):
                            continue
                        src = self._cpu_params[param]
                        if hasattr(param, "__tensor_flatten__"):
                            moved = _apply_wrapper_tensor(
                                src, lambda t: t.to(self.onload_device)
                            )
                            _swap_param(param, moved)
                        else:
                            _swap_param(param, src.to(self.onload_device))
                    for buf in block.buffers():
                        if _tensor_on_device(buf, self.onload_device):
                            continue
                        src = self._cpu_buffers[buf]
                        if hasattr(buf, "__tensor_flatten__"):
                            moved = _apply_wrapper_tensor(
                                src, lambda t: t.to(self.onload_device)
                            )
                            torch.utils.swap_tensors(buf, moved)
                        else:
                            torch.utils.swap_tensors(buf, src.to(self.onload_device))
                except BaseException:
                    try:
                        self._restore_block_to_offload(block)
                        for prev in reversed(moved_blocks):
                            self._restore_block_to_offload(prev)
                    finally:
                        _empty_cuda_cache(self.onload_device)
                    raise
                moved_blocks.append(block)
        return moved_any

    def is_on_device(self) -> bool:
        return all(
            _block_all_on_device(block, self.onload_device) for block in self.blocks
        )

    def onload(self) -> bool:
        if not self.blocks:
            return False
        return self._onload_blocks(self.blocks)

    def offload(self, *, backward: bool = False) -> bool:
        if not self.blocks:
            return False
        targets = self.blocks if backward else self.blocks[self.forward_offset :]
        moved_any = False
        with torch.inference_mode(False), torch.no_grad():
            for block in targets:
                if _block_all_on_device(block, self.offload_device):
                    continue
                moved_any = True
                self._restore_block_to_offload(block)
        return moved_any


def _prefix_fitting_budget(
    non_block_bytes: int, block_sizes: list[int], budget: int
) -> int:
    if non_block_bytes > budget:
        return 0
    used = non_block_bytes
    count = 0
    for size in block_sizes:
        if used + size > budget:
            break
        used += size
        count += 1
    return count


def _apply_transformer_offload(
    transformer,
    plan,
    *,
    onload_device: torch.device,
    offload_device: torch.device = _CPU,
    vae_bytes: int = 0,
    block_attr: str | None = None,
):
    effective_block_attr = (
        block_attr if block_attr is not None else plan.get("block_attr")
    )
    resolved_attr, blocks = _resolve_block_list(
        transformer, block_attr=effective_block_attr
    )
    mode = plan["mode"]
    if mode == "block_offload":
        use_stream = onload_device.type == "cuda" and torch.cuda.is_available()
        try:
            if callable(getattr(transformer, "enable_group_offload", None)):
                transformer.enable_group_offload(
                    offload_type="block_level",
                    num_blocks_per_group=1,
                    use_stream=use_stream,
                    onload_device=onload_device,
                    offload_device=offload_device,
                    low_cpu_mem_usage=True,
                )
            else:
                from diffusers.hooks import apply_group_offloading

                apply_group_offloading(
                    transformer,
                    offload_type="block_level",
                    num_blocks_per_group=1,
                    use_stream=use_stream,
                    onload_device=onload_device,
                    offload_device=offload_device,
                    low_cpu_mem_usage=True,
                )
        except BaseException:
            try:
                _offload_module_groups([transformer])
                _remove_group_offload_hooks(transformer)
            finally:
                _empty_cuda_cache(onload_device)
            raise
        return None

    block_list, block_sizes, non_block_bytes = _measure_transformer_blocks(
        transformer, block_attr=resolved_attr
    )
    resident_blocks = plan["resident_blocks"]
    total_blocks = len(block_list)

    stager = None
    forward_safe_prefix = resident_blocks
    backward_safe_prefix = resident_blocks
    if not _same_device(onload_device, offload_device) and resident_blocks > 0:
        if mode == "full_gpu":
            # Keep all resident blocks on GPU during DiT (zero per-block hooks/overhead),
            # but always attach a zero-copy CPU-reference stager (backward_safe_prefix=0)
            # so entering video_vae (especially FP32 720p backward) yields all resident
            # DiT blocks to CPU (<1 ms) and enter_phase("dit") restores them cleanly.
            if (
                vae_bytes > 0
                and plan["resident_bytes"] + vae_bytes > plan["budget_bytes"]
            ):
                forward_coexist_budget = max(0, plan["budget_bytes"] - vae_bytes)
                forward_safe_prefix = _prefix_fitting_budget(
                    non_block_bytes,
                    block_sizes[:resident_blocks],
                    forward_coexist_budget,
                )
            backward_safe_prefix = 0
        elif vae_bytes > 0:
            backward_extra = round(DEFAULT_VAE_BACKWARD_EXTRA_GIB * _GIB)
            forward_coexist_budget = max(0, plan["budget_bytes"] - vae_bytes)
            if plan["resident_bytes"] + vae_bytes > plan["budget_bytes"]:
                forward_safe_prefix = _prefix_fitting_budget(
                    non_block_bytes,
                    block_sizes[:resident_blocks],
                    forward_coexist_budget,
                )
            if (
                plan["resident_bytes"] + vae_bytes + backward_extra
                > plan["budget_bytes"]
            ):
                # During FP32 Video-VAE or Audio-VAE autograd backward the transformer is
                # idle; yielding all resident blocks via the zero-copy CPU reference stager
                # takes <1 ms and gives full VRAM headroom on tight GPUs while keeping all
                # resident blocks on GPU during DiT.
                backward_safe_prefix = 0
            backward_safe_prefix = min(backward_safe_prefix, forward_safe_prefix)
        if backward_safe_prefix < resident_blocks:
            stager = _ResidentBlockStager(
                block_list[backward_safe_prefix:resident_blocks],
                onload_device=onload_device,
                offload_device=offload_device,
                forward_offset=forward_safe_prefix - backward_safe_prefix,
            )
            stager.offload(backward=False)

    try:
        if mode == "full_gpu":
            if stager is None:
                _move_module_to_device(transformer, onload_device)
            else:
                for child in transformer.children():
                    if child is blocks:
                        continue
                    _move_module_to_device(child, onload_device)
                _move_module_to_device(transformer, onload_device, recurse=False)
                for block in block_list[:backward_safe_prefix]:
                    _move_module_to_device(block, onload_device)
                stager._onload_blocks(stager.backward_only_blocks)
            return stager

        # Hybrid mode: keep non-block modules and blocks[:resident_blocks] resident,
        # and apply Diffusers 0.44 block-level group offloading only to blocks[resident_blocks:].
        from diffusers.hooks.group_offloading import (
            _GROUP_OFFLOADING,
            GroupOffloadingConfig,
            GroupOffloadingHook,
            GroupOffloadingType,
            ModuleGroup,
            _raise_error_if_accelerate_model_or_sequential_hook_present,
        )
        from diffusers.hooks.hooks import HookRegistry
        from diffusers.utils.torch_utils import TorchDeviceBackend

        _raise_error_if_accelerate_model_or_sequential_hook_present(transformer)

        for child in transformer.children():
            if child is blocks:
                continue
            _move_module_to_device(child, onload_device)
        _move_module_to_device(transformer, onload_device, recurse=False)
        for block in block_list[:backward_safe_prefix]:
            _move_module_to_device(block, onload_device)
        if stager is not None:
            stager._onload_blocks(stager.backward_only_blocks)

        use_stream = onload_device.type == "cuda" and torch.cuda.is_available()
        stream = TorchDeviceBackend(onload_device).Stream() if use_stream else None
        config = GroupOffloadingConfig(
            onload_device=onload_device,
            offload_device=offload_device,
            offload_type=GroupOffloadingType.BLOCK_LEVEL,
            num_blocks_per_group=1,
            non_blocking=use_stream,
            stream=stream,
            record_stream=False,
            low_cpu_mem_usage=True,
            exclude_kwargs=getattr(transformer, "_skip_keys", None),
        )

        offloaded_hooks = []
        for idx in range(resident_blocks, total_blocks):
            block = block_list[idx]
            registry = HookRegistry.check_if_exists_or_initialize(block)
            existing = registry.get_hook(_GROUP_OFFLOADING)
            if existing is not None:
                offloaded_hooks.append(existing)
                continue
            group = ModuleGroup(
                modules=[block],
                offload_device=offload_device,
                onload_device=onload_device,
                offload_leader=block,
                onload_leader=block,
                non_blocking=use_stream,
                stream=stream,
                record_stream=False,
                low_cpu_mem_usage=True,
                onload_self=True,
                group_id=f"{resolved_attr}_{idx}_{idx}",
            )
            hook = GroupOffloadingHook(group, config=config)
            registry.register_hook(hook, _GROUP_OFFLOADING)
            offloaded_hooks.append(hook)

        for old_handle in getattr(transformer, "_lsp_offload_handles", ()):
            old_handle.remove()
        prefetch_handles = []
        if stream is not None and offloaded_hooks and resident_blocks > 0:
            for i in range(len(offloaded_hooks) - 1):
                offloaded_hooks[i].next_group = offloaded_hooks[i + 1].group
                offloaded_hooks[i + 1].group.onload_self = False
            first_group = offloaded_hooks[0].group
            first_group.onload_self = False

            def _prefetch_first_offloaded(_module, _args):
                first_group.onload_()

            prefetch_handles.append(
                block_list[resident_blocks - 1].register_forward_pre_hook(
                    _prefetch_first_offloaded
                )
            )
        transformer._lsp_offload_handles = tuple(prefetch_handles)

        if hasattr(transformer, "_diffusers_hook"):
            transformer._diffusers_hook.invalidate_child_registries_cache()

        return stager
    except BaseException:
        try:
            if stager is not None:
                stager.offload(backward=True)
            _offload_module_groups([transformer])
            for handle in getattr(transformer, "_lsp_offload_handles", ()):
                handle.remove()
            if hasattr(transformer, "_lsp_offload_handles"):
                delattr(transformer, "_lsp_offload_handles")
            _remove_group_offload_hooks(transformer)
            if not _same_device(
                onload_device, offload_device
            ) and _has_accelerator_tensors(transformer, offload_device):
                _move_module_to_device(transformer, offload_device)
        finally:
            _empty_cuda_cache(onload_device)
        raise


def _collect_managed_modules(pipe) -> list[torch.nn.Module]:
    """Gather all deduplicated nn.Modules associated with pipe's offload state."""
    candidates = []
    managed = getattr(pipe, "_lsp_managed_modules", None)
    if managed is not None:
        candidates.extend(managed)
    spec = getattr(pipe, "_lsp_offload_spec", None)
    if isinstance(spec, OffloadSpec):
        for _, attr in spec.component_attrs:
            mod = getattr(pipe, attr, None)
            if mod is not None:
                candidates.append(mod)
        for phase in spec.phases:
            mod = getattr(pipe, spec.attr_for_phase(phase), None)
            if mod is not None:
                candidates.append(mod)
    components = getattr(pipe, "components", None)
    if isinstance(components, dict):
        candidates.extend(components.values())
    for attr in ("transformer", "transformer_ref", "text_encoder", "vae", "audio_vae"):
        mod = getattr(pipe, attr, None)
        if mod is not None:
            candidates.append(mod)
    seen: set[int] = set()
    unique: list[torch.nn.Module] = []
    for mod in candidates:
        if isinstance(mod, torch.nn.Module) and id(mod) not in seen:
            seen.add(id(mod))
            unique.append(mod)
    return unique


def _offload_module_groups(modules: Iterable[torch.nn.Module]) -> None:
    """Synchronize streams and offload any stranded Diffusers ModuleGroups."""
    seen_groups: set[int] = set()
    with torch.inference_mode(False), torch.no_grad():
        for root in modules:
            if not isinstance(root, torch.nn.Module):
                continue
            for mod in root.modules():
                registry = getattr(mod, "_diffusers_hook", None)
                hooks = getattr(registry, "hooks", None)
                if not isinstance(hooks, dict):
                    continue
                for hook in hooks.values():
                    group = getattr(hook, "group", None)
                    if group is None or id(group) in seen_groups:
                        continue
                    seen_groups.add(id(group))
                    stream = getattr(group, "stream", None)
                    if stream is not None and hasattr(stream, "synchronize"):
                        stream.synchronize()
                    if callable(getattr(group, "offload_", None)):
                        group.offload_()


def _remove_group_offload_hooks(mod: torch.nn.Module) -> None:
    """Remove all Diffusers group-offloading hooks from mod and its submodules."""
    try:
        from diffusers.hooks.group_offloading import (
            _GROUP_OFFLOADING,
            _LAYER_EXECUTION_TRACKER,
            _LAZY_PREFETCH_GROUP_OFFLOADING,
        )
    except ImportError:
        return
    hook_names = (
        _GROUP_OFFLOADING,
        _LAYER_EXECUTION_TRACKER,
        _LAZY_PREFETCH_GROUP_OFFLOADING,
    )
    surviving = []
    for sub in mod.modules():
        registry = getattr(sub, "_diffusers_hook", None)
        if registry is None or not hasattr(registry, "remove_hook"):
            continue
        for name in hook_names:
            registry.remove_hook(name, recurse=False)
        hooks = getattr(registry, "hooks", None)
        hook_order = getattr(registry, "_hook_order", None)
        if not hooks and not hook_order and hasattr(sub, "_diffusers_hook"):
            delattr(sub, "_diffusers_hook")
        else:
            surviving.append(registry)
    for registry in surviving:
        if hasattr(registry, "invalidate_child_registries_cache"):
            registry.invalidate_child_registries_cache()


def _detach_phase_coordinator(pipe) -> None:
    if pipe is None:
        return
    for handle in getattr(pipe, "_lsp_offload_handles", ()):
        handle.remove()
    for attr in ("_lsp_offload_handles", "_lsp_enter_phase", "_lsp_park_all"):
        if hasattr(pipe, attr):
            delattr(pipe, attr)
    for mod in _collect_managed_modules(pipe):
        if hasattr(mod, "_lsp_ensure_onloaded"):
            delattr(mod, "_lsp_ensure_onloaded")


def offload_stranded(pipe) -> None:
    """Return stranded stager blocks, group-offload hooks, and parked components to CPU."""
    if pipe is None:
        return
    _offload_module_groups(_collect_managed_modules(pipe))

    spec = getattr(pipe, "_lsp_offload_spec", None)
    enter_phase = getattr(pipe, "_lsp_enter_phase", None)
    park_all = getattr(pipe, "_lsp_park_all", None)
    if callable(enter_phase) and (
        not isinstance(spec, OffloadSpec) or "text_encoder" in spec.phases
    ):
        enter_phase("text_encoder")
    elif callable(park_all):
        park_all()
    else:
        stager = getattr(pipe, "_lsp_stager", None)
        if stager is not None and callable(getattr(stager, "offload", None)):
            stager.offload(backward=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def detach_offload(pipe) -> None:
    """Remove all LSP offload hooks, Diffusers offload hooks, and stager reference cycles."""
    if pipe is None:
        return
    managed = _collect_managed_modules(pipe)
    try:
        offload_stranded(pipe)
    except Exception:
        _LOGGER.debug(
            "failed to offload stranded components during detach", exc_info=True
        )
    _detach_phase_coordinator(pipe)

    stager = getattr(pipe, "_lsp_stager", None)
    if stager is not None:
        if hasattr(stager, "_cpu_params"):
            stager._cpu_params.clear()
        if hasattr(stager, "_cpu_buffers"):
            stager._cpu_buffers.clear()
        if hasattr(stager, "blocks"):
            stager.blocks.clear()
        delattr(pipe, "_lsp_stager")

    moved_accelerator = False
    for mod in managed:
        for handle in getattr(mod, "_lsp_offload_handles", ()):
            handle.remove()
        if hasattr(mod, "_lsp_offload_handles"):
            delattr(mod, "_lsp_offload_handles")
        if hasattr(mod, "_lsp_offload_plan"):
            delattr(mod, "_lsp_offload_plan")
        if hasattr(mod, "_lsp_ensure_onloaded"):
            delattr(mod, "_lsp_ensure_onloaded")
        _remove_group_offload_hooks(mod)
        if _has_accelerator_tensors(mod, _CPU):
            _move_module_to_device(mod, _CPU)
            moved_accelerator = True

    if moved_accelerator and torch.cuda.is_available():
        torch.cuda.empty_cache()

    for attr in ("_lsp_offload_spec", "_lsp_managed_modules", "_lsp_offload_plan"):
        if hasattr(pipe, attr):
            delattr(pipe, attr)

    manager = getattr(pipe, "_components_manager", None)
    if manager is not None and callable(
        getattr(manager, "disable_auto_cpu_offload", None)
    ):
        manager.disable_auto_cpu_offload()


def offload_stranded_h3(pipe) -> None:
    """Return stranded stager blocks, group-offload hooks, and VAEs to CPU and empty CUDA cache."""
    offload_stranded(pipe)


def detach_h3_offload(pipe) -> None:
    """Remove all LSP offload hooks, Diffusers offload hooks, and stager reference cycles."""
    detach_offload(pipe)


def _relocate_tensors(value, target: torch.device):
    """Recursively relocate mismatched torch.Tensors inside containers to target."""
    if isinstance(value, torch.Tensor):
        if not _same_device(value.device, target):
            return value.to(target), True
        return value, False
    if isinstance(value, tuple):
        moved = False
        items = []
        for item in value:
            new_item, item_moved = _relocate_tensors(item, target)
            if item_moved:
                moved = True
            items.append(new_item)
        if not moved:
            return value, False
        if hasattr(value, "_fields"):
            return type(value)(*items), True
        return tuple(items), True
    if isinstance(value, list):
        moved = False
        items = []
        for item in value:
            new_item, item_moved = _relocate_tensors(item, target)
            if item_moved:
                moved = True
            items.append(new_item)
        return (items, True) if moved else (value, False)
    if isinstance(value, dict):
        moved = False
        new_dict = {}
        for k, v in value.items():
            new_v, v_moved = _relocate_tensors(v, target)
            if v_moved:
                moved = True
            new_dict[k] = new_v
        return (new_dict, True) if moved else (value, False)
    return value, False


def _resolve_phase_modules(
    pipe,
    transformer,
    *,
    spec: OffloadSpec,
    text_encoder=None,
) -> dict[str, torch.nn.Module | None]:
    """Resolve phase names to nn.Modules and fail closed if two phases alias the same module."""
    phase_modules: dict[str, torch.nn.Module | None] = {}
    seen_mods: dict[int, str] = {}
    for phase in spec.phases:
        if phase == "dit" and isinstance(transformer, torch.nn.Module):
            mod = transformer
        elif phase == "text_encoder" and isinstance(text_encoder, torch.nn.Module):
            mod = text_encoder
        else:
            raw = getattr(pipe, spec.attr_for_phase(phase), None)
            mod = raw if isinstance(raw, torch.nn.Module) else None
        if mod is not None:
            mid = id(mod)
            if mid in seen_mods:
                raise ValueError(
                    f"phases {seen_mods[mid]!r} and {phase!r} alias the same module "
                    f"({type(mod).__name__})"
                )
            seen_mods[mid] = phase
        phase_modules[phase] = mod
    return phase_modules


def _install_phase_coordinator(
    pipe,
    transformer,
    *,
    spec: OffloadSpec | None = None,
    device="cuda",
    offload_device="cpu",
    stager=None,
    text_encoder=None,
):
    """Install a unified, lock-guarded N-phase GPU coordinator on pipe.

    Coordinates mutual exclusion across ``spec.phases`` (default 3-phase video-only
    ``("text_encoder", "dit", "video_vae")``, or 4-phase A/V for H3) under a reentrant
    ``RLock``, with ``<1ms`` zero-copy resident-block yield on non-DiT phases.
    """
    active_spec = spec if spec is not None else OffloadSpec()
    if not isinstance(active_spec, OffloadSpec):
        raise TypeError(
            f"spec must be an OffloadSpec or None, got {type(active_spec).__name__}"
        )

    phase_modules = _resolve_phase_modules(
        pipe,
        transformer,
        spec=active_spec,
        text_encoder=text_encoder,
    )
    _detach_phase_coordinator(pipe)

    valid_phases = frozenset(active_spec.phases)
    parkable_phase_order = tuple(
        phase
        for phase in active_spec.phases
        if phase not in ("dit", "text_encoder") and phase_modules.get(phase) is not None
    )

    has_coordinator_target = (
        any(phase_modules.get(p) is not None for p in active_spec.phases if p != "dit")
        or stager is not None
    )
    if not has_coordinator_target:
        return ()

    onload = _normalize_device(device)
    offload = _normalize_device(offload_device)
    if _same_device(onload, offload):
        return ()

    phase_lock = RLock()

    def _park_module(mod) -> bool:
        if not isinstance(mod, torch.nn.Module):
            return False
        current = _vae_device(mod)
        if current is not None and not _same_device(current, offload):
            with torch.inference_mode(False), torch.no_grad():
                mod.to(offload)
            return True
        return False

    def _onload_module(mod) -> bool:
        if not isinstance(mod, torch.nn.Module):
            return False
        current = _vae_device(mod)
        if current is None or not _same_device(current, onload):
            try:
                with torch.inference_mode(False), torch.no_grad():
                    mod.to(onload)
            except BaseException:
                try:
                    with torch.inference_mode(False), torch.no_grad():
                        mod.to(offload)
                finally:
                    _empty_cuda_cache(onload)
                raise
            return True
        return False

    def _park_all_locked() -> bool:
        freed = False
        for p in parkable_phase_order:
            if _park_module(phase_modules.get(p)):
                freed = True
        if stager is not None and stager.offload(backward=True):
            freed = True
        if freed:
            _empty_cuda_cache(onload)
        return freed

    def park_all() -> bool:
        with phase_lock:
            return _park_all_locked()

    def enter_phase(phase: str, *, backward: bool = False):
        if phase not in valid_phases:
            raise ValueError(f"unsupported GPU phase {phase!r}")
        with phase_lock:
            if phase == "dit":
                freed = False
                for p in parkable_phase_order:
                    if _park_module(phase_modules.get(p)):
                        freed = True
                if freed:
                    _empty_cuda_cache(onload)
                if stager is not None:
                    try:
                        stager.onload()
                    except BaseException:
                        _empty_cuda_cache(onload)
                        raise
                return phase_modules.get("dit")
            if phase == "text_encoder":
                _park_all_locked()
                return phase_modules.get("text_encoder")

            freed = False
            for p in parkable_phase_order:
                if p == phase:
                    continue
                if _park_module(phase_modules.get(p)):
                    freed = True
            if stager is not None and stager.offload(backward=True):
                freed = True
            if freed:
                _empty_cuda_cache(onload)
            target = phase_modules.get(phase)
            _onload_module(target)
            return target

    pipe._lsp_enter_phase = enter_phase
    pipe._lsp_park_all = park_all
    pipe._lsp_stager = stager
    pipe._lsp_offload_spec = active_spec

    managed_mods: list[torch.nn.Module] = []
    seen_ids: set[int] = set()
    for mod in (transformer, text_encoder, *phase_modules.values()):
        if isinstance(mod, torch.nn.Module) and id(mod) not in seen_ids:
            seen_ids.add(id(mod))
            managed_mods.append(mod)
    pipe._lsp_managed_modules = tuple(managed_mods)

    def _make_ensure_onloaded(phase_name: str):
        def _ensure(backward: bool = False):
            return enter_phase(phase_name, backward=backward)

        return _ensure

    def _make_parkable_pre_hook(phase_name: str):
        def _onload_component(module, args, kwargs):
            enter_phase(phase_name, backward=torch.is_grad_enabled())
            actual = _module_device(module)
            if actual is None:
                return None
            new_args, args_moved = _relocate_tensors(args, actual)
            new_kwargs, kwargs_moved = _relocate_tensors(kwargs, actual)
            if args_moved or kwargs_moved:
                return new_args, new_kwargs
            return None

        return _onload_component

    handles = []
    dit_mod = phase_modules.get("dit")
    if isinstance(dit_mod, torch.nn.Module):

        def _enter_dit(_module, _args):
            enter_phase("dit")

        handles.append(dit_mod.register_forward_pre_hook(_enter_dit, prepend=True))

    te_mod = phase_modules.get("text_encoder")
    if isinstance(te_mod, torch.nn.Module):

        def _enter_text_encoder(_module, _args):
            enter_phase("text_encoder")

        handles.append(
            te_mod.register_forward_pre_hook(_enter_text_encoder, prepend=True)
        )

    # Hook parkable entry submodules (not bound instance methods) so shallow copy(vae)
    # in refine._checkpoint_h3 still binds local._decode_clip and triggers onload.
    for phase_name in parkable_phase_order:
        mod = phase_modules[phase_name]
        if mod is None:
            continue
        mod._lsp_ensure_onloaded = _make_ensure_onloaded(phase_name)
        pre_hook = _make_parkable_pre_hook(phase_name)
        hooked: set[int] = set()
        targets: list[torch.nn.Module] = [mod]
        sub_attrs = _PHASE_SUBMODULE_HOOKS.get(phase_name, _DEFAULT_PARKABLE_SUBMODULES)
        for attr in sub_attrs:
            sub = getattr(mod, attr, None)
            if isinstance(sub, torch.nn.Module):
                targets.append(sub)
        for target in targets:
            if id(target) in hooked:
                continue
            hooked.add(id(target))
            handles.append(
                target.register_forward_pre_hook(
                    pre_hook, prepend=True, with_kwargs=True
                )
            )

    pipe._lsp_offload_handles = tuple(handles)
    return pipe._lsp_offload_handles


def _park_vae_during_dit(
    pipe,
    transformer,
    *,
    device="cuda",
    offload_device="cpu",
    stager=None,
    spec: OffloadSpec | None = None,
):
    """Backward-compatible wrapper installing the lock-guarded phase coordinator on pipe."""
    return _install_phase_coordinator(
        pipe,
        transformer,
        spec=spec if spec is not None else H3_OFFLOAD_SPEC,
        device=device,
        offload_device=offload_device,
        stager=stager,
    )


def attach_hybrid_offload(
    pipe,
    transformer,
    *,
    text_encoder=None,
    spec: OffloadSpec | None = None,
    device="cuda",
    reserve_bytes: int | None = None,
):
    """Attach byte-budget hybrid transformer offload and N-phase GPU coordination.

    Works for both standard BF16/FP16/FP32/FP8 and torchao-quantized transformers
    (``spec.require_quantized=False`` by default) and is idempotent on re-attach.
    """
    from diffusers.hooks import apply_group_offloading
    from diffusers.hooks.group_offloading import (
        _get_group_onload_device,
        _is_group_offload_enabled,
    )

    if pipe is None:
        raise ValueError("pipe must not be None")
    if not isinstance(transformer, torch.nn.Module):
        raise TypeError("transformer must be a torch.nn.Module")

    active_spec = spec if spec is not None else OffloadSpec()
    if not isinstance(active_spec, OffloadSpec):
        raise TypeError(
            f"spec must be an OffloadSpec or None, got {type(active_spec).__name__}"
        )
    if "dit" not in active_spec.phases:
        raise ValueError(
            "OffloadSpec.phases must include 'dit' for hybrid transformer offload"
        )

    dit_attr = active_spec.attr_for_phase("dit")
    te_attr = active_spec.attr_for_phase("text_encoder")
    if text_encoder is not None:
        if not isinstance(text_encoder, torch.nn.Module):
            raise TypeError("text_encoder must be a torch.nn.Module or None")
        if "text_encoder" not in active_spec.phases:
            raise ValueError(
                "text_encoder was provided but 'text_encoder' is not in OffloadSpec.phases"
            )
    elif "text_encoder" in active_spec.phases:
        candidate_te = getattr(pipe, te_attr, None)
        if isinstance(candidate_te, torch.nn.Module):
            text_encoder = candidate_te

    if reserve_bytes is not None:
        if (
            isinstance(reserve_bytes, bool)
            or not isinstance(reserve_bytes, int)
            or reserve_bytes < 0
        ):
            raise ValueError(
                f"reserve_bytes must be a non-negative integer, got {reserve_bytes!r}"
            )
        effective_reserve_bytes = reserve_bytes
    else:
        effective_reserve_bytes = resolve_vram_reserve_bytes(active_spec.reserve_gib)

    if active_spec.require_quantized:
        from torchao.quantization import Int8Tensor

        quant_targets = (
            (transformer, text_encoder) if text_encoder is not None else (transformer,)
        )
        for module in quant_targets:
            if not any(isinstance(p, Int8Tensor) for p in module.parameters()):
                raise RuntimeError(f"INT8 weights missing from {type(module).__name__}")

    # Validate phase-to-module uniqueness before mutating pipe or detaching prior hooks.
    resolved_phase_modules = _resolve_phase_modules(
        pipe,
        transformer,
        spec=active_spec,
        text_encoder=text_encoder,
    )

    onload_device = _normalize_device(device)
    offload_device = _CPU
    total_bytes = _device_total_bytes(onload_device)
    plan = plan_resident_blocks(
        transformer,
        total_bytes=total_bytes,
        reserve_bytes=effective_reserve_bytes,
        block_attr=active_spec.block_attr,
    )

    parkable_modules = [
        mod
        for phase in active_spec.phases
        if phase not in ("dit", "text_encoder")
        and isinstance((mod := resolved_phase_modules.get(phase)), torch.nn.Module)
    ]
    new_active_ids = {
        id(mod)
        for mod in (transformer, text_encoder, *parkable_modules)
        if isinstance(mod, torch.nn.Module)
    }

    # All validation and planning succeeded; snapshot previously managed modules and
    # cleanly detach prior offload state so re-attach leaves zero orphaned hooks.
    old_managed = _collect_managed_modules(pipe)
    _detach_phase_coordinator(pipe)
    old_stager = getattr(pipe, "_lsp_stager", None)
    if old_stager is not None:
        if callable(getattr(old_stager, "offload", None)):
            old_stager.offload(backward=True)
        if hasattr(old_stager, "_cpu_params"):
            old_stager._cpu_params.clear()
        if hasattr(old_stager, "_cpu_buffers"):
            old_stager._cpu_buffers.clear()
        if hasattr(old_stager, "blocks"):
            old_stager.blocks.clear()
        delattr(pipe, "_lsp_stager")

    reuse_text_encoder_hooks = (
        text_encoder is not None
        and _is_group_offload_enabled(text_encoder)
        and _same_device(_get_group_onload_device(text_encoder), onload_device)
    )

    cleanup_seen: set[int] = set()
    for mod in (*old_managed, transformer):
        if not isinstance(mod, torch.nn.Module) or id(mod) in cleanup_seen:
            continue
        cleanup_seen.add(id(mod))
        if reuse_text_encoder_hooks and mod is text_encoder:
            _offload_module_groups([mod])
            for old_handle in getattr(mod, "_lsp_offload_handles", ()):
                old_handle.remove()
            for attr in (
                "_lsp_offload_handles",
                "_lsp_offload_plan",
                "_lsp_ensure_onloaded",
            ):
                if hasattr(mod, attr):
                    delattr(mod, attr)
            continue
        _offload_module_groups([mod])
        for old_handle in getattr(mod, "_lsp_offload_handles", ()):
            old_handle.remove()
        for attr in (
            "_lsp_offload_handles",
            "_lsp_offload_plan",
            "_lsp_ensure_onloaded",
        ):
            if hasattr(mod, attr):
                delattr(mod, attr)
        _remove_group_offload_hooks(mod)
        if id(mod) not in new_active_ids and _has_accelerator_tensors(
            mod, offload_device
        ):
            _move_module_to_device(mod, offload_device)

    for attr in ("_lsp_offload_spec", "_lsp_managed_modules", "_lsp_offload_plan"):
        if hasattr(pipe, attr):
            delattr(pipe, attr)

    transformer.eval().requires_grad_(False)
    if text_encoder is not None:
        text_encoder.eval().requires_grad_(False)
    for mod in parkable_modules:
        mod.eval().requires_grad_(False)

    vae_bytes = (
        max((module_bytes(mod) for mod in parkable_modules), default=0)
        if not _same_device(onload_device, offload_device)
        else 0
    )

    stager = None
    installed_te_offload = False
    try:
        stager = _apply_transformer_offload(
            transformer,
            plan,
            onload_device=onload_device,
            offload_device=offload_device,
            vae_bytes=vae_bytes,
            block_attr=plan["block_attr"],
        )

        if callable(getattr(pipe, "update_components", None)):
            updates = {dit_attr: transformer}
            if text_encoder is not None:
                updates[te_attr] = text_encoder
            pipe.update_components(**updates)
        else:
            if getattr(pipe, dit_attr, None) is not transformer:
                setattr(pipe, dit_attr, transformer)
            if (
                text_encoder is not None
                and getattr(pipe, te_attr, None) is not text_encoder
            ):
                setattr(pipe, te_attr, text_encoder)

        _install_phase_coordinator(
            pipe,
            transformer,
            spec=active_spec,
            device=onload_device,
            offload_device=offload_device,
            stager=stager,
            text_encoder=text_encoder,
        )

        # Pin only the active group. Pinning both complete stacks duplicates host storage.
        if text_encoder is not None:
            already_offloaded = _is_group_offload_enabled(text_encoder)
            if already_offloaded and _same_device(
                _get_group_onload_device(text_encoder), onload_device
            ):
                _offload_module_groups([text_encoder])
            else:
                if already_offloaded:
                    _offload_module_groups([text_encoder])
                    _remove_group_offload_hooks(text_encoder)
                installed_te_offload = True
                apply_group_offloading(
                    text_encoder,
                    offload_type="leaf_level",
                    onload_device=onload_device,
                    offload_device=offload_device,
                    low_cpu_mem_usage=True,
                )
    except BaseException:
        try:
            _detach_phase_coordinator(pipe)
            active_stager = getattr(pipe, "_lsp_stager", None) or stager
            if active_stager is not None:
                if callable(getattr(active_stager, "offload", None)):
                    active_stager.offload(backward=True)
                if hasattr(active_stager, "_cpu_params"):
                    active_stager._cpu_params.clear()
                if hasattr(active_stager, "_cpu_buffers"):
                    active_stager._cpu_buffers.clear()
                if hasattr(active_stager, "blocks"):
                    active_stager.blocks.clear()
            if hasattr(pipe, "_lsp_stager"):
                delattr(pipe, "_lsp_stager")

            _offload_module_groups([transformer])
            for handle in getattr(transformer, "_lsp_offload_handles", ()):
                handle.remove()
            for attr in ("_lsp_offload_handles", "_lsp_offload_plan"):
                if hasattr(transformer, attr):
                    delattr(transformer, attr)
            _remove_group_offload_hooks(transformer)
            if _has_accelerator_tensors(transformer, offload_device):
                _move_module_to_device(transformer, offload_device)

            if installed_te_offload and text_encoder is not None:
                _offload_module_groups([text_encoder])
                _remove_group_offload_hooks(text_encoder)

            for mod in parkable_modules:
                if hasattr(mod, "_lsp_ensure_onloaded"):
                    delattr(mod, "_lsp_ensure_onloaded")

            for attr in (
                "_lsp_offload_spec",
                "_lsp_managed_modules",
                "_lsp_offload_plan",
            ):
                if hasattr(pipe, attr):
                    delattr(pipe, attr)
        finally:
            _empty_cuda_cache(onload_device)
        raise

    managed_mods: list[torch.nn.Module] = []
    seen_ids: set[int] = set()
    for mod in (transformer, text_encoder, *parkable_modules):
        if isinstance(mod, torch.nn.Module) and id(mod) not in seen_ids:
            seen_ids.add(id(mod))
            managed_mods.append(mod)

    transformer._lsp_offload_plan = dict(plan)
    pipe._lsp_offload_plan = dict(plan)
    pipe._lsp_offload_spec = active_spec
    pipe._lsp_managed_modules = tuple(managed_mods)
    return pipe


def load_h3_int8(
    pipe, root, parts, *, device="cuda", text_encoder=None, reserve_gib=None
):
    """Quantize the two large components during loading from the pinned BF16 snapshot."""
    from diffusers import MiniMaxH3Transformer3DModel, TorchAoConfig
    from torchao.quantization import Int8WeightOnlyConfig
    from transformers import Qwen3VLForConditionalGeneration
    from transformers import TorchAoConfig as TextTorchAoConfig

    if text_encoder is not None and not isinstance(
        text_encoder, Qwen3VLForConditionalGeneration
    ):
        raise TypeError("expected the H3 Qwen3-VL text encoder")
    name = "transformer_ref" if "transformer_ref" in parts else "transformer"
    # Move the decoder first so its FP32 weights never compete for host RAM with both stacks.
    other = [key for key in parts if key not in (name, "text_encoder")]
    pipe.load_components(
        names=other,
        pretrained_model_name_or_path=root,
        local_files_only=True,
        dtype={
            "default": torch.bfloat16,
            "vae": torch.float32,
            "audio_vae": torch.float32,
        },
    )
    for key in other:
        component = getattr(pipe, key, None)
        if component is None:
            raise RuntimeError(f"failed to load H3 component {key}")
        if isinstance(component, torch.nn.Module):
            component.eval().requires_grad_(False).to(device)

    options = {
        "dtype": torch.bfloat16,
        "local_files_only": True,
        "use_safetensors": True,
    }
    transformer = MiniMaxH3Transformer3DModel.from_pretrained(
        root,
        subfolder=name,
        quantization_config=TorchAoConfig(
            Int8WeightOnlyConfig(version=2),
            modules_to_not_convert=[
                "proj_in",
                "audio_proj_in",
                "context_embedder",
                "time_embedder",
                "time_proj",
                "token_refiner",
                "norm_out",
                "proj_out",
                "audio_proj_out",
            ],
        ),
        **options,
    )
    if text_encoder is None:
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            root,
            subfolder="text_encoder",
            quantization_config=TextTorchAoConfig(
                Int8WeightOnlyConfig(version=2),
                modules_to_not_convert=[
                    "model.visual",
                    "model.language_model.embed_tokens",
                    "model.language_model.norm",
                    "lm_head",
                ],
            ),
            **options,
        )
    pipe = attach_h3_int8(
        pipe,
        name,
        transformer,
        text_encoder,
        device=device,
        reserve_gib=reserve_gib,
    )
    from .contracts import MODELS

    base = MODELS["minimax-h3"]
    pipe._lsp_weights_source = {"repo": base.id, "revision": base.revision}
    pipe._lsp_int8_offload = True
    return pipe


def attach_h3_int8(
    pipe, name, transformer, text_encoder, *, device="cuda", reserve_gib=None
):
    """Apply VRAM-budgeted hybrid residency and on-demand VAE offloading for MiniMax-H3 INT8."""
    if text_encoder is None:
        raise TypeError("attach_h3_int8 requires a text_encoder module")
    spec = _h3_offload_spec(transformer_attr=name, reserve_gib=reserve_gib)
    pipe = attach_hybrid_offload(
        pipe,
        transformer,
        text_encoder=text_encoder,
        spec=spec,
        device=device,
    )
    pipe._lsp_int8_offload = True
    return pipe
