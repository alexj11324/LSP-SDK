"""MiniMax-H3 INT8 weight-only loading, hybrid VRAM residency, and frozen-parameter verification."""

import logging
import math
import os
from threading import RLock

import torch

_LOGGER = logging.getLogger(__name__)

DEFAULT_VRAM_HEADROOM_GIB = 12.0
DEFAULT_VAE_BACKWARD_EXTRA_GIB = 8.0
VRAM_HEADROOM_ENV = "LSP_H3_VRAM_HEADROOM_GIB"
_GIB = 1024**3
_CPU = torch.device("cpu")
_VALID_PHASES = frozenset({"text_encoder", "dit", "video_vae", "audio_vae"})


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


def resolve_vram_reserve_bytes(reserve_gib=None) -> int:
    """Resolve the activation/headroom VRAM reserve in bytes from argument or env."""
    if reserve_gib is None:
        raw = os.environ.get(VRAM_HEADROOM_ENV)
        if raw is None:
            gib = DEFAULT_VRAM_HEADROOM_GIB
        else:
            stripped = raw.strip()
            if not stripped:
                raise ValueError(
                    f"{VRAM_HEADROOM_ENV} must be a finite non-negative number of GiB, got {raw!r}"
                )
            try:
                gib = float(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"{VRAM_HEADROOM_ENV} must be a finite non-negative number of GiB, got {raw!r}"
                ) from exc
            if not math.isfinite(gib) or gib < 0:
                raise ValueError(
                    f"{VRAM_HEADROOM_ENV} must be a finite non-negative number of GiB, got {raw!r}"
                )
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


def _measure_transformer_blocks(transformer):
    blocks = getattr(transformer, "transformer_blocks", None)
    block_list = list(blocks) if isinstance(blocks, torch.nn.ModuleList) else []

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


def plan_resident_blocks(transformer, *, total_bytes, reserve_bytes=None) -> dict:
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

    block_list, block_sizes, non_block_bytes = _measure_transformer_blocks(transformer)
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


def _move_module_to_device(module: torch.nn.Module, device, *, recurse=True):
    """Move parameters and buffers to device, handling torchao wrapper subclasses safely."""
    target = torch.device(device)
    with torch.no_grad():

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
                    param.data = param.data.to(target)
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
        with torch.no_grad():
            for block in self.blocks:
                for param in block.parameters():
                    self._cpu_params[param] = (
                        _apply_wrapper_tensor(param, lambda t: t.data.cpu())
                        if hasattr(param, "__tensor_flatten__")
                        else param.data.cpu()
                    )
                for buf in block.buffers():
                    self._cpu_buffers[buf] = (
                        _apply_wrapper_tensor(buf, lambda t: t.data.cpu())
                        if hasattr(buf, "__tensor_flatten__")
                        else buf.data.cpu()
                    )

    @property
    def forward_blocks(self):
        return self.blocks[self.forward_offset :]

    @property
    def backward_only_blocks(self):
        return self.blocks[: self.forward_offset]

    def _restore_block_to_offload(self, block) -> None:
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
        with torch.no_grad():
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
                    self._restore_block_to_offload(block)
                    raise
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
        with torch.no_grad():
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
):
    mode = plan["mode"]
    if mode == "block_offload":
        transformer.enable_group_offload(
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=onload_device.type == "cuda" and torch.cuda.is_available(),
            onload_device=onload_device,
            offload_device=offload_device,
            low_cpu_mem_usage=True,
        )
        return None

    blocks = getattr(transformer, "transformer_blocks", None)
    block_list, block_sizes, non_block_bytes = _measure_transformer_blocks(transformer)
    resident_blocks = plan["resident_blocks"]
    total_blocks = len(block_list)

    stager = None
    forward_safe_prefix = resident_blocks
    backward_safe_prefix = resident_blocks
    if (
        not _same_device(onload_device, offload_device)
        and vae_bytes > 0
        and resident_blocks > 0
    ):
        backward_extra = round(DEFAULT_VAE_BACKWARD_EXTRA_GIB * _GIB)
        forward_coexist_budget = max(0, plan["budget_bytes"] - vae_bytes)
        if plan["resident_bytes"] + vae_bytes > plan["budget_bytes"]:
            forward_safe_prefix = _prefix_fitting_budget(
                non_block_bytes, block_sizes[:resident_blocks], forward_coexist_budget
            )
        if plan["resident_bytes"] + vae_bytes + backward_extra > plan["budget_bytes"]:
            # During FP32 Video-VAE or HiFi-GAN Audio-VAE autograd backward the
            # transformer is idle; yielding all resident blocks via the zero-copy CPU
            # reference stager takes <1 ms and gives full VRAM headroom on tight GPUs
            # while keeping all resident blocks on GPU during DiT.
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
            group_id=f"transformer_blocks_{idx}_{idx}",
        )
        hook = GroupOffloadingHook(group, config=config)
        registry.register_hook(hook, _GROUP_OFFLOADING)
        offloaded_hooks.append(hook)

    for old_handle in getattr(transformer, "_lsp_offload_handles", ()):
        old_handle.remove()
    prefetch_handles = []
    if stream is not None and offloaded_hooks:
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


def _detach_phase_coordinator(pipe) -> None:
    if pipe is None:
        return
    for handle in getattr(pipe, "_lsp_offload_handles", ()):
        handle.remove()
    if hasattr(pipe, "_lsp_offload_handles"):
        delattr(pipe, "_lsp_offload_handles")
    if hasattr(pipe, "_lsp_enter_phase"):
        delattr(pipe, "_lsp_enter_phase")
    for attr in ("vae", "audio_vae"):
        mod = getattr(pipe, attr, None)
        if mod is not None and hasattr(mod, "_lsp_ensure_onloaded"):
            delattr(mod, "_lsp_ensure_onloaded")


def offload_stranded_h3(pipe) -> None:
    """Return stranded stager blocks, group-offload hooks, and VAEs to CPU and empty CUDA cache."""
    if pipe is None:
        return
    seen_groups = set()
    candidates = []
    components = getattr(pipe, "components", None)
    if isinstance(components, dict):
        candidates.extend(components.values())
    for attr in ("transformer", "transformer_ref", "text_encoder"):
        mod = getattr(pipe, attr, None)
        if mod is not None:
            candidates.append(mod)
    seen_mods = set()
    for root in candidates:
        if not isinstance(root, torch.nn.Module) or id(root) in seen_mods:
            continue
        seen_mods.add(id(root))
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

    enter_phase = getattr(pipe, "_lsp_enter_phase", None)
    if callable(enter_phase):
        enter_phase("text_encoder")
    else:
        stager = getattr(pipe, "_lsp_stager", None)
        if stager is not None and callable(getattr(stager, "offload", None)):
            stager.offload(backward=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def detach_h3_offload(pipe) -> None:
    """Remove all LSP offload hooks, Diffusers offload hooks, and stager reference cycles."""
    if pipe is None:
        return
    try:
        offload_stranded_h3(pipe)
    except Exception:
        _LOGGER.debug(
            "failed to offload stranded H3 components during detach", exc_info=True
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

    for attr in ("transformer", "transformer_ref", "text_encoder"):
        mod = getattr(pipe, attr, None)
        if mod is None:
            continue
        for handle in getattr(mod, "_lsp_offload_handles", ()):
            handle.remove()
        if hasattr(mod, "_lsp_offload_handles"):
            delattr(mod, "_lsp_offload_handles")
        if isinstance(mod, torch.nn.Module):
            try:
                from diffusers.hooks.group_offloading import _GROUP_OFFLOADING
            except ImportError:
                _GROUP_OFFLOADING = None
            if _GROUP_OFFLOADING is not None:
                for sub in mod.modules():
                    registry = getattr(sub, "_diffusers_hook", None)
                    if registry is not None and hasattr(registry, "remove_hook"):
                        registry.remove_hook(_GROUP_OFFLOADING, recurse=False)

    manager = getattr(pipe, "_components_manager", None)
    if manager is not None and callable(
        getattr(manager, "disable_auto_cpu_offload", None)
    ):
        manager.disable_auto_cpu_offload()


def _park_vae_during_dit(
    pipe,
    transformer,
    *,
    device="cuda",
    offload_device="cpu",
    stager=None,
):
    """Install a unified, lock-guarded 4-phase GPU coordinator on pipe.

    Phases (``pipe._lsp_enter_phase(phase, *, backward=False)``):
    - ``"text_encoder"``: park ``vae`` + ``audio_vae``, yield all staged blocks, ``empty_cache()``
    - ``"dit"``: park ``vae`` + ``audio_vae``, ``empty_cache()``, onload staged resident blocks
    - ``"video_vae"``: park ``audio_vae``, yield all staged blocks, ``empty_cache()``, onload ``vae``
    - ``"audio_vae"``: park ``vae``, yield all staged blocks, ``empty_cache()``, onload ``audio_vae``
    """
    _detach_phase_coordinator(pipe)

    vae = getattr(pipe, "vae", None)
    audio_vae = getattr(pipe, "audio_vae", None)
    text_encoder = getattr(pipe, "text_encoder", None)
    has_vae = isinstance(vae, torch.nn.Module)
    has_audio_vae = isinstance(audio_vae, torch.nn.Module)
    has_text_encoder = isinstance(text_encoder, torch.nn.Module)
    if not (has_vae or has_audio_vae or has_text_encoder or stager is not None):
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
            mod.to(offload)
            return True
        return False

    def _onload_module(mod) -> bool:
        if not isinstance(mod, torch.nn.Module):
            return False
        current = _vae_device(mod)
        if current is None or not _same_device(current, onload):
            mod.to(onload)
            return True
        return False

    def enter_phase(phase: str, *, backward: bool = False):
        if phase not in _VALID_PHASES:
            raise ValueError(f"unsupported GPU phase {phase!r}")
        with phase_lock:
            if phase == "dit":
                freed = False
                if _park_module(vae):
                    freed = True
                if _park_module(audio_vae):
                    freed = True
                if freed:
                    _empty_cuda_cache(onload)
                if stager is not None:
                    stager.onload()
                return transformer
            if phase == "video_vae":
                freed = False
                if _park_module(audio_vae):
                    freed = True
                if stager is not None and stager.offload(backward=True):
                    freed = True
                if freed:
                    _empty_cuda_cache(onload)
                _onload_module(vae)
                return vae
            if phase == "audio_vae":
                freed = False
                if _park_module(vae):
                    freed = True
                if stager is not None and stager.offload(backward=True):
                    freed = True
                if freed:
                    _empty_cuda_cache(onload)
                _onload_module(audio_vae)
                return audio_vae
            # phase == "text_encoder"
            freed = False
            if _park_module(vae):
                freed = True
            if _park_module(audio_vae):
                freed = True
            if stager is not None and stager.offload(backward=True):
                freed = True
            if freed:
                _empty_cuda_cache(onload)
            return text_encoder

    pipe._lsp_enter_phase = enter_phase
    pipe._lsp_stager = stager

    if has_vae:

        def ensure_onloaded(backward: bool = False):
            return enter_phase("video_vae", backward=backward)

        vae._lsp_ensure_onloaded = ensure_onloaded

    if has_audio_vae:

        def ensure_audio_onloaded(backward: bool = False):
            return enter_phase("audio_vae", backward=backward)

        audio_vae._lsp_ensure_onloaded = ensure_audio_onloaded

    def _enter_dit(_module, _args):
        enter_phase("dit")

    def _enter_text_encoder(_module, _args):
        enter_phase("text_encoder")

    def _onload_vae(module, args):
        enter_phase("video_vae", backward=torch.is_grad_enabled())
        actual = _module_device(module)
        if (
            actual is not None
            and args
            and isinstance(args[0], torch.Tensor)
            and not _same_device(args[0].device, actual)
        ):
            return (args[0].to(actual), *args[1:])
        return None

    def _onload_audio_vae(module, args):
        enter_phase("audio_vae", backward=torch.is_grad_enabled())
        actual = _module_device(module)
        if (
            actual is not None
            and args
            and isinstance(args[0], torch.Tensor)
            and not _same_device(args[0].device, actual)
        ):
            return (args[0].to(actual), *args[1:])
        return None

    handles = []
    if isinstance(transformer, torch.nn.Module):
        handles.append(transformer.register_forward_pre_hook(_enter_dit, prepend=True))
    if has_text_encoder:
        handles.append(
            text_encoder.register_forward_pre_hook(_enter_text_encoder, prepend=True)
        )

    # Hook VAE entry submodules (not bound instance methods) so shallow copy(vae)
    # in refine._checkpoint_h3 still binds local._decode_clip and triggers onload.
    if has_vae:
        hooked = set()
        targets = [vae]
        for attr in ("encoder", "quant_conv", "post_quant_conv", "decoder"):
            sub = getattr(vae, attr, None)
            if isinstance(sub, torch.nn.Module):
                targets.append(sub)
        for target in targets:
            if id(target) in hooked:
                continue
            hooked.add(id(target))
            handles.append(target.register_forward_pre_hook(_onload_vae, prepend=True))

    if has_audio_vae:
        hooked_audio = set()
        audio_targets = [audio_vae]
        for attr in ("encoder", "dec_in_proj", "decoder"):
            sub = getattr(audio_vae, attr, None)
            if isinstance(sub, torch.nn.Module):
                audio_targets.append(sub)
        for target in audio_targets:
            if id(target) in hooked_audio:
                continue
            hooked_audio.add(id(target))
            handles.append(
                target.register_forward_pre_hook(_onload_audio_vae, prepend=True)
            )

    pipe._lsp_offload_handles = tuple(handles)
    return pipe._lsp_offload_handles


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
    """Apply VRAM-budgeted hybrid residency and on-demand VAE offloading."""
    from diffusers.hooks import apply_group_offloading
    from diffusers.hooks.group_offloading import (
        _get_group_onload_device,
        _is_group_offload_enabled,
    )
    from torchao.quantization import Int8Tensor

    for module in (transformer, text_encoder):
        module.eval().requires_grad_(False)
        if not any(isinstance(p, Int8Tensor) for p in module.parameters()):
            raise RuntimeError(f"INT8 weights missing from {type(module).__name__}")
    pipe.update_components(**{name: transformer}, text_encoder=text_encoder)

    onload_device = _normalize_device(device)
    offload_device = torch.device("cpu")
    reserve_bytes = resolve_vram_reserve_bytes(reserve_gib)
    total_bytes = _device_total_bytes(onload_device)
    plan = plan_resident_blocks(
        transformer, total_bytes=total_bytes, reserve_bytes=reserve_bytes
    )

    vae = getattr(pipe, "vae", None)
    vae_bytes = (
        module_bytes(vae)
        if isinstance(vae, torch.nn.Module)
        and not _same_device(onload_device, offload_device)
        else 0
    )
    stager = _apply_transformer_offload(
        transformer,
        plan,
        onload_device=onload_device,
        offload_device=offload_device,
        vae_bytes=vae_bytes,
    )
    _park_vae_during_dit(
        pipe,
        transformer,
        device=onload_device,
        offload_device=offload_device,
        stager=stager,
    )

    # Pin only the active group. Pinning both complete stacks duplicates host storage.
    # The full Qwen forward also uses lm_head, outside encoder.model.
    if not (
        _is_group_offload_enabled(text_encoder)
        and _same_device(_get_group_onload_device(text_encoder), onload_device)
    ):
        apply_group_offloading(
            text_encoder,
            offload_type="leaf_level",
            onload_device=onload_device,
            offload_device=offload_device,
            low_cpu_mem_usage=True,
        )

    transformer._lsp_offload_plan = dict(plan)
    pipe._lsp_offload_plan = dict(plan)
    pipe._lsp_int8_offload = True
    return pipe
