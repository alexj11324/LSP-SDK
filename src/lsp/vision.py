"""Box-prompted foreground probabilities and relative inverse depth for RGB clips."""

import gc
import logging
import sys
import threading
from contextlib import closing, contextmanager, nullcontext

import numpy as np
import torch
from PIL import Image

_LOGGER = logging.getLogger(__name__)

SAM2 = "facebook/sam2.1-hiera-tiny"
SAM2_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
DEPTH = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"

_SAM2_VIDEO_CACHE = threading.local()

_SAM2_POS_EMBED_CLASSES = (
    (
        "transformers.models.sam2_video.modeling_sam2_video",
        "Sam2VideoPositionEmbeddingSine",
    ),
    ("transformers.models.sam2.modeling_sam2", "Sam2SinePositionEmbedding"),
)


def _try_clear_cache_attr(obj) -> None:
    if obj is None or isinstance(obj, type):
        return
    try:
        clear = getattr(obj, "cache_clear", None)
        if callable(clear):
            clear()
    except (TypeError, RuntimeError):
        _LOGGER.debug(
            "skipped non-zero-arg or failing cache_clear on %r", obj, exc_info=True
        )


def _clear_callable_cache(fn, *, _seen: set[int] | None = None) -> None:
    """Clear direct, __wrapped__, or closure-wrapped lru_cache state (e.g. transformers' compile_compatible_method_lru_cache)."""
    if fn is None or isinstance(fn, type):
        return
    seen = set() if _seen is None else _seen
    cur = fn
    while cur is not None and not isinstance(cur, type) and id(cur) not in seen:
        seen.add(id(cur))
        _try_clear_cache_attr(cur)
        for cell in getattr(cur, "__closure__", None) or ():
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if value is None or isinstance(value, type):
                continue
            _try_clear_cache_attr(value)
            wrapped_val = getattr(value, "__wrapped__", None)
            if wrapped_val is not None and id(wrapped_val) not in seen:
                _clear_callable_cache(wrapped_val, _seen=seen)
        cur = getattr(cur, "__wrapped__", None)


def _clear_class_caches(cls, seen_types: set) -> None:
    for base in cls.__mro__:
        if base in seen_types or base in (object, torch.nn.Module):
            continue
        seen_types.add(base)
        for attr in base.__dict__.values():
            fn = (
                attr.__func__ if isinstance(attr, (staticmethod, classmethod)) else attr
            )
            if isinstance(fn, type) or not callable(fn):
                continue
            _clear_callable_cache(fn)


def _clear_model_caches(model=None) -> None:
    """Clear SAM2/vision positional-embedding and submodule caches across sessions."""
    seen_types: set = set()
    if model is not None:
        modules = (
            model.modules() if callable(getattr(model, "modules", None)) else (model,)
        )
        for module in modules:
            mod_dict = getattr(module, "__dict__", None)
            cache = mod_dict.get("cache") if isinstance(mod_dict, dict) else None
            if cache is not None and not isinstance(cache, (torch.nn.Module, type)):
                try:
                    if type(cache) is dict:
                        cache.clear()
                    else:
                        clear_all = getattr(cache, "clear_all", None)
                        if callable(clear_all):
                            clear_all()
                except (TypeError, RuntimeError):
                    _LOGGER.debug(
                        "skipped clearing module cache attribute on %s",
                        type(module).__name__,
                        exc_info=True,
                    )
            _clear_class_caches(type(module), seen_types)
    for mod_name, cls_name in _SAM2_POS_EMBED_CLASSES:
        mod = sys.modules.get(mod_name)
        cls = getattr(mod, cls_name, None) if mod is not None else None
        if isinstance(cls, type):
            _clear_class_caches(cls, seen_types)


def _release_model(model=None):
    """Clear cached embeddings, move a temporary vision model to CPU, and empty CUDA cache."""
    try:
        _clear_model_caches(model)
    except Exception:
        _LOGGER.debug("failed to clear temporary vision model caches", exc_info=True)
    if model is not None and callable(getattr(model, "to", None)):
        try:
            model.to("cpu")
        except Exception:
            _LOGGER.debug("failed to move temporary vision model to CPU", exc_info=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def _sam2_video_scope(device):
    """Lazily share one Sam2VideoModel load across tracks and tear it down on exit."""
    stack = getattr(_SAM2_VIDEO_CACHE, "stack", None)
    if stack is None:
        stack = []
        _SAM2_VIDEO_CACHE.stack = stack
    dev = torch.device(device)
    # Reuse an enclosing scope for the same device instead of loading a second model.
    if stack and stack[-1]["device"] == dev:
        yield
        return
    slot = {"device": dev, "processor": None, "model": None}
    stack.append(slot)
    try:
        yield
    finally:
        stack.pop()
        model = slot["model"]
        slot["model"] = None
        slot["processor"] = None
        if model is not None:
            _release_model(model)
            del model


# Adapted from chenelex5-gif/whitebox-latent-space-programming,
# run_r1_h3_v2v_3d_recamera.py, stage 1C (MIT, see whitebox.LICENSE).
def _smooth(seq, alpha):
    """Three-frame median with replicated edges, then bidirectional EMA."""
    if len(seq) >= 3:
        padded = np.concatenate([seq[:1], seq, seq[-1:]], axis=0)
        seq = np.median([padded[:-2], padded[1:-1], padded[2:]], axis=0)
    fwd = np.empty_like(seq, dtype=np.float32)
    bwd = np.empty_like(seq, dtype=np.float32)
    fwd[0] = seq[0]
    for i in range(1, len(seq)):
        fwd[i] = alpha * seq[i] + (1.0 - alpha) * fwd[i - 1]
    bwd[-1] = seq[-1]
    for i in range(len(seq) - 2, -1, -1):
        bwd[i] = alpha * seq[i] + (1.0 - alpha) * bwd[i + 1]
    return 0.5 * (fwd + bwd)


def _relative_disparity(raw, foreground):
    bounds = np.array(
        [np.quantile(d[m < 0.5], [0.02, 0.98]) for d, m in zip(raw, foreground)],
        dtype=np.float32,
    )
    low, high = _smooth(bounds, 0.40).T[:, :, None, None]
    normalized = (raw - low) / np.maximum(high - low, 1e-6)
    return _smooth(normalized.clip(0, 1), 0.52).clip(0, 1)


def _track_masks(frames, box, device):
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    stack = getattr(_SAM2_VIDEO_CACHE, "stack", None)
    dev = torch.device(device)
    slot = stack[-1] if stack and stack[-1]["device"] == dev else None
    owned = slot is None
    processor = None
    model = None
    session = None
    outputs = None
    try:
        if slot is not None and slot["model"] is not None:
            processor = slot["processor"]
            model = slot["model"]
        else:
            processor = Sam2VideoProcessor.from_pretrained(SAM2, revision=SAM2_REVISION)
            model = (
                Sam2VideoModel.from_pretrained(
                    SAM2, revision=SAM2_REVISION, use_safetensors=True
                )
                .to(device)
                .eval()
            )
            if slot is not None:
                slot["processor"] = processor
                slot["model"] = model
        _clear_model_caches(model)
        session = processor.init_video_session(
            video=np.ascontiguousarray(frames),
            inference_device=device,
            processing_device="cpu",
            video_storage_device="cpu",
        )
        processor.add_inputs_to_inference_session(
            session, frame_idx=0, obj_ids=1, input_boxes=[[box.tolist()]]
        )
        outputs = model.propagate_in_video_iterator(session, start_frame_idx=0)
        for i, output in enumerate(outputs):
            if output.frame_idx != i:
                raise ValueError(f"missing SAM2 tracking result at frame {i}")
            yield processor.post_process_masks(
                [output.pred_masks], [frames.shape[1:3]], binarize=False
            )[0]
    finally:
        if session is not None and callable(
            getattr(session, "reset_inference_session", None)
        ):
            try:
                session.reset_inference_session()
            except Exception:
                _LOGGER.debug("failed to reset SAM2 inference session", exc_info=True)
        outputs = None
        session = None
        if owned:
            m = model
            model = None
            processor = None
            _release_model(m)
            del m
        else:
            try:
                _clear_model_caches(model)
            except Exception:
                _LOGGER.debug("failed to clear shared SAM2 model caches", exc_info=True)
            model = None
            processor = None


def _prompt_masks(frames, boxes, device):
    from transformers import Sam2Model, Sam2Processor

    processor = None
    model = None
    try:
        processor = Sam2Processor.from_pretrained(SAM2, revision=SAM2_REVISION)
        model = (
            Sam2Model.from_pretrained(
                SAM2, revision=SAM2_REVISION, use_safetensors=True
            )
            .to(device)
            .eval()
        )
        _clear_model_caches(model)
        for frame, box in zip(frames, boxes):
            inputs = processor(
                images=Image.fromarray(frame),
                input_boxes=[[box.tolist()]],
                return_tensors="pt",
            )
            sizes = inputs.pop("original_sizes")
            outputs = model(**inputs.to(device), multimask_output=False)
            yield processor.post_process_masks(
                outputs.pred_masks, sizes, binarize=False
            )[0]
    finally:
        m = model
        model = None
        processor = None
        _release_model(m)
        del m


def _segment(frames, boxes, device, *, merge_into=None, group_start=0):
    predict = _track_masks if boxes.ndim == 1 else _prompt_masks
    masks = merge_into
    if masks is None:
        masks = np.empty(frames.shape[:3], dtype=np.float32)
    stream = predict(frames, boxes, device)
    ctx = closing(stream) if hasattr(stream, "close") else nullcontext(stream)
    with ctx as predictions:
        for i, logits in zip(range(len(frames)), predictions, strict=True):
            mask = logits[0, 0].float().cpu()
            if mask.shape != masks.shape[1:] or not torch.isfinite(mask).all():
                raise ValueError(f"invalid SAM2 logits at frame {i}")
            probability = mask.sigmoid().numpy()
            if merge_into is None:
                if not (probability.min() < 0.5 <= probability.max()):
                    raise ValueError(
                        f"SAM2 needs visible foreground and background at frame {i}"
                    )
                masks[i] = probability
            elif probability.max() >= 0.5:
                np.maximum(masks[i], probability, out=masks[i])
            elif i == 0:
                raise ValueError(
                    f"SAM2 could not identify the part at frame {group_start}"
                )
    return masks


def _disparity(frames, device):
    from transformers import DepthAnythingForDepthEstimation, DPTImageProcessor

    processor = None
    model = None
    try:
        processor = DPTImageProcessor.from_pretrained(DEPTH, revision=DEPTH_REVISION)
        model = (
            DepthAnythingForDepthEstimation.from_pretrained(
                DEPTH, revision=DEPTH_REVISION, use_safetensors=True
            )
            .to(device)
            .eval()
        )
        raw = np.empty(frames.shape[:3], dtype=np.float32)
        for i, frame in enumerate(frames):
            inputs = processor(images=Image.fromarray(frame), return_tensors="pt")
            outputs = model(**inputs.to(device))
            depth = (
                processor.post_process_depth_estimation(
                    outputs, target_sizes=[raw.shape[1:]]
                )[0]["predicted_depth"]
                .float()
                .cpu()
                .numpy()
            )
            if depth.shape != raw.shape[1:] or not np.isfinite(depth).all():
                raise ValueError(f"invalid Depth Anything disparity at frame {i}")
            raw[i] = depth
        return raw
    finally:
        m = model
        model = None
        processor = None
        _release_model(m)
        del m


def _checked_boxes(boxes, size, count=None):
    boxes = np.asarray(boxes)
    if (
        (boxes.shape != (4,) and (count is None or boxes.shape != (count, 4)))
        or boxes.dtype.kind not in "iuf"
        or not np.isfinite(boxes).all()
        or (boxes[..., :2] < 0).any()
        or (boxes[..., 2:] > size).any()
        or (boxes[..., :2] >= boxes[..., 2:]).any()
    ):
        raise ValueError("expected an in-bounds pixel xyxy box or one per frame")
    return boxes


def _checked_frames(frames):
    frames = np.asarray(frames)
    if (
        frames.ndim != 4
        or frames.dtype != np.uint8
        or frames.shape[-1] != 3
        or not len(frames)
        or min(frames.shape[1:3]) < 2
    ):
        raise ValueError("expected nonempty, equally sized uint8 RGB frames")
    return frames


def _checked_tracks(frames, boxes):
    count, height, width, _ = frames.shape
    tracks = []
    for start, *box in boxes:
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, np.integer))
            or not 0 <= start < count
        ):
            raise ValueError("expected a zero-based frame index within the clip")
        tracks.append((start, _checked_boxes(box, (width, height))))
    return tracks


@torch.inference_mode()
def track_group(frames, boxes, *, device="cuda"):
    """Union part tracks as float32 THW probabilities, zero while absent.

    Each (start_frame, left, top, right, bottom) uses a zero-based absolute
    frame and pixel coordinates. Each part must be visible at its own start.
    """
    frames = _checked_frames(frames)
    boxes = tuple(boxes)
    if not boxes:
        raise ValueError("expected at least one part")
    if np.isscalar(boxes[0]):
        boxes = (boxes,)
    tracks = _checked_tracks(frames, boxes)
    group = np.zeros(frames.shape[:3], dtype=np.float32)
    with _sam2_video_scope(device):
        for start, box in tracks:
            _segment(
                frames[start:], box, device, merge_into=group[start:], group_start=start
            )
    return group


def resolve_overlap(foreground, structure):
    """Keep confident foreground occlusions, drop weak duplicates inside a structure."""
    if foreground.shape != structure.shape or foreground.ndim != 3:
        raise ValueError("expected two aligned THW tracks")
    # Compare neighborhoods so a bright fragment of a stationary object cannot
    # be held in place by a weak, competing tracker on the moving subject.
    for i in range(0, len(foreground), 4):
        span = slice(i, i + 4)
        actor = torch.as_tensor(foreground[span])
        layer = torch.as_tensor(structure[span])
        margin = torch.nn.functional.avg_pool2d(
            layer - actor, 7, 1, 3, count_include_pad=False
        )
        actor.masked_fill_((margin > 0.12) & (layer > 0.35) & (actor < 0.95), 0)


@torch.inference_mode()
def analyze(frames, boxes, *, device="cuda", protect=()):
    """Analyze equal-sized RGB PIL frames or uint8 THWC with pixel xyxy prompts.

    A (4,) box tracks the subject from frame zero. (T, 4) boxes prompt each frame.
    Each (frame, left, top, right, bottom) in protect adds a track from that frame.
    Returns two float32 THW arrays in [0, 1]. Higher disparity means closer.
    Only disparity is smoothed, so masks follow fast-moving subjects.
    """
    frames = _checked_frames(frames)
    count, height, width, _ = frames.shape
    boxes = _checked_boxes(boxes, (width, height), count)
    tracks = _checked_tracks(frames, protect)
    with _sam2_video_scope(device):
        foreground = _segment(frames, boxes, device)
        for start, box in tracks:
            _segment(
                frames[start:],
                box,
                device,
                merge_into=foreground[start:],
                group_start=start,
            )
    if tracks and (foreground.min(axis=(1, 2)) >= 0.5).any():
        raise ValueError("SAM2 needs visible background to estimate relative depth")
    return foreground, _relative_disparity(_disparity(frames, device), foreground)
