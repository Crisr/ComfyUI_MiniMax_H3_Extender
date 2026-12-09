"""STEPPEREFINE: 2x Steppe latent upscale for the MiniMax-H3 Extender.

The refine pass usually samples H3 again at a larger latent size. This mode
replaces that second sampling pass with one Steppe generative upscale pass:
the video latent doubles, the first-pass audio stays byte-identical, and the
existing Final Decode node decodes the result with the MiniMax-H3 video VAE.

Steppe lives in the sibling ComfyUI-Steppe pack. This module only holds the
settings, the cache payload and a thin wrapper around the pack's own
``run_upscale`` so both nodes always use the same loader and tiling planner.
"""

from __future__ import annotations

import logging
import sys
import time

_LOG = logging.getLogger(__name__)

DEFAULT_MODEL = "4step"
MODEL_FILES = {
    "4step": "steppe_h3_video_259M_4step.safetensors",
    "base": "steppe_h3_video_259M_base.safetensors",
}
MODEL_LABELS = {
    "4step": "4step (distilled)",
    "base": "base (30 steps)",
}
MAX_DISTILLED_STEPS = 4
MAX_BASE_STEPS = 200
MAX_GUIDANCE = 30.0
# Steppe spatial upscaling is exactly 2x per pass; STEPPEREFINE always runs one.
SCALE = 2.0

_ALIASES = {
    "4step": "4step",
    "4-step": "4step",
    "4_step": "4step",
    "distilled": "4step",
    "base": "base",
}

_MODELS = {}
_LOADED_NODES = None


def normalize_model(value):
    """Return a known Steppe model key; None or "" means the default."""
    if value is None or str(value).strip() == "":
        return DEFAULT_MODEL
    key = str(value).strip().lower()
    resolved = _ALIASES.get(key)
    if resolved is None:
        choices = " or ".join(sorted(MODEL_FILES))
        raise ValueError(
            f"MiniMax H3 Extender: unknown Steppe model {value!r}. Choose {choices}."
        )
    return resolved


def settings_payload(model, steps, guidance, hff):
    """Validated, JSON-safe STEPPEREFINE settings; also the cache signature."""
    choice = normalize_model(model)
    try:
        step_count = int(steps)
    except (TypeError, ValueError):
        step_count = 0
    step_count = max(0, step_count)
    limit = MAX_DISTILLED_STEPS if choice == "4step" else MAX_BASE_STEPS
    if step_count > limit:
        raise ValueError(
            f"MiniMax H3 Extender: Steppe model '{choice}' supports 0 "
            f"(model default) to {limit} steps, got {step_count}."
        )
    try:
        guidance_value = float(guidance)
    except (TypeError, ValueError):
        guidance_value = 1.0
    guidance_value = max(1.0, min(MAX_GUIDANCE, guidance_value))
    try:
        hff_value = float(hff)
    except (TypeError, ValueError):
        hff_value = -1.0
    hff_value = max(-1.0, min(1.0, hff_value))
    return {
        "model": choice,
        "steps": step_count,
        "guidance": guidance_value,
        "hff": hff_value,
    }


def _pack_directory():
    from pathlib import Path

    return Path(__file__).resolve().parents[1] / "ComfyUI-Steppe"


def _steppe_nodes():
    """Return the loaded ComfyUI-Steppe nodes module.

    ComfyUI loads the pack as a package, so the module is already in
    ``sys.modules`` and this reuses the single pack instance. A direct import of
    the sibling folder covers a node load order that skipped it.
    """
    global _LOADED_NODES
    if _LOADED_NODES is not None:
        return _LOADED_NODES

    for name, module in list(sys.modules.items()):
        if module is None or not name.endswith("nodes"):
            continue
        if not hasattr(module, "resolve_model_path") or not hasattr(module, "SteppeModel"):
            continue
        if "Steppe" not in str(getattr(module, "__file__", "") or ""):
            continue
        _LOADED_NODES = module
        return module

    from pathlib import Path
    import importlib.util

    pack_dir = _pack_directory()
    init_path = pack_dir / "__init__.py"
    if not init_path.is_file():
        raise RuntimeError(
            "MiniMax H3 Extender: STEPPEREFINE needs the ComfyUI-Steppe node pack. "
            "Install it with: git clone https://github.com/TensorForger/ComfyUI-Steppe "
            f"\"{Path(__file__).resolve().parents[1] / 'ComfyUI-Steppe'}\" and restart ComfyUI."
        )
    package_name = "h3_extender_steppe_pack"
    spec = importlib.util.spec_from_file_location(
        package_name, init_path, submodule_search_locations=[str(pack_dir)]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    try:
        spec.loader.exec_module(package)
    except Exception:
        sys.modules.pop(package_name, None)
        raise
    _LOADED_NODES = sys.modules[f"{package_name}.nodes"]
    return _LOADED_NODES


def _load_model(model_key):
    """Load one Steppe upscaler once and keep it cached for later clips."""
    cached = _MODELS.get(model_key)
    if cached is not None:
        return cached
    nodes = _steppe_nodes()
    import comfy.model_management as model_management

    # resolve_model_path downloads a released file from Hugging Face on first
    # use, exactly like the Steppe loader node.
    path = nodes.resolve_model_path(MODEL_FILES[model_key])
    upscaler = nodes.load_upscaler_file(path, nodes.resolve_dtype("auto"))
    holder = nodes.SteppeModel(upscaler)
    if hasattr(upscaler.model, "tiling"):
        upscaler.model.tiling = "auto"
        upscaler.model.free_memory = model_management.get_free_memory
    _MODELS[model_key] = holder
    return holder


def _run_steppe_pass(nodes, holder, video, settings, model_key):
    """Run one Steppe pass and log a console step counter.

    This mirrors the pack's ``run_upscale`` because that helper hides its
    ``on_pass`` hook. Steppe calls the hook once per network evaluation, so
    each line is one real step of the sampler.
    """
    import comfy.model_management as model_management
    import comfy.utils

    upscaler = holder.upscaler
    nodes.check_latent(upscaler, video)
    settings = upscaler.resolve_settings(settings)
    label = MODEL_LABELS[model_key]
    frames = int(video.shape[2]) if video.ndim == 5 else 1
    windows = nodes.temporal_windows(
        frames, settings, isinstance(upscaler.model, nodes.H3VideoUpscalerTransformer)
    )
    total = (
        int(video.shape[0])
        * len(windows)
        * nodes.count_model_passes(upscaler.model, settings)
    )
    started = time.perf_counter()
    nodes.load_to_gpu(holder.patcher, nodes.estimate_memory(upscaler, tuple(video.shape), settings))
    device = holder.patcher.load_device
    load_seconds = time.perf_counter() - started
    _LOG.info(
        "Steppe %s: %s steps, %d window(s), %d step(s) total",
        label,
        "default" if settings.steps is None else int(settings.steps),
        len(windows),
        int(total),
    )
    progress_bar = comfy.utils.ProgressBar(int(total))
    done = 0

    def on_pass():
        nonlocal done
        model_management.throw_exception_if_processing_interrupted()
        done += 1
        _LOG.info("Steppe %s: step %d/%d", label, done, int(total))
        progress_bar.update(1)

    upscaled = upscaler.upscale(video, settings, device, on_pass)
    elapsed = time.perf_counter() - started
    steps_done = max(1, int(total))
    _LOG.info(
        "Steppe %s: upscale done in %.1f s (%d step(s), %.2f s/step; model load %.1f s)",
        label,
        elapsed,
        steps_done,
        elapsed / steps_done,
        load_seconds,
    )
    return upscaled.to(model_management.intermediate_device())


def upscale_for_steppe_refine(sampled, steppe, progress=None):
    """Double the H3 video latent with Steppe and keep the first-pass audio.

    ``steppe`` is the cache payload from ``settings_payload``. Returns the new
    AV latent plus the final pixel width and height.
    """
    import comfy.nested_tensor

    from .latent_upscaler import VAE_DOWNSAMPLE
    from .motion_context_ram import _streams_from_latent

    settings = settings_payload(
        steppe.get("model", DEFAULT_MODEL),
        steppe.get("steps", 0),
        steppe.get("guidance", 1.0),
        steppe.get("hff", -1.0),
    )
    video, audio = _streams_from_latent(sampled, "samples")
    nodes = _steppe_nodes()
    holder = _load_model(settings["model"])
    upscale_settings = nodes.UpscaleSettings(
        spatial=True,
        temporal=False,
        hff=None if settings["hff"] < 0 else settings["hff"],
        guidance=settings["guidance"],
        steps=None if settings["steps"] <= 0 else settings["steps"],
    )
    if progress is not None:
        progress(f"Steppe {settings['model']} upscale")
    upscaled = _run_steppe_pass(nodes, holder, video, upscale_settings, settings["model"])
    out_height = int(upscaled.shape[-2]) * VAE_DOWNSAMPLE
    out_width = int(upscaled.shape[-1]) * VAE_DOWNSAMPLE
    audio = audio.to(device=upscaled.device)
    result = sampled.copy()
    result["samples"] = comfy.nested_tensor.NestedTensor((upscaled, audio))
    return result, out_width, out_height
