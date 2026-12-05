"""Optional CodecOPSD sparse-attention path for REF2VA renders.

The Extender reimplements ``MiniMaxH3ReferenceToVideo`` and samples directly.
This bridge grafts CodecOPSD onto that pipeline instead of calling the
CodecOPSD node: the node would rebuild every reference and drop the
Extender's audio tags.

Nothing here imports ComfyUI at module level, so CPU-only tests can load it.
The node and the adapter are resolved only when RENDER is ``OPSD``.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Any

LOG = logging.getLogger(__name__)

NORMAL = "normal"
OPSD = "opsd"

NODE_ID = "CodecOPSDH3Reference"
ADAPTER = "h3/codecopsd_minimax_h3_ref2va.safetensors"
ADAPTER_FILENAME = "codecopsd_minimax_h3_ref2va.safetensors"
ADAPTER_STRENGTH = 1.0
VIDEO_DROP = 0.70
CACHE_SUFFIX = "_opsd"

# Must match ComfyUI-H3-CodecOPSD/packing.py.
MASK = "codecopsd_visual_keep"
TEXT = "codecopsd_text_keep"
VISUAL_KINDS = frozenset({"image", "video", "video_audio"})

QWEN_KEY = "qwen3vl_32b.transformer"

MISSING_NODE = (
    "MiniMax H3 Extender: REF2VA render path 'OPSD' is selected, but the "
    "CodecOPSD custom node is not loaded. Install ComfyUI-H3-CodecOPSD "
    "(https://github.com/DrakenZA/ComfyUI-H3-CodecOPSD), restart ComfyUI, "
    "or set RENDER: NORMAL."
)


def normalize_ref2va_render(raw: Any) -> str:
    """Return the two supported render paths for the hidden widget."""
    return OPSD if str(raw or "").strip().lower() == OPSD else NORMAL


def _node_mapping(nodes_module) -> dict:
    if isinstance(nodes_module, dict):
        return nodes_module
    return getattr(nodes_module, "NODE_CLASS_MAPPINGS", None) or {}


def load_module(nodes_module=None, sys_modules=None):
    """Return the CodecOPSD node module, or raise an actionable error."""
    if nodes_module is None:
        try:
            import nodes as nodes_module  # type: ignore
        except ImportError as exc:  # pragma: no cover - ComfyUI always has it
            raise RuntimeError(MISSING_NODE) from exc
    node_class = _node_mapping(nodes_module).get(NODE_ID)
    if node_class is None:
        raise RuntimeError(MISSING_NODE)
    module_name = getattr(node_class, "__module__", "")
    modules = sys_modules if sys_modules is not None else sys.modules
    module = modules.get(module_name)
    if module is None:
        raise RuntimeError(MISSING_NODE)
    return module


def _expected_location(name: str, folder_paths_module) -> str:
    try:
        roots = list(folder_paths_module.get_folder_paths("loras") or [])
    except Exception:  # pragma: no cover - defensive
        roots = []
    if not roots:
        return name
    return os.path.join(str(roots[0]), *name.split("/"))


def missing_adapter_message(name: str, folder_paths_module) -> str:
    expected = _expected_location(name, folder_paths_module)
    return (
        "MiniMax H3 Extender: REF2VA render path 'OPSD' is selected, but its "
        f"CodecOPSD adapter is not available. Expected file: {expected}\n"
        f"Put {ADAPTER_FILENAME} in that folder, or set RENDER: NORMAL."
    )


def adapter_path(name: str = ADAPTER, folder_paths_module=None) -> str:
    """Resolve the adapter through ComfyUI's loras folders."""
    if folder_paths_module is None:
        import folder_paths as folder_paths_module  # type: ignore
    found = folder_paths_module.get_full_path("loras", name)
    if not found:
        raise RuntimeError(missing_adapter_message(name, folder_paths_module))
    return found


def tag_ref_blocks(ref_blocks, masks, text=None) -> list:
    """Attach one keep mask per visual reference, and the pruned text rows."""
    blocks = list(ref_blocks or [])
    visual_count = sum(
        1
        for block in blocks
        if isinstance(block, dict) and block.get("kind") in VISUAL_KINDS
    )
    masks = list(masks or [])
    if visual_count != len(masks):
        raise ValueError(
            "MiniMax H3 Extender: CodecOPSD needs exactly one mask per visual "
            f"reference, got {len(masks)} masks for {visual_count} references."
        )
    if not visual_count:
        return blocks
    pending = iter(masks)
    tagged = []
    for block in blocks:
        if isinstance(block, dict) and block.get("kind") in VISUAL_KINDS:
            tagged_block = {**block, MASK: next(pending)}
            if text is not None:
                tagged_block[TEXT] = text
            tagged.append(tagged_block)
        else:
            tagged.append(block)
    return tagged


@dataclass
class RefBundle:
    """Prepared references that share one gaze encoder and its masks."""

    encoder: Any
    ref_items: list
    ref_blocks: list
    picture_slots: list
    video_slots: list
    masks: list = field(default_factory=list)


class OpsdSession:
    """Per-run state: one adapter patch, one text record, many ref bundles."""

    def __init__(self, module, adapter: str, adapter_path: str = ""):
        self.module = module
        # CodecOPSD resolves the adapter through folder_paths, which needs the
        # short name (``h3/...safetensors``), never a full path.
        self.adapter = adapter
        self.adapter_path = adapter_path
        self._patched_source = None
        self._patched_model = None
        self._text_record: list = []

    def new_encoder(self, vae):
        return self.module.ReferenceEncoder(
            vae, VIDEO_DROP, True, pictures="prune"
        )

    def prepare_refs(self, vae, prepare) -> RefBundle:
        """Run a reference preparation against a fresh gaze encoder.

        A fresh encoder keeps each bundle's mask order stable, even when
        another clip prepared references for a different frame count.
        """
        encoder = self.new_encoder(vae)
        items, blocks, picture_slots, video_slots = prepare(encoder)
        return RefBundle(
            encoder=encoder,
            ref_items=list(items or []),
            ref_blocks=list(blocks or []),
            picture_slots=list(picture_slots or []),
            video_slots=list(video_slots or []),
            masks=list(encoder.masks),
        )

    def patch(self, model):
        """Patch the sampler model once per run (the adapter is 2.5 GB)."""
        if self._patched_model is not None and self._patched_source is model:
            return self._patched_model
        patched = self.module.patch_model(model, self.adapter, ADAPTER_STRENGTH)
        self._patched_source = model
        self._patched_model = patched
        LOG.info(
            "CodecOPSD: model patched with %s", self.adapter_path or self.adapter
        )
        return patched

    def prepare_clip(self, clip, bundle: RefBundle):
        """Clone the CLIP and prune its text tokens down to the kept visuals."""
        cloned = clip.clone()
        qwen = cloned.patcher.get_model_object(QWEN_KEY)
        forward = cloned.patcher.get_model_object(f"{QWEN_KEY}.forward")
        cloned.patcher.add_object_patch(
            f"{QWEN_KEY}.forward",
            self.module.qwen_pruning_forward(
                qwen, forward, bundle.encoder.blocks, self._text_record
            ),
        )
        return cloned

    def tag(self, cond, ref_blocks, bundle: RefBundle):
        """Attach the bundle's masks and the pruned text rows to the cond."""
        text = self._text_record[0] if self._text_record else None
        if text is not None:
            for tensor, _meta in cond:
                if int(text.sum()) != int(tensor.shape[1]):
                    raise ValueError(
                        "MiniMax H3 Extender: CodecOPSD text pruning does not "
                        f"match the conditioning width ({int(text.sum())} kept "
                        f"text rows vs {int(tensor.shape[1])} tokens)."
                    )
        return tag_ref_blocks(ref_blocks, bundle.masks, text)


def session_for_render(raw, nodes_module=None, folder_paths_module=None):
    """Return ``None`` for the normal path, or a ready OPSD session.

    Both failures happen before any clip is sampled.
    """
    if normalize_ref2va_render(raw) != OPSD:
        return None
    module = load_module(nodes_module=nodes_module)
    adapter = adapter_path(folder_paths_module=folder_paths_module)
    return OpsdSession(module, ADAPTER, adapter)
