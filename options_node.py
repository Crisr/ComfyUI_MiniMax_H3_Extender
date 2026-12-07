"""Optional Extender settings supplied through the ``h3_options`` socket.

The node mirrors the Kijai / core ``MiniMax H3 Context Windows`` controls. The
Extender only applies them to clips whose per-clip Context Windows checkbox is
on; with nothing connected, or with no clip checked, sampling is unchanged.
"""

from __future__ import annotations

import json

H3_OPTIONS_TYPE = "H3_EXTENDER_OPTIONS"
H3_OPTIONS_VERSION = 1

FUSE_METHODS = ("pyramid", "relative", "flat", "overlap-linear")

CONTEXT_WINDOW_DEFAULTS = {
    "context_length": 124,
    "context_overlap": 39,
    "fuse_method": "pyramid",
    "freenoise": True,
    "split_conds_to_windows": False,
    "sequential_steps": 0,
    "carry_frames": 5,
}

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _as_bool(value, default):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value or "").strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    return bool(default)


def _as_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def normalize_options(raw=None):
    """Return a complete, clamped option dict.

    ``raw`` may be the dict produced by this node, a bare dict of values, or
    ``None``. Missing values fall back to the Kijai context-window defaults.
    """
    if isinstance(raw, dict) and isinstance(raw.get("context_windows"), dict):
        raw = raw["context_windows"]
    values = raw if isinstance(raw, dict) else {}

    length = max(22, _as_int(values.get("context_length"), CONTEXT_WINDOW_DEFAULTS["context_length"]))
    overlap = max(5, _as_int(values.get("context_overlap"), CONTEXT_WINDOW_DEFAULTS["context_overlap"]))
    overlap = min(overlap, length - 5)

    fuse = str(values.get("fuse_method", CONTEXT_WINDOW_DEFAULTS["fuse_method"]) or "").strip().lower()
    if fuse not in FUSE_METHODS:
        fuse = CONTEXT_WINDOW_DEFAULTS["fuse_method"]

    return {
        "context_length": length,
        "context_overlap": overlap,
        "fuse_method": fuse,
        "freenoise": _as_bool(values.get("freenoise"), CONTEXT_WINDOW_DEFAULTS["freenoise"]),
        "split_conds_to_windows": _as_bool(
            values.get("split_conds_to_windows"),
            CONTEXT_WINDOW_DEFAULTS["split_conds_to_windows"],
        ),
        "sequential_steps": min(
            10000,
            max(0, _as_int(values.get("sequential_steps"), CONTEXT_WINDOW_DEFAULTS["sequential_steps"])),
        ),
        "carry_frames": max(
            5, _as_int(values.get("carry_frames"), CONTEXT_WINDOW_DEFAULTS["carry_frames"])
        ),
    }


def context_options_from_socket(raw):
    """Normalize a connected ``h3_options`` value, or return ``None``."""
    if raw is None or raw == "":
        return None
    return normalize_options(raw)


def options_signature(raw):
    """Stable cache signature for the context-window options."""
    return json.dumps(normalize_options(raw), sort_keys=True, separators=(",", ":"))


class MiniMaxH3ExtenderOptions:
    """Settings block for the MiniMax H3 Extender optional socket."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "context_length": (
                    "INT",
                    {
                        "default": CONTEXT_WINDOW_DEFAULTS["context_length"],
                        "min": 22,
                        "step": 17,
                        "tooltip": "Kijai Context Windows: latent length per window (17n+5).",
                    },
                ),
                "context_overlap": (
                    "INT",
                    {
                        "default": CONTEXT_WINDOW_DEFAULTS["context_overlap"],
                        "min": 5,
                        "step": 17,
                        "tooltip": "Kijai Context Windows: latent frames shared between windows (17n+5).",
                    },
                ),
                "fuse_method": (
                    list(FUSE_METHODS),
                    {
                        "default": CONTEXT_WINDOW_DEFAULTS["fuse_method"],
                        "tooltip": "Kijai Context Windows: how overlapping windows are blended.",
                    },
                ),
                "freenoise": (
                    "BOOLEAN",
                    {
                        "default": CONTEXT_WINDOW_DEFAULTS["freenoise"],
                        "tooltip": "Kijai Context Windows: reshuffle noise between windows.",
                    },
                ),
                "split_conds_to_windows": (
                    "BOOLEAN",
                    {
                        "default": CONTEXT_WINDOW_DEFAULTS["split_conds_to_windows"],
                        "tooltip": "Kijai Context Windows: split conditioning per window.",
                    },
                ),
                "sequential_steps": (
                    "INT",
                    {
                        "default": CONTEXT_WINDOW_DEFAULTS["sequential_steps"],
                        "min": 0,
                        "max": 10000,
                        "tooltip": "Kijai Context Windows: sequential window steps (0 = disabled).",
                    },
                ),
                "carry_frames": (
                    "INT",
                    {
                        "default": CONTEXT_WINDOW_DEFAULTS["carry_frames"],
                        "min": 5,
                        "step": 17,
                        "tooltip": "Kijai Context Windows: latent frames carried into the next window.",
                    },
                ),
            },
        }

    RETURN_TYPES = (H3_OPTIONS_TYPE,)
    RETURN_NAMES = ("h3_options",)
    FUNCTION = "pack"
    CATEGORY = "MiniMax H3"
    OUTPUT_NODE = False

    def pack(
        self,
        context_length,
        context_overlap,
        fuse_method,
        freenoise,
        split_conds_to_windows,
        sequential_steps,
        carry_frames,
    ):
        return ({
            "type": H3_OPTIONS_TYPE,
            "version": H3_OPTIONS_VERSION,
            "source": "MiniMax H3 Extender Options",
            "context_windows": normalize_options(
                {
                    "context_length": context_length,
                    "context_overlap": context_overlap,
                    "fuse_method": fuse_method,
                    "freenoise": freenoise,
                    "split_conds_to_windows": split_conds_to_windows,
                    "sequential_steps": sequential_steps,
                    "carry_frames": carry_frames,
                }
            ),
        },)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3ExtenderOptions": MiniMaxH3ExtenderOptions,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3ExtenderOptions": "H3 Extender Options",
}
