import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import options_node


def _load():
    tree = ast.parse((ROOT / "extender.py").read_text(encoding="utf-8"))
    names = {
        "_parse_clips_json",
        "_segment_context_mismatch",
        "_apply_clip_context_windows",
    }
    ns = {
        "json": json,
        "MAX_CLIPS": 12,
        "DEFAULT_DURATION": 10.0,
        "DEFAULT_SEED_MAX": 2**53 - 1,
        "_default_clip": lambda index=0: {"id": f"clip_{index + 1}"},
        "_normalize_color_adjustment": lambda value=None: {},
        "_normalize_clip_loras": lambda value, legacy=None: [],
        "_normalize_local_refs": lambda value=None: {},
        "_normalize_ref_descriptor": lambda value: None,
        "_normalize_fl2va_guides": lambda value, legacy_frame=None, legacy_idx=0: [],
        "_normalize_generation_mode": lambda value: (
            "fl2va" if str(value) == "fl2va" else "ref2va"
        ),
        "normalize_protection_source": lambda raw, index, first_id=None: None,
        "normalize_options": options_node.normalize_options,
        "options_signature": options_node.options_signature,
    }
    body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    exec(compile(ast.Module(body=body, type_ignores=[]), "extender.py", "exec"), ns)
    return (
        ns["_parse_clips_json"],
        ns["_segment_context_mismatch"],
        ns["_apply_clip_context_windows"],
    )


parse_clips, context_mismatch, apply_context = _load()


class FakeContextWindowsNode:
    calls = []

    @staticmethod
    def execute(model, **kwargs):
        FakeContextWindowsNode.calls.append(kwargs)
        return ("patched", model)


class ParseClipTests(unittest.TestCase):
    def test_context_windows_defaults_off(self):
        clips = parse_clips(json.dumps([{"prompt": "a"}]))
        self.assertFalse(clips[0]["context_windows"])

    def test_context_windows_true_round_trips(self):
        clips = parse_clips(json.dumps([{"prompt": "a", "context_windows": True}]))
        self.assertTrue(clips[0]["context_windows"])


class ContextMismatchTests(unittest.TestCase):
    def test_clip_one_is_ignored(self):
        self.assertFalse(
            context_mismatch({"context_windows": True}, 0, {"context_windows": False}, None)
        )

    def test_missing_descriptor_is_not_a_mismatch(self):
        self.assertFalse(context_mismatch(None, 1, {"context_windows": True}, None))

    def test_disabled_on_both_sides_is_not_a_mismatch(self):
        self.assertFalse(
            context_mismatch({}, 1, {"context_windows": False}, None)
        )

    def test_enabling_is_a_mismatch(self):
        self.assertTrue(
            context_mismatch({}, 1, {"context_windows": True}, options_node.CONTEXT_WINDOW_DEFAULTS)
        )

    def test_same_settings_are_not_a_mismatch(self):
        signature = options_node.options_signature(options_node.CONTEXT_WINDOW_DEFAULTS)
        self.assertFalse(
            context_mismatch(
                {"context_windows": True, "context_signature": signature},
                1,
                {"context_windows": True},
                options_node.CONTEXT_WINDOW_DEFAULTS,
            )
        )

    def test_changed_settings_are_a_mismatch(self):
        signature = options_node.options_signature(options_node.CONTEXT_WINDOW_DEFAULTS)
        changed = dict(options_node.CONTEXT_WINDOW_DEFAULTS, context_overlap=22)
        self.assertTrue(
            context_mismatch(
                {"context_windows": True, "context_signature": signature},
                1,
                {"context_windows": True},
                changed,
            )
        )


class ApplyContextWindowsTests(unittest.TestCase):
    def setUp(self):
        import types

        FakeContextWindowsNode.calls = []
        module = types.ModuleType("comfy_extras.nodes_context_windows")
        module.MiniMaxH3ContextWindowsNode = FakeContextWindowsNode
        self._modules = sys.modules
        sys.modules["comfy_extras"] = types.ModuleType("comfy_extras")
        sys.modules["comfy_extras.nodes_context_windows"] = module

    def tearDown(self):
        sys.modules.pop("comfy_extras.nodes_context_windows", None)
        sys.modules.pop("comfy_extras", None)

    def test_disabled_clip_keeps_the_same_model(self):
        model = object()
        self.assertIs(apply_context(model, {"context_windows": False}, None), model)
        self.assertEqual(FakeContextWindowsNode.calls, [])

    def test_enabled_clip_returns_the_patched_model(self):
        model = object()
        patched = apply_context(
            model, {"context_windows": True}, options_node.CONTEXT_WINDOW_DEFAULTS
        )
        self.assertEqual(patched, "patched")
        call = FakeContextWindowsNode.calls[-1]
        self.assertEqual(call["context_length"], 124)
        self.assertEqual(call["context_overlap"], 39)
        self.assertEqual(call["fuse_method"], "pyramid")
        self.assertTrue(call["freenoise"])
        self.assertFalse(call["split_conds_to_windows"])
        self.assertEqual(call["sequential_steps"], 0)
        self.assertEqual(call["carry_frames"], 5)


if __name__ == "__main__":
    unittest.main()
