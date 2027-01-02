"""Guard the positional widget order of the Extender node.

ComfyUI restores a saved workflow's widget values by position. A widget that
lands in the middle of ``INPUT_TYPES["required"]`` therefore shifts every older
value onto the wrong name: a saved ``refine_upscaler`` value reached
``protection_noise_fade`` in the field. New widgets belong at the very end.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "extender.py"
NODE_CLASS = "MiniMaxH3Extender"

# The tail added since v3.2.0 and the widget it must follow.
LAST_LEGACY_WIDGET = "refine_upscaler"
APPENDED_WIDGETS = (
    "protection_noise_fade",
    "protection_audio_feather",
    "protection_late_lock_slots",
    "ref2va_render",
    "steppe_model",
    "steppe_steps",
    "steppe_guidance",
    "steppe_hff",
    "clip_cache",
    "liteca",
)


def required_widget_order(source: str) -> list[str]:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == NODE_CLASS:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "INPUT_TYPES":
                    return _required_keys(item)
    raise AssertionError(f"{NODE_CLASS}.INPUT_TYPES was not found")


def extend_clip_is_required(source: str) -> bool:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == NODE_CLASS:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "extend":
                    args = item.args.args
                    offset = len(args) - len(item.args.defaults)
                    for index, arg in enumerate(args):
                        if arg.arg == "clip":
                            return index < offset
    raise AssertionError(f"{NODE_CLASS}.extend was not found")


def _required_keys(function: ast.FunctionDef) -> list[str]:
    assignments = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assignments[target.id] = node.value
    for node in ast.walk(function):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value == "required":
                if isinstance(value, ast.Name):
                    value = assignments.get(value.id)
                if not isinstance(value, ast.Dict):
                    raise AssertionError("required is not a dict literal")
                keys = []
                for entry in value.keys:
                    if not isinstance(entry, ast.Constant):
                        raise AssertionError("required holds a non-literal key")
                    keys.append(str(entry.value))
                return keys
    raise AssertionError("INPUT_TYPES does not return a required dict")


class WidgetOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.order = required_widget_order(SOURCE.read_text(encoding="utf-8"))

    def test_appended_widgets_are_the_last_ones(self):
        tail = self.order[-(len(APPENDED_WIDGETS) + 1):]
        self.assertEqual(tail, [LAST_LEGACY_WIDGET, *APPENDED_WIDGETS])

    def test_no_widget_repeats(self):
        self.assertEqual(len(self.order), len(set(self.order)))

    def test_widget_order_covers_every_protection_setting(self):
        for name in APPENDED_WIDGETS:
            self.assertIn(name, self.order)
            self.assertGreater(
                self.order.index(name),
                self.order.index(LAST_LEGACY_WIDGET),
                f"{name} must stay behind {LAST_LEGACY_WIDGET}",
            )

    def test_clip_socket_is_required_for_extend(self):
        self.assertIn("clip", self.order)
        self.assertTrue(extend_clip_is_required(SOURCE.read_text(encoding="utf-8")))

    def test_steppe_refine_replaces_the_dense_refine_slot(self):
        self.assertNotIn("dense_refine_enabled", self.order)
        self.assertIn("steppe_refine_enabled", self.order)
        # The rename must stay in the old DENSEREFINE position, ahead of the
        # reserved slots, so saved DENSEREFINE values land on the new switch.
        self.assertLess(
            self.order.index("steppe_refine_enabled"),
            self.order.index("reserved_float"),
        )


if __name__ == "__main__":
    unittest.main()
