"""CPU-only tests of the STEPPEREFINE settings, payloads and cache keys.

No ComfyUI, torch or Steppe install is required: the helpers under test are
pure, and the cache payload is pulled out of extender.py with ast.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_steppe_module():
    path = ROOT / "steppe_refine.py"
    spec = importlib.util.spec_from_file_location("h3_steppe_refine_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_payload_builder():
    tree = ast.parse((ROOT / "extender.py").read_text(encoding="utf-8"))
    body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_refine_settings_payload"
    ]

    class FakeTorch:
        @staticmethod
        def is_tensor(value):
            return False

    namespace = {"hashlib": hashlib, "torch": FakeTorch, "STEPPE_SCALE": steppe.SCALE}
    exec(compile(ast.Module(body=body, type_ignores=[]), "extender.py", "exec"), namespace)
    return namespace["_refine_settings_payload"]


steppe = _load_steppe_module()
payload_of = _load_payload_builder()


class ModelChoice(unittest.TestCase):
    def test_known_names_normalize(self):
        self.assertEqual(steppe.normalize_model("4step"), "4step")
        self.assertEqual(steppe.normalize_model(" 4STEP "), "4step")
        self.assertEqual(steppe.normalize_model("4-step"), "4step")
        self.assertEqual(steppe.normalize_model("distilled"), "4step")
        self.assertEqual(steppe.normalize_model("Base"), "base")
        self.assertEqual(steppe.normalize_model(None), steppe.DEFAULT_MODEL)

    def test_unknown_name_explains_the_choices(self):
        with self.assertRaises(ValueError) as caught:
            steppe.normalize_model("x4")
        message = str(caught.exception)
        self.assertIn("4step", message)
        self.assertIn("base", message)

    def test_every_choice_has_a_file(self):
        for choice in steppe.MODEL_FILES:
            self.assertTrue(steppe.MODEL_FILES[choice].endswith(".safetensors"))


class SettingsPayload(unittest.TestCase):
    def test_defaults_use_the_model_recommendation(self):
        payload = steppe.settings_payload("4step", 0, 1.0, -1.0)
        self.assertEqual(
            payload,
            {"model": "4step", "steps": 0, "guidance": 1.0, "hff": -1.0},
        )

    def test_distilled_accepts_one_to_four_steps(self):
        for steps in (1, 2, 3, 4):
            self.assertEqual(steppe.settings_payload("4step", steps, 1.0, -1.0)["steps"], steps)

    def test_distilled_rejects_more_than_four_steps(self):
        with self.assertRaises(ValueError) as caught:
            steppe.settings_payload("4step", 7, 1.0, -1.0)
        self.assertIn("4", str(caught.exception))

    def test_base_accepts_up_to_two_hundred_steps(self):
        self.assertEqual(steppe.settings_payload("base", 30, 1.0, -1.0)["steps"], 30)
        with self.assertRaises(ValueError):
            steppe.settings_payload("base", 201, 1.0, -1.0)

    def test_out_of_range_values_are_clamped_or_rejected(self):
        payload = steppe.settings_payload("4step", -3, 99.0, 3.0)
        self.assertEqual(payload["steps"], 0)
        self.assertEqual(payload["guidance"], steppe.MAX_GUIDANCE)
        self.assertEqual(payload["hff"], 1.0)

    def test_payload_is_stable_and_json_safe(self):
        first = steppe.settings_payload("base", 30, 2.5, 0.4)
        second = steppe.settings_payload("base", 30, 2.5, 0.4)
        self.assertEqual(first, second)
        self.assertEqual(set(first), {"model", "steps", "guidance", "hff"})


class CachePayload(unittest.TestCase):
    def test_refine_off_is_unchanged(self):
        self.assertEqual(payload_of(False, 1.5, 4, 0.3), {"enabled": False})

    def test_refine_payload_keeps_its_old_shape(self):
        payload = payload_of(True, 1.5, 4, 0.3)
        self.assertEqual(payload["enabled"], True)
        self.assertNotIn("mode", payload)
        self.assertNotIn("steppe", payload)

    def test_steppe_payload_ignores_the_refine_settings(self):
        one = payload_of(True, 1.1, 4, 0.3, steppe={"model": "4step", "steps": 0})
        two = payload_of(True, 1.9, 9, 0.9, steppe={"model": "4step", "steps": 0})
        self.assertEqual(one, two)
        self.assertEqual(one["mode"], "steppe")
        self.assertEqual(one["scale"], 2.0)

    def test_steppe_payload_tracks_the_steppe_settings(self):
        one = payload_of(True, 1.5, 4, 0.3, steppe={"model": "4step", "steps": 0})
        two = payload_of(True, 1.5, 4, 0.3, steppe={"model": "base", "steps": 0})
        self.assertNotEqual(one, two)


if __name__ == "__main__":
    unittest.main()
