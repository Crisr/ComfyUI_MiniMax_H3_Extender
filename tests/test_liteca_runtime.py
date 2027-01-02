"""CPU-only tests for the integrated LiteCa sampler feature cache."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import liteca  # noqa: E402
import liteca_runtime  # noqa: E402

EXTENDER = ROOT / "extender.py"
INDEPENDENT = ROOT / "ref2va_independent.py"


class LitecaRuntimeTests(unittest.TestCase):
    def test_vendored_engine_exports_balanced_speed(self):
        self.assertEqual(liteca.KEY, "liteca_cache")
        self.assertIn("balanced", liteca.SPEEDS)
        self.assertEqual(
            liteca_runtime.DEFAULT_SPEED,
            "balanced",
        )
        self.assertEqual(liteca.Settings(speed="balanced").speed, "balanced")

    def test_apply_uses_balanced_settings_and_returns_patched_model(self):
        model = object()
        patched = object()
        seen = {}

        def fake_apply(target, settings):
            seen["model"] = target
            seen["speed"] = settings.speed
            return patched, object(), settings

        with mock.patch.object(liteca_runtime, "apply_liteca", side_effect=fake_apply):
            result = liteca_runtime.apply_liteca_to_model(model)

        self.assertIs(result, patched)
        self.assertIs(seen["model"], model)
        self.assertEqual(seen["speed"], "balanced")

    def test_apply_wraps_engine_errors_in_extender_error(self):
        with mock.patch.object(
            liteca_runtime,
            "apply_liteca",
            side_effect=ValueError("unsupported model"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "MiniMax H3 Extender: LiteCa could not prepare the model: unsupported model",
            ):
                liteca_runtime.apply_liteca_to_model(object())

    def test_widgets_and_sampling_wiring(self):
        extender_source = EXTENDER.read_text(encoding="utf-8")
        independent_source = INDEPENDENT.read_text(encoding="utf-8")
        self.assertIn('"liteca": (', extender_source)
        self.assertNotIn("strata_ring", extender_source)
        self.assertNotIn("strata_ring", independent_source)
        self.assertIn("liteca=False", extender_source)
        self.assertIn("liteca=False", independent_source)
        self.assertIn("liteca=liteca", independent_source)
        self.assertGreaterEqual(extender_source.count("liteca=liteca"), 5)

        tree = ast.parse(extender_source)
        sample = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_sample_h3"
        )
        sample_source = ast.get_source_segment(extender_source, sample)
        self.assertIn("if liteca:", sample_source)
        self.assertLess(
            sample_source.index("model = _apply_liteca(model)"),
            sample_source.index("_BasicGuider(model)"),
        )


if __name__ == "__main__":
    unittest.main()
