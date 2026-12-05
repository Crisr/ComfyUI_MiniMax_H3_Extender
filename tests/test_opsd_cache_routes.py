"""Contract tests: every REF2VA cache route must honor the OPSD render path.

The render toggle stores clips under a different cache owner (`*_opsd`).
A cache route that reads the normal owner cannot see those clips, which
surfaced as "Invalid clip index." when validating clip 3 with OPSD active.
"""

from pathlib import Path
import ast
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "motion_context_disk.py"
INDEPENDENT = ROOT / "ref2va_independent.py"
FRONTEND = ROOT / "web" / "extender.js"
LIVE_PREVIEW = ROOT / "web" / "live_preview.js"


def _owner_id_calls(tree):
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if name == "_extender_cache_owner_id":
            calls.append(node)
    return calls


class BackendRenderWiringTests(unittest.TestCase):
    def test_every_cache_owner_lookup_passes_render(self):
        tree = ast.parse(BACKEND.read_text(encoding="utf-8"))
        calls = _owner_id_calls(tree)
        self.assertGreaterEqual(len(calls), 8)
        for call in calls:
            has_render = len(call.args) >= 4 or any(
                kw.arg == "render" for kw in call.keywords
            )
            self.assertTrue(
                has_render,
                f"cache owner lookup at line {call.lineno} ignores render",
            )

    def test_drop_cached_ids_accepts_render(self):
        tree = ast.parse(INDEPENDENT.read_text(encoding="utf-8"))
        func = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "drop_cached_ids"
        )
        arg_names = [arg.arg for arg in func.args.args]
        self.assertIn("render", arg_names)

    def test_drop_cached_ids_uses_opsd_owner(self):
        source = INDEPENDENT.read_text(encoding="utf-8")
        start = source.index("def drop_cached_ids(")
        end = source.index("\ndef ", start + 1)
        block = source[start:end]
        self.assertIn("_opsd", block)


class FrontendRenderWiringTests(unittest.TestCase):
    ROUTES = (
        "/h3_extender/local_ref_invalidate",
        "/h3_extender/discard_computed",
        "/h3_extender/bootstrap_ref2va_motion_cache",
        "/h3_extender/color_editor_info",
        "/h3_extender/color_adjust",
    )

    def _sent_render_near(self, text, route):
        anchor = text.find(f'api.apiURL("{route}')
        if anchor < 0:
            anchor = text.find(f'"{route}?')
        if anchor < 0:
            anchor = text.index(route)
        window = text[max(0, anchor - 1200) : anchor + 900]
        return re.search(r"\brender\b", window)

    def test_extender_cache_bodies_send_render(self):
        text = FRONTEND.read_text(encoding="utf-8")
        for route in self.ROUTES:
            self.assertIn(route, text, f"{route} missing from extender.js")
            self.assertTrue(
                self._sent_render_near(text, route),
                f"{route} does not send the render path",
            )

    def test_live_preview_sends_render(self):
        text = LIVE_PREVIEW.read_text(encoding="utf-8")
        self.assertIn("upstreamRef2vaRender", text)
        for route in ("/h3_extender/restored_preview", "/h3_extender/save_preview"):
            self.assertTrue(
                self._sent_render_near(text, route),
                f"{route} does not send the render path",
            )


if __name__ == "__main__":
    unittest.main()
