"""A hue-only seam must be corrected even when the luma mean already matches."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMFY = ROOT.parent.parent


def _load_modules():
    if str(COMFY) not in sys.path:
        sys.path.insert(0, str(COMFY))
    package = types.ModuleType("h3_seam_test")
    package.__path__ = [str(ROOT)]
    sys.modules[package.__name__] = package
    for name in ("motion_context_ram", "motion_context_disk"):
        spec = importlib.util.spec_from_file_location(
            f"{package.__name__}.{name}", ROOT / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules["h3_seam_test.motion_context_disk"]


try:
    import torch

    d = _load_modules()
    HAVE_STACK = True
except Exception:  # pragma: no cover - torch or ComfyUI is absent
    HAVE_STACK = False


def _clip(frames, rgb):
    out = torch.empty(frames, 16, 16, 3, dtype=torch.float32)
    for index, value in enumerate(rgb):
        out[..., index] = value
    return out


def _mean_rgb(clip):
    return clip[..., :3].reshape(-1, 3).mean(0)


def _luma(rgb):
    return float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


@unittest.skipUnless(HAVE_STACK, "torch and ComfyUI are required")
class SeamChromaTest(unittest.TestCase):
    def test_hue_jump_is_corrected_while_luma_is_kept(self):
        # The measured clip 1 -> clip 2 seam: R and B drop, G rises, and the
        # luma mean barely moves, which is why the luma-only pass skipped it.
        previous = _clip(4, (0.80, 0.58, 0.45))
        current = _clip(8, (0.77, 0.60, 0.43))
        ref = _mean_rgb(previous)
        before = _mean_rgb(current)

        out = d._correct_current_segment(previous, current.clone())
        after = _mean_rgb(out)

        self.assertLess(
            float((after - before).abs().max()), float((ref - before).abs().max())
        )
        self.assertLess(float((after - ref).abs().max()), 0.02)
        self.assertAlmostEqual(_luma(after), _luma(before), delta=0.01)

    def test_matching_seam_is_left_untouched(self):
        previous = _clip(4, (0.80, 0.58, 0.45))
        current = _clip(8, (0.80, 0.58, 0.45))
        out = d._correct_current_segment(previous, current)
        self.assertIs(out, current)

    def test_gains_keep_luma_and_stay_bounded(self):
        ref = torch.tensor([0.80, 0.58, 0.45])
        src = torch.tensor([0.10, 0.90, 0.20])
        gains = d._seam_chroma_gains(ref, src)
        self.assertIsNotNone(gains)
        self.assertAlmostEqual(_luma(gains), 1.0, delta=0.01)
        self.assertLessEqual(float(gains.max()), 1.06)
        self.assertGreaterEqual(float(gains.min()), 0.94)
        self.assertIsNone(d._seam_chroma_gains(ref, ref + 0.002))


if __name__ == "__main__":
    unittest.main()
