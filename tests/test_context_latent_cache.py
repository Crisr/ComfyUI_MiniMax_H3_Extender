"""The base 1x latent stored with each clip must feed the next clip's context."""

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMFY = ROOT.parent.parent


def _load_modules():
    """Load the node package without running its ComfyUI node registration."""
    if str(COMFY) not in sys.path:
        sys.path.insert(0, str(COMFY))
    package = types.ModuleType("h3_ctx_test")
    package.__path__ = [str(ROOT)]
    sys.modules[package.__name__] = package
    for name in ("motion_context_ram", "motion_context_disk"):
        spec = importlib.util.spec_from_file_location(
            f"{package.__name__}.{name}", ROOT / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules["h3_ctx_test.motion_context_disk"], sys.modules["h3_ctx_test.motion_context_ram"]


try:
    import torch
    from comfy.nested_tensor import NestedTensor

    d, ram = _load_modules()
    _streams_from_latent = ram._streams_from_latent
    MiniMaxH3MotionContextRAM = ram.MiniMaxH3MotionContextRAM
    HAVE_STACK = True
except Exception:  # pragma: no cover - torch or ComfyUI is absent
    HAVE_STACK = False


@unittest.skipUnless(HAVE_STACK, "torch and ComfyUI are required")
class ContextLatentCacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="h3ctx_"))
        self.data_path = self.tmp / "chain.h3cache"
        d._new_data_file(self.data_path)
        self.audio = torch.randn(1, 32, 178, 4)
        self.base = {"samples": NestedTensor((torch.randn(1, 24, 107, 30, 54), self.audio))}
        self.refined = {
            "samples": NestedTensor((torch.randn(1, 24, 107, 60, 108), self.audio.clone()))
        }
        self.geometry = d._geometry(*_streams_from_latent(self.refined, "s"))

    def write_manifest(self, segments):
        path = self.tmp / "chain.json"
        d._write_json_atomic(
            path,
            {
                "version": d.CACHE_VERSION,
                "segments": segments,
                "geometry": self.geometry,
                "final_frame_count": 0,
                "fps": 24.0,
            },
        )
        return d._make_handle(self.data_path, path, {"segments": segments}, "full_batch")

    def append(self, latent, index, trim=0, context=None, manifest=None):
        manifest = manifest or {"version": d.CACHE_VERSION, "segments": [], "geometry": self.geometry}
        return d._append_segment(
            self.data_path, latent, index, trim, False, manifest, context_latent=context
        )[0]

    def test_base_latent_is_stored_byte_identical(self):
        desc = self.append(self.refined, 0, context=self.base)
        self.assertIn("context", desc)
        proxy = d._LazyDiskLatent(self.data_path, desc, part="context")
        video, audio = _streams_from_latent(proxy, "context")
        self.assertEqual(tuple(video.shape), (1, 24, 107, 30, 54))
        self.assertTrue(torch.equal(video.float(), self.base["samples"].tensors[0]))
        self.assertTrue(torch.equal(audio.float(), self.audio))

    def test_segment_end_covers_the_context_bytes(self):
        desc = self.append(self.refined, 0, context=self.base)
        self.assertEqual(int(desc["segment_end"]), self.data_path.stat().st_size)

    def test_no_context_key_without_a_base_latent(self):
        desc = self.append(self.refined, 0)
        self.assertNotIn("context", desc)
        handle = self.write_manifest([desc])
        self.assertIsNone(d.last_context_proxy(handle))

    def test_last_context_proxy_ignores_old_caches(self):
        desc = self.append(self.refined, 0, context=self.base)
        old = {k: v for k, v in desc.items() if k != "context"}
        self.assertIsNone(d.last_context_proxy(self.write_manifest([old])))
        self.assertIsNotNone(d.last_context_proxy(self.write_manifest([desc])))

    def test_stored_context_passes_the_tail_phase_check(self):
        desc = self.append(self.refined, 0, context=self.base)
        proxy = d._LazyDiskLatent(self.data_path, desc, part="context")
        target = {
            "samples": NestedTensor((torch.randn(1, 24, 142, 30, 54), self.audio.clone()))
        }
        masked, trim = MiniMaxH3MotionContextRAM().apply_masked(target, proxy, "22", 0)
        self.assertEqual(trim, 22)
        self.assertGreater(masked.video_steps, 0)

    def test_latent_payload_end_covers_the_context_bytes(self):
        desc = self.append(self.refined, 0, context=self.base)
        end = int(d._latent_payload_end(desc))
        self.assertEqual(end, int(desc["segment_end"]))
        self.assertEqual(
            end,
            int(desc["context"]["audio"]["offset"])
            + int(desc["context"]["audio"]["nbytes"]),
        )

    def test_render_blob_never_truncates_the_context(self):
        # Regression: the decoded-blob writer truncated at the end of the
        # refined audio, which sits exactly where the base context starts.
        desc = self.append(self.refined, 0, context=self.base)
        manifest = {
            "version": d.CACHE_VERSION,
            "segments": [desc],
            "geometry": self.geometry,
            "final_frame_count": 362,
            "fps": 24.0,
        }
        manifest_path = self.tmp / "chain.json"
        d._write_json_atomic(manifest_path, manifest)
        # A stale end from the old build, recorded before the context existed.
        desc["latent_end"] = int(desc["audio"]["offset"]) + int(desc["audio"]["nbytes"])
        blob = self.tmp / "segment.mp4"
        blob.write_bytes(b"\x00\x00\x00\x18ftypmp42" * 4096)

        d._cache_candidate_render(
            self.data_path, manifest_path, manifest, 0, rendered_mp4=blob
        )

        handle = d._make_handle(
            self.data_path,
            manifest_path,
            d._load_manifest_from_paths(self.data_path, manifest_path),
            "full_batch",
        )
        proxy = d.last_context_proxy(handle)
        self.assertIsNotNone(proxy)
        video, audio = _streams_from_latent(proxy, "context")
        self.assertTrue(torch.equal(video.float(), self.base["samples"].tensors[0]))
        self.assertTrue(torch.equal(audio.float(), self.audio))

    def test_corrupt_context_is_ignored(self):
        desc = self.append(self.refined, 0, context=self.base)
        spec = desc["context"]["video"]
        # Overwrite the stored context with +inf, as an mp4 blob did.
        with open(self.data_path, "r+b") as f:
            f.seek(int(spec["offset"]))
            f.write(b"\x00\x00\x80\x7f" * (int(spec["nbytes"]) // 4))
        self.assertIsNone(d.last_context_proxy(self.write_manifest([desc])))

    def test_truncated_context_is_ignored(self):
        desc = self.append(self.refined, 0, context=self.base)
        with open(self.data_path, "r+b") as f:
            f.truncate(int(desc["context"]["audio"]["offset"]) + 16)
        self.assertIsNone(d.last_context_proxy(self.write_manifest([desc])))


if __name__ == "__main__":
    unittest.main()
