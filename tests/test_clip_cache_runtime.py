"""CPU-only tests for the integrated MiniMax H3 CLIP conditioning cache."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import clip_cache_runtime as runtime  # noqa: E402
from clip_cache.proxy import CachedClipProxy  # noqa: E402


class FakePatcher:
    def __init__(self):
        self.cached_patcher_init = None
        self.patches = {}


class FakeEncoder:
    def __init__(self, hidden_dim=5120):
        self.patcher = FakePatcher()
        self.hidden_dim = hidden_dim
        self.tokenize_calls = []

    def tokenize(self, prompt, **kwargs):
        self.tokenize_calls.append((prompt, kwargs))
        return ("tokens", prompt, kwargs)

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.ones((1, 2, self.hidden_dim)), {"pooled_output": None}]]


class FakeClipHarness:
    def __init__(self, hidden_dim=5120):
        self.hidden_dim = hidden_dim
        self.loads = []
        self.unloads = []
        self.unload_error = None

    def load(self):
        encoder = FakeEncoder(hidden_dim=self.hidden_dim)
        self.loads.append(encoder)
        return encoder

    def unload(self, patcher):
        if self.unload_error is not None:
            raise self.unload_error
        self.unloads.append(patcher)


def make_proxy(cache_dir, harness, *, force_refresh=False, mtime_ns=10):
    return CachedClipProxy(
        harness.load,
        "encoder.safetensors",
        100,
        mtime_ns,
        str(cache_dir),
        force_refresh=force_refresh,
        unload_fn=harness.unload,
        encoder_abi_id="abi-test",
        clip_ctime_ns=20,
    )


def encode(proxy, prompt="a cat", **kwargs):
    tokens = proxy.tokenize(prompt, **kwargs)
    return proxy.encode_from_tokens_scheduled(tokens)


def make_socket_clip(path):
    clip = FakeEncoder()
    clip.patcher.cached_patcher_init = (
        "loader",
        ([str(path)], None, None, {}),
    )
    return clip


def abi_stub(state):
    module = types.ModuleType("clip_cache.encoder_abi")
    module.get_encoder_abi_id = lambda: (state["id"], state["available"])
    return module


class ProxyCacheTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.harness = FakeClipHarness()

    def tearDown(self):
        self._tmp.cleanup()

    def test_miss_then_hit_does_not_load_encoder(self):
        first = make_proxy(self.cache_dir, self.harness)
        cond = encode(first, "a cat", images=[torch.ones((2, 2))])
        self.assertEqual(len(self.harness.loads), 1)
        self.assertEqual(len(self.harness.unloads), 1)
        self.assertTrue(first.did_load_real_clip)
        self.assertFalse(first.last_hit)
        self.assertTrue(first.last_core_cache_written)
        self.assertIsNone(first.real_clip)

        second = make_proxy(self.cache_dir, self.harness)
        restored = encode(second, "a cat", images=[torch.ones((2, 2))])
        self.assertEqual(len(self.harness.loads), 1)
        self.assertFalse(second.did_load_real_clip)
        self.assertTrue(second.last_hit)
        self.assertIsNone(second.last_core_cache_written)
        self.assertTrue(torch.equal(cond[0][0], restored[0][0]))

    def test_prompt_image_tensor_and_encoder_stat_change_miss(self):
        encode(make_proxy(self.cache_dir, self.harness), "a cat", images=[torch.ones((2, 2))])
        self.assertEqual(len(self.harness.loads), 1)

        encode(make_proxy(self.cache_dir, self.harness), "a dog", images=[torch.ones((2, 2))])
        self.assertEqual(len(self.harness.loads), 2)

        encode(make_proxy(self.cache_dir, self.harness), "a cat", images=[torch.zeros((2, 2))])
        self.assertEqual(len(self.harness.loads), 3)

        encode(make_proxy(self.cache_dir, self.harness, mtime_ns=11), "a cat", images=[torch.ones((2, 2))])
        self.assertEqual(len(self.harness.loads), 4)

    def test_refresh_reencodes_and_overwrites(self):
        encode(make_proxy(self.cache_dir, self.harness), "a cat")
        refreshed = make_proxy(self.cache_dir, self.harness, force_refresh=True)
        encode(refreshed, "a cat")
        self.assertEqual(len(self.harness.loads), 2)
        self.assertFalse(refreshed.last_hit)
        self.assertTrue(refreshed.last_core_cache_written)

    def test_wrong_hidden_dim_fails_and_does_not_cache(self):
        bad = FakeClipHarness(hidden_dim=4096)
        proxy = make_proxy(self.cache_dir, bad)
        with self.assertRaises(RuntimeError) as caught:
            encode(proxy, "a cat")
        self.assertIn("hidden dim", str(caught.exception))
        self.assertEqual(len(bad.unloads), 1)
        self.assertEqual(list(self.cache_dir.glob("*.json")), [])

    def test_failed_unload_leaves_clip_for_close_retry(self):
        harness = FakeClipHarness()
        harness.unload_error = RuntimeError("busy")
        proxy = make_proxy(self.cache_dir, harness)
        with self.assertRaises(RuntimeError) as caught:
            encode(proxy, "a cat")
        self.assertIn("could not be unloaded", str(caught.exception))
        self.assertIsNotNone(proxy.real_clip)
        self.assertEqual(list(self.cache_dir.glob("*.json")), [])

        harness.unload_error = None
        self.assertTrue(proxy.close())
        self.assertIsNone(proxy.real_clip)
        self.assertEqual(len(harness.unloads), 1)

    def test_non_default_encode_flags_are_rejected(self):
        proxy = make_proxy(self.cache_dir, self.harness)
        tokens = proxy.tokenize("a cat")
        with self.assertRaises(RuntimeError):
            proxy.encode_from_tokens_scheduled(tokens, unprojected=True)


class OpsdBypassTests(unittest.TestCase):
    def test_real_clip_session_without_unload_keeps_socket_clip_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            harness = FakeClipHarness()
            proxy = make_proxy(Path(tmp), harness)
            proxy.unload_fn = None
            with proxy.real_clip_session() as first:
                self.assertIs(first, harness.loads[0])
            self.assertIs(proxy.real_clip, harness.loads[0])
            with proxy.real_clip_session() as second:
                self.assertIs(second, harness.loads[0])
            self.assertEqual(len(harness.loads), 1)
            self.assertEqual(len(harness.unloads), 0)

    def test_real_clip_session_bypasses_cache_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            harness = FakeClipHarness()
            proxy = make_proxy(cache_dir, harness)
            with proxy.real_clip_session() as first:
                self.assertIs(first, harness.loads[0])
            with proxy.real_clip_session() as second:
                self.assertIs(second, harness.loads[1])
            self.assertEqual(len(harness.loads), 2)
            self.assertEqual(len(harness.unloads), 2)
            self.assertIsNone(proxy.real_clip)
            self.assertIsNone(proxy.last_fingerprint)
            self.assertIsNone(proxy.last_hit)
            self.assertEqual(list(cache_dir.iterdir()), [])

    def test_real_clip_session_unload_failure_is_hard_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            harness = FakeClipHarness()
            harness.unload_error = RuntimeError("busy")
            proxy = make_proxy(Path(tmp), harness)
            with self.assertRaises(RuntimeError) as caught:
                with proxy.real_clip_session():
                    pass
            self.assertIn("could not be unloaded", str(caught.exception))
            self.assertIsNotNone(proxy.real_clip)

    def test_real_clip_session_preserves_body_error_and_unloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            harness = FakeClipHarness()
            proxy = make_proxy(Path(tmp), harness)
            with self.assertRaises(ValueError):
                with proxy.real_clip_session():
                    raise ValueError("body failed")
            self.assertEqual(len(harness.unloads), 1)
            self.assertIsNone(proxy.real_clip)


class RuntimeRuleTests(unittest.TestCase):
    def test_clip_identity_changes_reset_generated_cache(self):
        identity = {"mode": "encoder", "encoder_abi_id": "abi-1", "files": [{"name": "a"}]}
        self.assertFalse(runtime.clip_identity_changed({}, identity))
        self.assertFalse(runtime.clip_identity_changed({"clip_identity": {}}, identity))
        self.assertFalse(runtime.clip_identity_changed({"clip_identity": dict(identity)}, identity))
        changed = {"mode": "encoder", "encoder_abi_id": "abi-1", "files": [{"name": "b"}]}
        self.assertTrue(runtime.clip_identity_changed({"clip_identity": dict(identity)}, changed))
        self.assertFalse(runtime.clip_identity_changed({"clip_identity": dict(identity)}, None))

    def test_legacy_socket_identity_migrates_without_reset(self):
        identity = {
            "mode": "encoder",
            "encoder_abi_id": "abi-1",
            "files": [{
                "name": "encoder.safetensors",
                "file_size": 100,
                "mtime_ns": 200,
                "ctime_ns": 300,
            }],
            "layer_idx": None,
        }
        for legacy in ({"mode": "socket"}, {}, {"mode": "unknown"}):
            self.assertFalse(
                runtime.clip_identity_changed({"clip_identity": legacy}, identity),
                legacy,
            )

    def test_legacy_clip_cache_identity_compares_recorded_fields(self):
        legacy = {
            "mode": "clip_cache",
            "clip_name": "encoder.safetensors",
            "file_size": 100,
            "mtime_ns": 200,
            "ctime_ns": 300,
            "encoder_abi_id": "abi-1",
        }
        identity = {
            "mode": "encoder",
            "encoder_abi_id": "abi-1",
            "files": [{
                "name": "encoder.safetensors",
                "file_size": 100,
                "mtime_ns": 200,
                "ctime_ns": 300,
            }],
            "layer_idx": None,
        }
        self.assertFalse(runtime.clip_identity_changed({"clip_identity": dict(legacy)}, identity))
        for key, value in (
            ("file_size", 101),
            ("mtime_ns", 201),
            ("ctime_ns", 301),
            ("encoder_abi_id", "abi-2"),
        ):
            changed = dict(legacy)
            changed[key] = value
            self.assertTrue(
                runtime.clip_identity_changed({"clip_identity": changed}, identity),
                key,
            )
        minimal = {"mode": "clip_cache", "clip_name": "encoder.safetensors"}
        self.assertFalse(runtime.clip_identity_changed({"clip_identity": minimal}, identity))

    def test_clip_socket_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                runtime.build_clip_runtime(None, False, cache_dir=tmp)
            with self.assertRaises(ValueError):
                runtime.build_clip_runtime(None, True, cache_dir=tmp)

    def test_unidentifiable_clip_disables_cache_with_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            warnings = []
            log = types.SimpleNamespace(warning=lambda message, *args: warnings.append(message % args if args else message))
            clip = FakeEncoder()
            result = runtime.build_clip_runtime(clip, True, cache_dir=tmp, logger=log)
            self.assertIs(result.clip, clip)
            self.assertFalse(result.uses_cache)
            self.assertEqual(result.identity, {"mode": "socket"})
            self.assertEqual(len(warnings), 1)
            self.assertIn("cannot be identified", warnings[0])

    def test_toggle_off_uses_socket_clip_with_same_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            encoder_file = Path(tmp) / "encoder.safetensors"
            encoder_file.write_bytes(b"encoder bytes")
            cache_dir = Path(tmp) / "cache"
            clip = make_socket_clip(encoder_file)
            with mock.patch.dict(
                sys.modules,
                {"clip_cache.encoder_abi": abi_stub({"id": "abi-1", "available": True})},
            ):
                off = runtime.build_clip_runtime(clip, False, cache_dir=cache_dir)
                self.assertFalse(cache_dir.exists(), "toggle off must not create cache files")
                on = runtime.build_clip_runtime(clip, True, cache_dir=cache_dir)
            self.assertIs(off.clip, clip)
            self.assertFalse(off.uses_cache)
            self.assertTrue(on.uses_cache)
            self.assertEqual(off.identity, on.identity)
            self.assertEqual(off.identity["mode"], "encoder")
            self.assertEqual(off.identity["encoder_abi_id"], "abi-1")
            self.assertEqual(len(off.identity["files"]), 1)
            file_info = off.identity["files"][0]
            self.assertEqual(file_info["name"], "encoder.safetensors")
            self.assertEqual(file_info["file_size"], len(b"encoder bytes"))
            self.assertEqual(len(file_info["path_id"]), 16)

    def test_encoder_name_is_relative_to_text_encoder_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "models" / "text_encoders"
            encoder_file = root / "sub" / "encoder.safetensors"
            encoder_file.parent.mkdir(parents=True)
            encoder_file.write_bytes(b"encoder bytes")
            clip = make_socket_clip(encoder_file)
            folder_stub = types.ModuleType("folder_paths")
            folder_stub.get_folder_paths = lambda kind: [str(root)] if kind == "text_encoders" else []
            with mock.patch.dict(
                sys.modules,
                {
                    "clip_cache.encoder_abi": abi_stub({"id": "abi-1", "available": True}),
                    "folder_paths": folder_stub,
                },
            ):
                off = runtime.build_clip_runtime(clip, "false", cache_dir=Path(tmp) / "cache")
                on = runtime.build_clip_runtime(clip, True, cache_dir=Path(tmp) / "cache")
            self.assertFalse(off.uses_cache)
            self.assertTrue(on.uses_cache)
            self.assertEqual(off.identity["files"][0]["name"], "sub/encoder.safetensors")
            self.assertEqual(off.identity, on.identity)

    def test_cache_proxy_hits_with_socket_clip_and_respects_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            encoder_file = Path(tmp) / "encoder.safetensors"
            encoder_file.write_bytes(b"encoder bytes")
            cache_dir = Path(tmp) / "cache"
            clip = make_socket_clip(encoder_file)
            state = {"id": "abi-1", "available": True}
            with mock.patch.dict(sys.modules, {"clip_cache.encoder_abi": abi_stub(state)}):
                first = runtime.build_clip_runtime(clip, True, cache_dir=cache_dir)
                encode(first.clip, "a cat", images=[torch.ones((2, 2))])
                self.assertEqual(len(clip.tokenize_calls), 1)
                self.assertTrue(list(cache_dir.glob("*.json")))

                second = runtime.build_clip_runtime(clip, True, cache_dir=cache_dir)
                encode(second.clip, "a cat", images=[torch.ones((2, 2))])
                self.assertEqual(len(clip.tokenize_calls), 1, "cache hit must skip clip.tokenize")
                self.assertTrue(second.clip.last_hit)

                encode(second.clip, "a dog", images=[torch.ones((2, 2))])
                self.assertEqual(len(clip.tokenize_calls), 2)

                encoder_file.write_bytes(b"changed encoder bytes")
                os.utime(encoder_file, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
                third = runtime.build_clip_runtime(clip, True, cache_dir=cache_dir)
                self.assertTrue(runtime.clip_identity_changed({"clip_identity": first.identity}, third.identity))
                encode(third.clip, "a cat", images=[torch.ones((2, 2))])
                self.assertEqual(len(clip.tokenize_calls), 3)

    def test_abi_unavailable_forces_refresh_and_marks_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            encoder_file = Path(tmp) / "encoder.safetensors"
            encoder_file.write_bytes(b"encoder bytes")
            clip = make_socket_clip(encoder_file)
            state = {"id": "abi-1", "available": False}
            with mock.patch.dict(sys.modules, {"clip_cache.encoder_abi": abi_stub(state)}):
                result = runtime.build_clip_runtime(clip, True, cache_dir=Path(tmp) / "cache")
            self.assertTrue(result.uses_cache)
            self.assertTrue(result.clip.force_refresh)
            self.assertEqual(result.identity["encoder_abi_id"], "unavailable")

    def test_patched_clip_disables_cache_with_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            encoder_file = Path(tmp) / "encoder.safetensors"
            encoder_file.write_bytes(b"encoder bytes")
            clip = make_socket_clip(encoder_file)
            clip.patcher.patches = {"lora": object()}
            warnings = []
            log = types.SimpleNamespace(warning=lambda message, *args: warnings.append(message % args if args else message))
            with mock.patch.dict(
                sys.modules,
                {"clip_cache.encoder_abi": abi_stub({"id": "abi-1", "available": True})},
            ):
                result = runtime.build_clip_runtime(clip, True, cache_dir=Path(tmp) / "cache", logger=log)
            self.assertIs(result.clip, clip)
            self.assertFalse(result.uses_cache)
            self.assertEqual(result.identity["mode"], "encoder")
            self.assertEqual(len(warnings), 1)
            self.assertIn("patches", warnings[0])


if __name__ == "__main__":
    unittest.main()
