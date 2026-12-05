"""CPU-only tests for the optional CodecOPSD render path helpers.

``opsd_bridge`` must be importable without ComfyUI. It resolves the
CodecOPSD node and the adapter only inside its functions, so these tests
exercise the pure helpers with real torch tensors.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import opsd_bridge  # noqa: E402


def visual(kind: str, latent: int = 0) -> dict:
    return {"kind": kind, "latent": latent}


class NormalizeRenderTests(unittest.TestCase):
    def test_opsd_spelling_maps_to_opsd(self):
        for raw in ("opsd", "OPSD", " Opsd "):
            self.assertEqual(opsd_bridge.normalize_ref2va_render(raw), "opsd")

    def test_unknown_values_fall_back_to_normal(self):
        for raw in (None, "", "normal", "fl2va", 0):
            self.assertEqual(opsd_bridge.normalize_ref2va_render(raw), "normal")


class TagRefBlocksTests(unittest.TestCase):
    def test_tags_every_visual_ref_and_leaves_audio(self):
        masks = [
            torch.ones((2, 3, 4), dtype=torch.bool),
            torch.ones((3, 3, 4), dtype=torch.bool),
        ]
        text = torch.tensor([1, 0, 1], dtype=torch.bool)
        blocks = [visual("image", 1), {"kind": "audio"}, visual("video", 2)]

        tagged = opsd_bridge.tag_ref_blocks(blocks, masks, text)

        self.assertEqual(len(tagged), 3)
        self.assertTrue(torch.equal(tagged[0][opsd_bridge.MASK], masks[0]))
        self.assertTrue(torch.equal(tagged[2][opsd_bridge.MASK], masks[1]))
        self.assertNotIn(opsd_bridge.MASK, tagged[1])
        self.assertTrue(torch.equal(tagged[0][opsd_bridge.TEXT], text))
        self.assertTrue(torch.equal(tagged[2][opsd_bridge.TEXT], text))
        self.assertNotIn(opsd_bridge.MASK, blocks[0], "input blocks stay untouched")

    def test_rejects_unused_masks(self):
        masks = [torch.ones((2, 2, 2), dtype=torch.bool)] * 3
        with self.assertRaises(ValueError) as caught:
            opsd_bridge.tag_ref_blocks([visual("image"), visual("image")], masks)
        self.assertIn("mask", str(caught.exception).lower())

    def test_rejects_missing_masks(self):
        masks = [torch.ones((2, 2, 2), dtype=torch.bool)]
        with self.assertRaises(ValueError) as caught:
            opsd_bridge.tag_ref_blocks([visual("image"), visual("video")], masks)
        self.assertIn("mask", str(caught.exception).lower())

    def test_audio_only_conditioning_needs_no_masks(self):
        blocks = [{"kind": "audio"}]
        self.assertEqual(opsd_bridge.tag_ref_blocks(blocks, []), blocks)


class AdapterTests(unittest.TestCase):
    class FakeFolderPaths:
        def __init__(self, found, roots):
            self.found = found
            self.roots = roots
            self.calls = []

        def get_full_path(self, folder, name):
            self.calls.append((folder, name))
            return self.found

        def get_folder_paths(self, folder):
            return list(self.roots)

    def test_missing_adapter_names_the_expected_file_and_the_fix(self):
        fake = self.FakeFolderPaths(None, [r"H:\comfyui-models\loras"])
        with self.assertRaises(RuntimeError) as caught:
            opsd_bridge.adapter_path(folder_paths_module=fake)
        message = str(caught.exception)
        self.assertIn("codecopsd_minimax_h3_ref2va.safetensors", message)
        self.assertIn("OPSD", message)
        self.assertIn("RENDER: NORMAL", message)
        self.assertIn(r"h3", message)
        self.assertEqual(fake.calls, [("loras", opsd_bridge.ADAPTER)])

    def test_missing_adapter_points_at_the_loras_folder(self):
        fake = self.FakeFolderPaths(None, [r"H:\comfyui-models\loras"])
        with self.assertRaises(RuntimeError) as caught:
            opsd_bridge.adapter_path(folder_paths_module=fake)
        self.assertIn(r"H:\comfyui-models\loras\h3", str(caught.exception))

    def test_present_adapter_returns_its_full_path(self):
        full = r"H:\comfyui-models\loras\h3\codecopsd_minimax_h3_ref2va.safetensors"
        fake = self.FakeFolderPaths(full, [r"H:\comfyui-models\loras"])
        self.assertEqual(opsd_bridge.adapter_path(folder_paths_module=fake), full)


class MissingNodeTests(unittest.TestCase):
    def test_missing_node_names_the_repository_and_the_fix(self):
        with self.assertRaises(RuntimeError) as caught:
            opsd_bridge.load_module(nodes_module={})
        message = str(caught.exception)
        self.assertIn("CodecOPSD", message)
        self.assertIn("ComfyUI-H3-CodecOPSD", message)
        self.assertIn("RENDER: NORMAL", message)

    def test_node_registered_under_a_different_key_fails(self):
        with self.assertRaises(RuntimeError):
            opsd_bridge.load_module(
                nodes_module={"CodecOPSDH3Reference": None},
                sys_modules={},
            )


class SessionAdapterTests(unittest.TestCase):
    class FakeNode:
        pass

    class FakeFolderPaths:
        def get_full_path(self, folder, name):
            return r"H:\comfyui-models\loras\h3\codecopsd_minimax_h3_ref2va.safetensors"

        def get_folder_paths(self, folder):
            return [r"H:\comfyui-models\loras"]

    def test_session_passes_relative_adapter_name_to_patch_model(self):
        calls = []

        class Helper:
            def patch_model(self, model, adapter, strength):
                calls.append((adapter, strength))
                return "patched"

        node = self.FakeNode
        node.__module__ = "fake_codecopsd_helper"
        with unittest.mock.patch.dict(
            sys.modules, {"fake_codecopsd_helper": Helper()}
        ):
            session = opsd_bridge.session_for_render(
                "opsd",
                nodes_module={"CodecOPSDH3Reference": node},
                folder_paths_module=self.FakeFolderPaths(),
            )
            session.patch(object())

        self.assertEqual(
            calls, [(opsd_bridge.ADAPTER, opsd_bridge.ADAPTER_STRENGTH)]
        )


if __name__ == "__main__":
    unittest.main()
