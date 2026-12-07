import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import options_node


class OptionsNodeTests(unittest.TestCase):
    def test_input_types_expose_kijai_context_defaults(self):
        required = options_node.MiniMaxH3ExtenderOptions.INPUT_TYPES()["required"]
        self.assertEqual(required["context_length"][1]["default"], 124)
        self.assertEqual(required["context_overlap"][1]["default"], 39)
        self.assertEqual(required["fuse_method"][1]["default"], "pyramid")
        self.assertIs(required["freenoise"][1]["default"], True)
        self.assertIs(required["split_conds_to_windows"][1]["default"], False)
        self.assertEqual(required["sequential_steps"][1]["default"], 0)
        self.assertEqual(required["carry_frames"][1]["default"], 5)
        self.assertEqual(required["fuse_method"][0], list(options_node.FUSE_METHODS))

    def test_normalize_uses_defaults_for_missing_values(self):
        options = options_node.normalize_options({})
        self.assertEqual(options, options_node.CONTEXT_WINDOW_DEFAULTS)
        self.assertEqual(options_node.normalize_options(None), options_node.CONTEXT_WINDOW_DEFAULTS)

    def test_normalize_clamps_out_of_range_values(self):
        options = options_node.normalize_options(
            {
                "context_length": 5,
                "context_overlap": 0,
                "fuse_method": "bogus",
                "freenoise": "no",
                "split_conds_to_windows": 1,
                "sequential_steps": 99999,
                "carry_frames": 1,
            }
        )
        self.assertEqual(options["context_length"], 22)
        self.assertEqual(options["context_overlap"], 5)
        self.assertEqual(options["fuse_method"], "pyramid")
        self.assertIs(options["freenoise"], False)
        self.assertIs(options["split_conds_to_windows"], True)
        self.assertEqual(options["sequential_steps"], 10000)
        self.assertEqual(options["carry_frames"], 5)

    def test_overlap_cannot_exceed_length_minus_five(self):
        options = options_node.normalize_options({"context_length": 39, "context_overlap": 100})
        self.assertEqual(options["context_overlap"], 34)

    def test_pack_wraps_normalized_options(self):
        node = options_node.MiniMaxH3ExtenderOptions()
        result = node.pack(
            context_length=141,
            context_overlap=56,
            fuse_method="flat",
            freenoise=False,
            split_conds_to_windows=True,
            sequential_steps=3,
            carry_frames=22,
        )
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 1)
        pack = result[0]
        self.assertEqual(pack["type"], options_node.H3_OPTIONS_TYPE)
        self.assertEqual(pack["version"], options_node.H3_OPTIONS_VERSION)
        self.assertEqual(pack["context_windows"]["context_length"], 141)
        self.assertEqual(pack["context_windows"]["fuse_method"], "flat")
        self.assertIs(pack["context_windows"]["split_conds_to_windows"], True)

    def test_socket_values_return_none_when_unconnected(self):
        self.assertIsNone(options_node.context_options_from_socket(None))
        self.assertIsNone(options_node.context_options_from_socket(""))

    def test_socket_values_are_normalized(self):
        pack = {"type": options_node.H3_OPTIONS_TYPE, "version": 1,
                "context_windows": {"context_length": 107, "context_overlap": 22}}
        options = options_node.context_options_from_socket(pack)
        self.assertEqual(options["context_length"], 107)
        self.assertEqual(options["context_overlap"], 22)
        self.assertEqual(options["fuse_method"], "pyramid")

    def test_signature_is_stable_and_order_independent(self):
        a = options_node.options_signature({"context_length": 124, "context_overlap": 39})
        b = options_node.options_signature({"context_overlap": 39, "context_length": 124})
        self.assertEqual(a, b)
        self.assertIsInstance(a, str)


if __name__ == "__main__":
    unittest.main()
