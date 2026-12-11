"""Regression tests for the packed-layout resync used by Context Protection.

The H3 model reserves condition rows from the packed layout, then fills them
from patchified latents. When the target length changes (a kept capstone) or a
reference carries stale metadata, the two disagree and sampling dies with
"shape mismatch ... cannot be broadcast". `_resync_packed_payload` rebuilds the
layout and the condition lists from one source so that cannot happen.
"""
import sys
from pathlib import Path

import pytest

NODE_DIR = Path(__file__).resolve().parents[1]
COMFY_ROOT = NODE_DIR.parents[1]

torch = pytest.importorskip("torch")

if str(NODE_DIR) not in sys.path:
    sys.path.insert(0, str(NODE_DIR))
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

pytest.importorskip("comfy.ldm.minimax.model")

import context_protection as cp  # noqa: E402
import comfy.ldm.minimax.model as mm  # noqa: E402


class _Payload:
    def __init__(self, payload):
        self.cond = payload


def _rows(latent):
    """Rows a video latent contributes once patchified on its own grid."""
    return int(latent.shape[2]) * (int(latent.shape[3]) // 2) * (int(latent.shape[4]) // 2)


def _inputs(video_t=6, lat_h=8, lat_w=10):
    video = torch.zeros(1, 24, video_t, lat_h, lat_w)
    audio = torch.zeros(1, 32, 2, 3)
    context = [torch.zeros(1, 7, 16)]
    return video, audio, context


def test_layout_matches_condition_rows_after_resync():
    video, audio, context = _inputs()
    keyframe = {"latent": torch.zeros(1, 24, 2, 8, 10), "resolved_frame_index": 0}
    ref = {
        "kind": "video_audio",
        "latent": torch.zeros(1, 24, 3, 8, 10),
        "latent_t": 99,
        "latent_h": 99,
        "latent_w": 99,
        "ref_audio_t": 2,
        "audio_latent": torch.zeros(1, 32, 2, 2),
    }
    payload = {"keyframes": [keyframe], "refs": [ref]}
    wrapper = _Payload(payload)

    cp._resync_packed_payload(wrapper, video, audio, context)

    assert (ref["latent_t"], ref["latent_h"], ref["latent_w"]) == (3, 8, 10)
    layout = payload["layout"]
    cond_rows = int((~layout.img_update).sum())
    expected = _rows(keyframe["latent"]) + _rows(ref["latent"])
    assert cond_rows == expected
    assert payload["cond_video_latents"] == [keyframe["latent"], ref["latent"]]
    # text + cond + ref audio + target audio + target video
    assert layout.seq_len > cond_rows


def test_stale_layout_is_rebuilt_for_a_longer_target():
    video, audio, context = _inputs(video_t=4)
    payload = {"keyframes": [], "refs": []}
    cp._resync_packed_payload(_Payload(payload), video, audio, context)
    first = payload["layout"]
    assert first.signature[1] == 4

    longer, _, _ = _inputs(video_t=6)
    cp._resync_packed_payload(_Payload(payload), longer, audio, context)
    rebuilt = payload["layout"]
    assert rebuilt is not first
    assert rebuilt.signature[1] == 6
    assert int((~rebuilt.img_update).sum()) == 0


def test_odd_keyframe_is_padded_to_the_target_grid():
    video, audio, context = _inputs(lat_h=8, lat_w=10)
    keyframe = {"latent": torch.zeros(1, 24, 2, 7, 9), "resolved_frame_index": 0}
    payload = {"keyframes": [keyframe], "refs": []}

    cp._resync_packed_payload(_Payload(payload), video, audio, context)

    padded = keyframe["latent"]
    assert tuple(padded.shape) == (1, 24, 2, 8, 10)
    layout = payload["layout"]
    assert int((~layout.img_update).sum()) == _rows(padded) == 2 * 4 * 5


def test_keyframe_larger_than_the_target_raises():
    video, audio, context = _inputs(lat_h=8, lat_w=10)
    payload = {
        "keyframes": [
            {"latent": torch.zeros(1, 24, 2, 12, 10), "resolved_frame_index": 0}
        ],
        "refs": [],
    }
    with pytest.raises(ValueError, match="larger than the target"):
        cp._resync_packed_payload(_Payload(payload), video, audio, context)


def _layout_payload(**kwargs):
    video, audio, context = _inputs(**kwargs)
    payload = {"keyframes": [], "refs": []}
    cp._resync_packed_payload(_Payload(payload), video, audio, context)
    return payload, video, audio, context


def test_capstone_grows_the_layout_without_touching_the_cached_one():
    payload, video, _, _ = _layout_payload()
    original = payload["layout"]
    steps = 2
    before = (original.seq_len, int((~original.img_update).sum()))

    cp._extend_layout_for_capstone(payload, steps)

    grown = payload["layout"]
    assert grown is not original
    frame_rows = (8 // 2) * (10 // 2)
    assert grown.seq_len == original.seq_len + steps * frame_rows
    assert grown.segments[-1][2] == "video"
    assert grown.segments[-1][1] - grown.segments[-1][0] == (
        original.segments[-1][1] - original.segments[-1][0]
    ) + steps * frame_rows
    assert grown.signature[1] == original.signature[1] + steps
    # the target rows are generated, the condition rows are untouched
    assert int((~grown.img_update).sum()) == before[1]
    assert int(grown.img_update.sum()) == grown.segments[-1][1] - grown.segments[-1][0]
    assert int(grown.position_ids.shape[0]) == grown.seq_len
    # the cached layout keeps its own shape
    assert original.seq_len == before[0]


def test_compacted_payload_is_left_alone():
    payload, video, audio, context = _layout_payload()
    compact = payload["layout"]
    payload["layout"] = compact
    payload["codecopsd_cond_indices"] = torch.arange(3)

    cp._resync_packed_payload(_Payload(payload), video, audio, context)

    assert payload["layout"] is compact


def test_a_plain_dict_payload_is_accepted():
    # CodecOPSD hands the payload down as a plain dict, not MiniMaxH3Payload.
    video, audio, context = _inputs()
    payload = {"keyframes": [], "refs": []}

    cp._resync_packed_payload(payload, video, audio, context)

    assert payload["layout"].signature[1] == 6
    assert cp._payload_dict(3) is None
