import math
from pathlib import Path
import unittest

import torch

from context_protection import (
    ProtectionSettings,
    _ethanfel_step_mask,
    apply_masked_samples,
    audio_feather_weights,
    build_context_noise_mask,
    build_masked_context,
    capstone_index,
    ethanfel_weights,
    make_late_lock_mask_function,
    make_protection_plan,
    make_protection_wrapper,
    late_step_fits,
    normalize_protection_settings,
    normalize_protection_source,
    protected_denoise_mask,
    protection_cache_mismatch,
    protection_signature,
    resolve_noise_fade,
    resolve_sampler_step,
    resolve_source_index,
    restore_samples,
)


class FakeNested:
    is_nested = True

    def __init__(self, tensors):
        self.tensors = tuple(tensors)


class ContextProtectionCoreTests(unittest.TestCase):
    def test_settings_are_normalized(self):
        settings = normalize_protection_settings(
            enabled=1, keystone=0, capstone=True,
            late_step=-4, noise_strength=1.7, noise_ease=0,
        )
        self.assertTrue(settings.enabled)
        self.assertFalse(settings.keystone)
        self.assertTrue(settings.capstone)
        self.assertEqual(settings.late_step, 0)
        self.assertEqual(settings.noise_strength, 1.0)
        self.assertFalse(settings.noise_ease)

    def test_capstone_index_uses_end_aligned_h3_block(self):
        self.assertEqual(capstone_index(22), 20)
        self.assertEqual(capstone_index(25), 20)
        self.assertEqual(capstone_index(17), 15)
        self.assertEqual(capstone_index(1), 0)

    def test_noise_ramp_linear_and_eased(self):
        linear = build_context_noise_mask(5, 0.5, False)[0, 0, :, 0, 0].tolist()
        eased = build_context_noise_mask(5, 0.5, True)[0, 0, :, 0, 0].tolist()
        self.assertEqual(linear, [0.5, 0.375, 0.25, 0.125, 0.0])
        self.assertEqual(eased, [0.5, 0.28125, 0.125, 0.03125, 0.0])

    def test_single_context_step_uses_full_strength(self):
        values = build_context_noise_mask(1, 0.5, True)[0, 0, :, 0, 0].tolist()
        self.assertEqual(values, [0.5])

    def test_signature_is_off_without_an_active_source(self):
        settings = ProtectionSettings(True, True, True, 1, 0.5, True)
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        self.assertEqual(
            protection_signature(None, settings, sigmas, "22", 0),
            "off",
        )
        self.assertEqual(
            protection_signature("clip_1", ProtectionSettings(False, True, True, 1, 0.5, True), sigmas, "22", 0),
            "off",
        )

    def test_signature_changes_with_each_effective_input(self):
        settings = ProtectionSettings(True, True, True, 1, 0.5, True)
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        base = protection_signature("clip_1", settings, sigmas, "22", 0)
        self.assertNotEqual(base, protection_signature("clip_2", settings, sigmas, "22", 0))
        self.assertNotEqual(base, protection_signature("clip_1", settings, sigmas, "17", 0))
        self.assertNotEqual(base, protection_signature("clip_1", settings, sigmas, "22", 1))
        self.assertNotEqual(base, protection_signature("clip_1", settings, sigmas, "22", 0, 1.5))

    def test_resolve_sampler_step_uses_nearest_sigma(self):
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        self.assertEqual(resolve_sampler_step(1.0, sigmas), 0)
        self.assertEqual(resolve_sampler_step(0.49, sigmas), 1)
        self.assertEqual(resolve_sampler_step(0.0, sigmas), 2)


class MaskedContextTests(unittest.TestCase):
    def test_masked_context_replaces_only_the_held_prefix(self):
        target_video = torch.arange(1 * 2 * 6 * 4 * 4).reshape(1, 2, 6, 4, 4).float()
        target_audio = torch.zeros(1, 2, 2, 30)
        held_video = target_video[:, :, :3].clone() + 100
        held_audio = torch.ones(1, 2, 2, 15)

        ctx = build_masked_context(
            target_video, target_audio, held_video, held_audio,
            noise_strength=0.5, noise_ease=False, trim_frames=9,
        )

        self.assertTrue(torch.equal(ctx.video[:, :, :3], held_video))
        self.assertTrue(torch.equal(ctx.video[:, :, 3:], target_video[:, :, 3:]))
        self.assertTrue(torch.equal(ctx.audio[..., :15], held_audio))
        self.assertTrue(torch.equal(ctx.audio[..., 15:], target_audio[..., 15:]))
        self.assertEqual(ctx.video_mask.shape, (1, 1, 6, 4, 4))
        # The ramp reaches 0 at the newest held slot, so the join frame is kept
        # clean and only the frames the shot makes start at 1.
        self.assertEqual(ctx.video_mask[0, 0, :, 0, 0].tolist(), [0.5, 0.25, 0.0, 1.0, 1.0, 1.0])
        self.assertEqual(ctx.audio_mask.shape, (1, 1, 1, 30))
        self.assertEqual(ctx.audio_mask[0, 0, 0, :16].tolist(), [0.0] * 15 + [1.0])
        self.assertEqual(ctx.trim_frames, 9)

    def test_free_frames_are_generated_and_held_audio_is_locked(self):
        ctx = build_masked_context(
            torch.zeros(1, 2, 6, 4, 4), torch.zeros(1, 2, 2, 30),
            torch.ones(1, 2, 3, 4, 4), torch.ones(1, 2, 2, 15),
            noise_strength=0.0, noise_ease=True,
        )
        self.assertEqual(ctx.video_mask[:, :, 3:].min().item(), 1.0)
        self.assertEqual(ctx.video_mask[:, :, :3].max().item(), 0.0)
        self.assertEqual(ctx.audio_mask[:, :, :, 15:].min().item(), 1.0)
        self.assertEqual(ctx.audio_mask[:, :, :, :15].max().item(), 0.0)

    def test_masked_context_rejects_geometry_mismatch(self):
        with self.assertRaises(ValueError):
            build_masked_context(
                torch.zeros(1, 2, 6, 4, 4), torch.zeros(1, 2, 2, 30),
                torch.zeros(1, 2, 3, 8, 8), torch.zeros(1, 2, 2, 15),
            )

    def test_masked_context_rejects_an_empty_held_context(self):
        with self.assertRaises(ValueError):
            build_masked_context(
                torch.zeros(1, 2, 6, 4, 4), torch.zeros(1, 2, 2, 30),
                torch.zeros(1, 2, 0, 4, 4), torch.zeros(1, 2, 2, 0),
            )


class ProtectionPlanTests(unittest.TestCase):
    @staticmethod
    def _fake_masked():
        target_video = torch.zeros(1, 2, 6, 4, 4)
        held_video = torch.ones(1, 2, 3, 4, 4)
        return build_masked_context(
            target_video, torch.zeros(1, 2, 2, 30),
            held_video, torch.ones(1, 2, 2, 15),
            noise_strength=0.5, noise_ease=False, trim_frames=9,
        )

    @staticmethod
    def _plan_with_held_values():
        settings = ProtectionSettings(True, False, True, 1, 0.5, True)
        return make_protection_plan(
            ProtectionPlanTests._fake_masked(),
            torch.zeros(1, 2, 22, 4, 4), "clip_1", 0, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0,
        )

    def test_plan_rejects_late_step_outside_schedule(self):
        settings = ProtectionSettings(True, True, True, 3, 0.5, True)
        masked = self._fake_masked()
        with self.assertRaises(ValueError):
            make_protection_plan(
                masked, torch.zeros(1, 2, 22, 4, 4), "clip_1", 0, settings,
                torch.tensor([1.0, 0.5, 0.0]), "22", 0,
            )

    def test_plan_clamps_late_step_for_a_short_refine_schedule(self):
        # The refine pass can run fewer steps than the base pass. It must not
        # refuse to sample; it keeps the keystone locked for the whole pass.
        settings = ProtectionSettings(True, True, False, 1, 0.5, True)
        plan = make_protection_plan(
            self._fake_masked(), torch.zeros(1, 2, 25, 4, 4), "clip_1", 0, settings,
            torch.tensor([1.0, 0.0]), "22", 0,
            clamp_late_step=True,
        )
        self.assertEqual(plan.late_step, 0)

    def test_late_step_fits_reports_the_short_schedule(self):
        settings = ProtectionSettings(True, True, False, 1, 0.5, True)
        self.assertTrue(late_step_fits(settings, torch.tensor([1.0, 0.5, 0.0])))
        self.assertFalse(late_step_fits(settings, torch.tensor([1.0, 0.0])))
        self.assertFalse(late_step_fits(settings, None))

    def test_previous_clip_source_anchors_the_keystone_to_clip_1(self):
        # The source's own first frame is already held context, so the caller
        # passes clip 1 as the drift anchor. Slot 0 must hold clip 1's frame.
        settings = ProtectionSettings(True, True, False, 1, 0.5, True)
        anchor = torch.full((1, 2, 9, 4, 4), 7.0)
        plan = make_protection_plan(
            self._fake_masked(), torch.zeros(1, 2, 25, 4, 4), "clip_2", 1, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0, clip_index=2, anchor_video=anchor,
        )
        self.assertIsNotNone(plan.keystone)
        self.assertTrue(torch.equal(plan.keystone, anchor[:, :, :1]))

    def test_drift_anchor_rejects_a_resolution_mismatch(self):
        settings = ProtectionSettings(True, True, False, 1, 0.5, True)
        with self.assertRaises(ValueError):
            make_protection_plan(
                self._fake_masked(), torch.zeros(1, 2, 25, 4, 4), "clip_2", 1, settings,
                torch.tensor([1.0, 0.5, 0.0]), "22", 0, clip_index=2,
                anchor_video=torch.zeros(1, 2, 9, 8, 8),
            )

    def test_plan_skips_capstone_for_short_source(self):
        settings = ProtectionSettings(True, True, True, 1, 0.5, True)
        plan = make_protection_plan(
            self._fake_masked(), torch.zeros(1, 2, 5, 4, 4), "clip_1", 0, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0,
        )
        self.assertIsNone(plan.capstone)

    def test_plan_skips_capstone_when_source_is_the_previous_clip(self):
        # In a forward chain the source clip's ending is already the held
        # context at the start of this clip. Pinning it again at the end pulls
        # the generated tail back into the previous clip's last frame, so the
        # next clip continues from a loop-back instead of the new action.
        settings = ProtectionSettings(True, False, True, 1, 0.5, True)
        plan = make_protection_plan(
            self._fake_masked(), torch.zeros(1, 2, 25, 4, 4), "clip_1", 0, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0, clip_index=1,
        )
        self.assertIsNone(plan.capstone)

    def test_skipped_capstone_uses_the_capstone_off_signature(self):
        # A segment rendered before this guard still carries the applied
        # capstone. Its stored signature must not match, so the cache reports
        # the mismatch instead of reusing the loop-back tail.
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        source = torch.zeros(1, 2, 25, 4, 4)
        on = ProtectionSettings(True, False, True, 1, 0.5, True)
        off = ProtectionSettings(True, False, False, 1, 0.5, True)
        skipped = make_protection_plan(
            self._fake_masked(), source, "clip_1", 0, on, sigmas, "22", 0, clip_index=1,
        )
        disabled = make_protection_plan(
            self._fake_masked(), source, "clip_1", 0, off, sigmas, "22", 0, clip_index=1,
        )
        self.assertEqual(skipped.signature, disabled.signature)

    def test_plan_keeps_capstone_for_a_non_adjacent_source(self):
        settings = ProtectionSettings(True, False, True, 1, 0.5, True)
        plan = make_protection_plan(
            self._fake_masked(), torch.zeros(1, 2, 25, 4, 4), "clip_1", 0, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0, clip_index=2,
        )
        self.assertIsNotNone(plan.capstone)

    def test_protection_wrapper_delays_front_mask_before_late_step(self):
        settings = ProtectionSettings(True, True, True, 1, 0.5, True)
        plan = make_protection_plan(
            self._fake_masked(), torch.zeros(1, 2, 25, 4, 4), "clip_1", 0, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0,
        )
        wrapper = make_protection_wrapper(plan)
        seen = {}

        def executor(x, timestep, context, transformer_options, **kwargs):
            seen["t"] = x[0].shape[2]
            seen["front"] = kwargs["denoise_mask"][0, 0, :3, 0, 0].tolist()
            seen["audio_front"] = kwargs["audio_denoise_mask"][0, 0, 0, :3].tolist()
            return [torch.zeros_like(x[0]), torch.zeros_like(x[1])]

        x = [torch.zeros(1, 2, 22, 4, 4), torch.zeros(1, 2, 2, 100)]
        mask = torch.empty(1, 1, 22, 4, 4).fill_(0.5)
        audio_mask = torch.zeros(1, 1, 1, 100)
        wrapper(executor, x, torch.tensor(1000.0), None,
                {"sample_sigmas": torch.tensor([1.0, 0.5, 0.0])},
                denoise_mask=mask, audio_denoise_mask=audio_mask)
        self.assertEqual(seen["t"], 22)
        self.assertEqual(seen["front"], [1.0, 0.5, 0.5])
        self.assertEqual(seen["audio_front"], [0.0, 0.0, 0.0])

    def test_protection_wrapper_appends_then_trims_after_late_step(self):
        settings = ProtectionSettings(True, True, True, 1, 0.5, True)
        plan = make_protection_plan(
            self._fake_masked(), torch.zeros(1, 2, 25, 4, 4), "clip_1", 0, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0,
        )
        wrapper = make_protection_wrapper(plan)
        seen = {}

        def executor(x, timestep, context, transformer_options, **kwargs):
            seen["t"] = x[0].shape[2]
            seen["mask_t"] = kwargs["denoise_mask"].shape[2]
            seen["front"] = kwargs["denoise_mask"][0, 0, :3, 0, 0].tolist()
            return [torch.zeros_like(x[0]), torch.zeros_like(x[1])]

        x = [torch.zeros(1, 2, 22, 4, 4), torch.zeros(1, 2, 2, 100)]
        mask = torch.zeros(1, 1, 22, 4, 4)
        out = wrapper(executor, x, torch.tensor(500.0), None, {"sample_sigmas": torch.tensor([1.0, 0.5, 0.0])},
                      denoise_mask=mask, audio_denoise_mask=torch.ones(1, 1, 1, 100))
        self.assertEqual(seen["t"], 27)
        self.assertEqual(seen["mask_t"], 27)
        self.assertEqual(seen["front"], [0.0, 0.25, 0.0])
        self.assertEqual(out[0].shape[2], 22)

    def test_capstone_wrapper_cleans_up_when_executor_raises(self):
        settings = ProtectionSettings(True, True, True, 1, 0.5, True)
        plan = make_protection_plan(
            self._fake_masked(), torch.zeros(1, 2, 25, 4, 4), "clip_1", 0, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0,
        )
        wrapper = make_protection_wrapper(plan)
        x = [torch.zeros(1, 2, 22, 4, 4), torch.zeros(1, 2, 2, 100)]
        mask = torch.ones(1, 1, 22, 4, 4)

        def executor(*args, **kwargs):
            raise RuntimeError("sampler failed")

        with self.assertRaises(RuntimeError):
            wrapper(executor, x, torch.tensor(500.0), None,
                    {"sample_sigmas": torch.tensor([1.0, 0.5, 0.0])},
                    denoise_mask=mask,
                    audio_denoise_mask=torch.ones(1, 1, 1, 100))

        self.assertEqual(x[0].shape[2], 22)
        self.assertEqual(mask.shape[2], 22)

    def test_capstone_preserves_a_nested_audio_stream(self):
        settings = ProtectionSettings(True, True, True, 1, 0.5, True)
        plan = make_protection_plan(
            self._fake_masked(), torch.zeros(1, 2, 25, 4, 4), "clip_1", 0, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0,
        )
        wrapper = make_protection_wrapper(plan)
        seen = {}

        def executor(x, timestep, context, transformer_options, **kwargs):
            self.assertIsInstance(x, FakeNested)
            seen["audio_shape"] = tuple(x.tensors[1].shape)
            return FakeNested([
                torch.zeros_like(x.tensors[0]),
                torch.zeros_like(x.tensors[1]),
            ])

        x = FakeNested([torch.zeros(1, 2, 22, 4, 4), torch.zeros(1, 2, 2, 100)])
        out = wrapper(executor, x, torch.tensor(500.0), None,
                      {"sample_sigmas": torch.tensor([1.0, 0.5, 0.0])},
                      denoise_mask=torch.zeros(1, 1, 22, 4, 4),
                      audio_denoise_mask=torch.zeros(1, 1, 1, 100))
        self.assertIsInstance(out, FakeNested)
        self.assertEqual(out.tensors[0].shape[2], 22)
        self.assertEqual(seen["audio_shape"], (1, 2, 2, 100))

    def test_apply_masked_samples_installs_both_streams(self):
        masked = self._fake_masked()
        samples = FakeNested([
            torch.zeros(1, 2, 6, 4, 4),
            torch.zeros(1, 2, 2, 30),
        ])
        installed = apply_masked_samples(samples, masked)
        self.assertIsInstance(installed, FakeNested)
        self.assertTrue(torch.equal(installed.tensors[0], masked.video))
        self.assertTrue(torch.equal(installed.tensors[1], masked.audio))

    def test_protected_denoise_mask_covers_both_streams(self):
        plan = self._plan_with_held_values()
        samples = FakeNested([
            torch.zeros(1, 2, 6, 4, 4),
            torch.zeros(1, 2, 2, 30),
        ])
        mask = protected_denoise_mask(samples, plan)
        self.assertIsInstance(mask, FakeNested)
        self.assertEqual(tuple(mask.tensors[0].shape), (1, 1, 6, 4, 4))
        self.assertEqual(tuple(mask.tensors[1].shape), (1, 1, 1, 30))
        self.assertEqual(float(mask.tensors[0][0, 0, 0].max()), 0.0)
        self.assertEqual(float(mask.tensors[0][0, 0, 3:].min()), 1.0)
        self.assertIsNone(protected_denoise_mask(samples, None))

    def test_restore_samples_replaces_the_held_prefix(self):
        plan = self._plan_with_held_values()
        video = torch.full((1, 2, 6, 4, 4), 9.0)
        audio = torch.full((1, 2, 2, 30), 9.0)
        restored = restore_samples((video, audio), plan)
        self.assertTrue(torch.equal(restored[0][:, :, :3], plan.masked.held_video))
        self.assertTrue(torch.equal(restored[0][:, :, 3:], video[:, :, 3:]))
        self.assertEqual(float(restored[0][:, :, :3].min()), 1.0)

    def test_keystone_enters_the_sampling_latent_and_restore_keeps_the_real_frame(self):
        masked = self._fake_masked()
        real_frame = masked.held_video[:, :, :1].clone()
        source = torch.full((1, 2, 25, 4, 4), 7.0)
        settings = ProtectionSettings(True, True, False, 1, 0.5, True)
        plan = make_protection_plan(
            masked, source, "clip_1", 0, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0,
        )
        self.assertTrue(torch.equal(plan.masked.video[:, :, :1], source[:, :, :1]))
        self.assertEqual(float(plan.masked.video_mask[:, :, 0].max()), 0.0)
        restored = restore_samples((torch.full((1, 2, 6, 4, 4), 9.0), torch.zeros(1, 2, 2, 30)), plan)
        self.assertTrue(torch.equal(restored[0][:, :, :1], real_frame))

    def test_late_lock_opens_then_locks_the_keystone_slot(self):
        settings = ProtectionSettings(True, True, False, 1, 0.5, True)
        plan = make_protection_plan(
            self._fake_masked(), torch.zeros(1, 2, 25, 4, 4), "clip_1", 0, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0,
        )
        lock = make_late_lock_mask_function(plan)
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        before = lock(torch.tensor(1.0), torch.zeros(1, 1, 6, 4, 4), {"sigmas": sigmas})
        after = lock(torch.tensor(0.5), torch.zeros(1, 1, 6, 4, 4), {"sigmas": sigmas})
        self.assertEqual(float(before[0, 0, 0].max()), 1.0)
        self.assertEqual(float(after[0, 0, 0].max()), 0.0)

    def test_late_lock_handles_a_packed_audio_video_mask(self):
        settings = ProtectionSettings(True, True, False, 2, 0.5, True)
        sigmas = torch.tensor([1.0, 0.66, 0.33, 0.0])
        plan = make_protection_plan(
            self._fake_masked(), torch.zeros(1, 2, 25, 4, 4), "clip_1", 0, settings,
            sigmas, "22", 0,
        )
        lock = make_late_lock_mask_function(plan)
        packed = torch.ones(1, 1, 2 * 6 * 4 * 4 + 2 * 2 * 30)
        before = lock(torch.tensor(1000.0), packed, {"sigmas": sigmas})
        after = lock(torch.tensor(0.0), packed, {"sigmas": sigmas})
        before_video = before[:, :, : 2 * 6 * 4 * 4].reshape(1, 2, 6, 4, 4)
        after_video = after[:, :, : 2 * 6 * 4 * 4].reshape(1, 2, 6, 4, 4)
        self.assertEqual(float(before_video[0, :, 0].max()), 1.0)
        self.assertEqual(float(after_video[0, :, 0].max()), 0.0)
        self.assertEqual(float(before[:, :, 2 * 6 * 4 * 4 :].min()), 1.0)


class ProtectionFadeTests(unittest.TestCase):
    @staticmethod
    def _masked(**overrides):
        options = dict(noise_strength=0.5, noise_ease=False, trim_frames=9)
        options.update(overrides)
        return build_masked_context(
            torch.zeros(1, 2, 6, 4, 4), torch.zeros(1, 2, 2, 30),
            torch.ones(1, 2, 3, 4, 4), torch.ones(1, 2, 2, 15),
            **options,
        )

    @staticmethod
    def _plan(settings, masked=None):
        return make_protection_plan(
            masked if masked is not None else ProtectionFadeTests._masked(),
            torch.zeros(1, 2, 25, 4, 4), "clip_1", 0, settings,
            torch.tensor([1.0, 0.5, 0.0]), "22", 0,
        )

    def test_defaults_keep_the_previous_behaviour(self):
        settings = normalize_protection_settings(enabled=True)
        self.assertEqual(settings.noise_fade, "auto")
        self.assertEqual(settings.audio_feather, 0)
        self.assertEqual(settings.late_lock_slots, "both")
        self.assertEqual(resolve_noise_fade(settings), "ease")
        legacy = build_context_noise_mask(5, 0.5, True)[0, 0, :, 0, 0].tolist()
        auto = build_context_noise_mask(5, 0.5, True, fade="auto")[0, 0, :, 0, 0].tolist()
        self.assertEqual(auto, legacy)

    def test_auto_fade_follows_the_legacy_ease_switch(self):
        self.assertEqual(
            resolve_noise_fade(ProtectionSettings(True, True, True, 1, 0.5, False)),
            "linear",
        )
        self.assertEqual(
            resolve_noise_fade(ProtectionSettings(True, True, True, 1, 0.5, True, "ethanfel")),
            "ethanfel",
        )

    def test_linear_fade_is_evenly_spaced(self):
        values = build_context_noise_mask(5, 1.0, True, fade="linear")[0, 0, :, 0, 0].tolist()
        self.assertEqual(values, [1.0, 0.75, 0.5, 0.25, 0.0])

    def test_ethanfel_holds_then_tapers_to_the_join(self):
        self.assertEqual(
            ethanfel_weights(8), [1.0, 1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0]
        )

    def test_ethanfel_mask_follows_the_step_sigma_drop(self):
        plan = self._plan(ProtectionSettings(True, False, False, 1, 1.0, True, "ethanfel"))
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        like = torch.zeros(1, 1, 6, 4, 4)
        first = _ethanfel_step_mask(plan, 3, 0, sigmas, like)[0, 0, :, 0, 0].tolist()
        last = _ethanfel_step_mask(plan, 3, 1, sigmas, like)[0, 0, :, 0, 0].tolist()
        self.assertEqual(first, [0.25, 0.125, 0.0])
        self.assertEqual(last, [0.0, 0.0, 0.0])

    def test_audio_feather_releases_the_join(self):
        ctx = self._masked(audio_feather=3)
        values = ctx.audio_mask[0, 0, 0, :16].tolist()
        self.assertEqual(values[:12], [0.0] * 12)
        self.assertAlmostEqual(values[12], 0.1464, places=3)
        self.assertAlmostEqual(values[13], 0.5, places=3)
        self.assertAlmostEqual(values[14], 0.8536, places=3)
        self.assertEqual(values[15], 1.0)

    def test_audio_feather_survives_restore_as_a_blend(self):
        plan = self._plan(
            ProtectionSettings(True, False, True, 1, 1.0, True, audio_feather=2)
        )
        restored = restore_samples(
            (torch.zeros(1, 2, 6, 4, 4), torch.zeros(1, 2, 2, 30)), plan
        )
        self.assertAlmostEqual(float(restored[1][0, 0, 0, 14]), 0.25, places=4)
        self.assertAlmostEqual(float(restored[1][0, 0, 0, 13]), 0.75, places=4)
        self.assertEqual(float(restored[1][0, 0, 0, 12]), 1.0)

    def test_zero_feather_keeps_the_hard_edge(self):
        ctx = self._masked()
        self.assertEqual(
            ctx.audio_mask[0, 0, 0, :16].tolist(), [0.0] * 15 + [1.0]
        )

    def test_capstone_only_late_lock_keeps_the_keystone_locked(self):
        plan = self._plan(
            ProtectionSettings(True, True, False, 1, 0.5, True, late_lock_slots="capstone")
        )
        lock = make_late_lock_mask_function(plan)
        before = lock(
            torch.tensor(1.0), torch.zeros(1, 1, 6, 4, 4),
            {"sigmas": torch.tensor([1.0, 0.5, 0.0])},
        )
        self.assertEqual(float(before[0, 0, 0].max()), 0.0)

    def test_keystone_only_late_lock_still_opens_the_front_slot(self):
        plan = self._plan(
            ProtectionSettings(True, True, False, 1, 0.5, True, late_lock_slots="keystone")
        )
        lock = make_late_lock_mask_function(plan)
        before = lock(
            torch.tensor(1.0), torch.zeros(1, 1, 6, 4, 4),
            {"sigmas": torch.tensor([1.0, 0.5, 0.0])},
        )
        self.assertEqual(float(before[0, 0, 0].max()), 1.0)

    def test_signature_changes_with_fade_feather_and_slots(self):
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        base = protection_signature(
            "clip_1", ProtectionSettings(True, True, True, 1, 0.5, True), sigmas, "22", 0
        )
        self.assertNotEqual(
            base,
            protection_signature(
                "clip_1", ProtectionSettings(True, True, True, 1, 0.5, True, "ethanfel"),
                sigmas, "22", 0,
            ),
        )
        self.assertNotEqual(
            base,
            protection_signature(
                "clip_1", ProtectionSettings(True, True, True, 1, 0.5, True, audio_feather=4),
                sigmas, "22", 0,
            ),
        )
        self.assertNotEqual(
            base,
            protection_signature(
                "clip_1",
                ProtectionSettings(True, True, True, 1, 0.5, True, late_lock_slots="capstone"),
                sigmas, "22", 0,
            ),
        )


class SourceResolutionTests(unittest.TestCase):
    def test_source_resolution_rejects_missing_current_and_future(self):
        clips = [{"id": "clip_a"}, {"id": "clip_b"}, {"id": "clip_c"}]
        self.assertEqual(resolve_source_index(clips, 2, "clip_a"), 0)
        for bad in ("missing", "clip_b", "clip_c"):
            with self.assertRaises(ValueError):
                resolve_source_index(clips, 1, bad)

    def test_missing_source_defaults_to_first_clip_but_explicit_null_stays_null(self):
        self.assertEqual(normalize_protection_source({}, 2, "clip_a"), "clip_a")
        self.assertEqual(normalize_protection_source({"protection_source": ""}, 2, "clip_a"), "clip_a")
        self.assertEqual(normalize_protection_source({"protection_source": "clip_b"}, 2, "clip_a"), "clip_b")
        self.assertIsNone(normalize_protection_source({"protection_source": None}, 2, "clip_a"))
        self.assertIsNone(normalize_protection_source({}, 0, "clip_a"))

    def test_cache_mismatch_treats_missing_signature_as_off(self):
        self.assertFalse(protection_cache_mismatch({}, "off"))
        self.assertTrue(protection_cache_mismatch({}, "abc"))
        self.assertFalse(protection_cache_mismatch({"protection_signature": "abc"}, "abc"))
        self.assertTrue(protection_cache_mismatch({"protection_signature": "abc"}, "off"))


class IntegrationContractTests(unittest.TestCase):
    def test_extender_widget_contract(self):
        text = Path("extender.py").read_text(encoding="utf-8")
        for name in (
            "context_protection", "protection_keystone", "protection_capstone",
            "protection_late_step", "protection_noise_strength", "protection_noise_ease",
        ):
            self.assertIn(f'"{name}"', text)

    def test_parser_exposes_protection_source(self):
        text = Path("extender.py").read_text(encoding="utf-8")
        self.assertIn('"protection_source"', text)
        self.assertIn('"protection_signature"', text)

    def test_refine_accepts_protection_context(self):
        text = Path("extender.py").read_text(encoding="utf-8")
        self.assertIn("protection_source_latent", text)
        self.assertIn("make_protection_plan", text)
        self.assertIn("_resize_context_latent_spatial(protection_source_latent", text)
