# ComfyUI MiniMax H3 Extender

A ComfyUI custom node for **MiniMax H3** designed to generate long, continuous video sequences from multiple clips while preserving motion, visual continuity, and audio continuity between generations.

The node combines **Ref2VA conditioning, Motion Context, disk caching, multi-clip generation, image references, audio references, and final video/audio decoding** into a much simpler workflow.

---

### Project status

This is probably the **final feature release** of MiniMax H3 Extender.

Apart from possible bug fixes or compatibility corrections, I do not currently plan to continue active development of this project.

---

### New: CLIP conditioning disk cache

The Extender can cache MiniMax H3 CLIP conditioning on disk for the CLIP input wired to the Extender. A cache hit returns the stored conditioning without running the CLIP encode call.

- The Extender uses the CLIP input connected to its `clip` socket. Use the **Enable CLIP cache** checkbox below the toolbar to turn the cache on or off. It is off by default, and old workflows restore it as off.
- A cache hit skips the CLIP encode call for the incoming text encoder.
- Cache keys include the prompt, encoder-visible reference and keyframe inputs, prompt embeddings, the incoming encoder file identity, and ComfyUI encoder code.
- Seed, sampler, steps, LoRA, guides, and raw audio waveform do not invalidate the CLIP cache.
- Changing the incoming text encoder invalidates generated clip caches. The toggle is disabled while RENDER is OPSD, and OPSD Ref2VA bypasses the CLIP cache.
- Manifests from earlier builds migrate by their recorded encoder fields. A matching encoder keeps the generated chain. The chain resets only when the encoder really changes.
- The cache cannot identify a custom or patched CLIP input. It stays off for that run and logs a warning.
- Cache files are stored in `cache/clip_cache`. The cache engine is vendored under `clip_cache/` with its MIT license; the original CLIP-Cached node pack is not required.

---

### New: LiteCa feature cache toggle

The Extender can accelerate MiniMax H3 sampling with LiteCa feature caching. Use the **Enable LiteCa** checkbox beside **Enable CLIP cache**. It is off by default, and old workflows restore it as off.

- LiteCa applies inside the Extender after per-clip LoRA, OPSD, protection, and other model patches. It runs on the final model for each sampling call, including refine passes.
- The Extender uses the LiteCa `balanced` speed preset. It runs a warmup, caches full-step features, and forecasts skipped steps from the cached features.
- LiteCa works in FL2VA, Ref2VA Motion ON, and Ref2VA Motion OFF. It remains available in RENDER: OPSD.
- Changing this checkbox does not preserve identical output. Compare renders with LiteCa off and on before you use it for final output.
- The engine is vendored under `liteca/` with its Apache-2.0 license and NOTICE. No separate LiteCa node pack is required at runtime, and no new dependencies are needed.
- Use one LiteCa layer per sampling run. The Extender handles this internally and does not require a LiteCa node in the workflow.

---

### 🚀 New: CodecOPSD render path (optional)

Ref2VA can now render through **CodecOPSD** instead of the standard sampling path.

A new **RENDER** button sits to the right of **MODE** in the Extender toolbar. It is enabled only in REF2VA and greyed out in FL2VA. It switches between two positions:

- **RENDER: NORMAL** — the default path, unchanged.
- **RENDER: OPSD** — samples with the [H3 CodecOPSD Reference to Video](https://github.com/DrakenZA/ComfyUI-H3-CodecOPSD) implementation.

OPSD prunes reference tokens with the CodecOPSD adapter before sampling, so reference-heavy clips cost less. It keeps the Extender's own references, prompts, Motion Context, refine, preview, and cache handling.

- OPSD clips use a separate cache chain. Both chains stay on disk. Switching back to NORMAL restores the normal chain if one exists. Clips from one path are never reused by the other.
- Switching the render path clears validation in memory, because the output changes. The target chain restores its own validation state.
- OPSD bypasses the CLIP conditioning cache. The **Enable CLIP cache** checkbox is disabled while RENDER is OPSD. **Enable LiteCa** stays available.
- The adapter settings are fixed: `codecopsd_minimax_h3_ref2va.safetensors`, strength `1.0`, video drop `0.70`, Qwen prune on, image prune on.
- If the adapter file or the CodecOPSD node pack is missing, the run stops before sampling with a message that names the expected file.

---

### 🚀 New: v3.2.1 — a drift anchor that survives a forward chain

Context Protection only stopped colour drift while its keystone pointed at
**Clip 1**. The default source is Clip 1 again for clip 2 and later, and every
new or inserted clip starts on Clip 1.

When a card deliberately picks **Previous**, that clip's first frame is already
in the held head, so it anchors nothing. The keystone now uses **Clip 1's** first
latent instead, and the panel shows `⚠ no drift anchor` when a card has no
anchor at all. The protection signature records the anchor, so caches written
before this change re-render once.

Final Decode also matches the seam's **colour**, not only its brightness. The
old pass compared luma only, so a 4 % red/blue split passed it untouched and the
cut stayed visible. A luma-normalised per-channel gain (limit 6 %, strength
0.85) now removes it. Clip caches stay valid: only Final Decode needs to rerun.

### 🛠️ New: v3.2.4 — Context Protection keeps the packed layout in step

Pointing a clip at an earlier source keeps the **capstone**, so the clip that
reaches the model is longer. That changed the packed layout's signature, the
model rebuilt a full layout from every keyframe and reference, and a compacting
patch such as CodecOPSD had already shortened those rows. Sampling then died with
`shape mismatch ... cannot be broadcast` (`reference tokens 2688 -> 1023`).

Context Protection now grows the layout by exactly the capstone's rows before the
step, so the signature stays valid and the compaction is preserved. It also
rebuilds the layout and condition lists from one source when no compacting patch
is active, pads a keyframe latent that is off the 2×2 grid, corrects reference
metadata from the tensor, and never touches a layout another patch compacted. A
keyframe larger than the target raises a clear error. An empty protection source
is treated as "off".

---

### 🚀 New: v3.2.0 — Context protection upgrades

Context protection gained three opt-in options, taken from a study of the
[Geiru Context Suite](https://github.com/roycho87/geiru_context_suite):

- **`protection_noise_fade`** — the held-context curve: `auto`, `linear`, `ease`
  or `ethanfel`. `ethanfel` rebuilds the ramp on every sampler step, with a
  4-step taper to the join scaled by the sigma drop.
- **`protection_audio_feather`** — a half-cosine release over N held audio steps.
  The sound hands over to the sampler instead of stopping dead at the join.
- **`protection_late_lock_slots`** — whether Late Lock owns `both` slots, the
  `capstone` only, or the `keystone` only.

The defaults (`auto`, `0`, `both`) reproduce the previous output exactly.
`auto` reads the old `protection_noise_ease` switch.

Two defects are fixed in the same pass: `restore_samples` returned the restored
audio only for nested sample containers, and one mask test expected the wrong
value at the join.

Full explanation and the Geiru comparison: [docs/CONTEXT_PROTECTION.md](docs/CONTEXT_PROTECTION.md).

---

### 🚀 New: v3.1.3 — STEPPEREFINE refine mode

A second refine button, **STEPPEREFINE**, now sits right after **REFINE** in the Extender toolbar.

- **REFINE** upscales the H3 latent before sampling and runs a second H3 refine pass.
- **STEPPEREFINE** skips that second H3 pass. It doubles the video latent with one **Steppe** generative upscale pass (2x), keeps the first-pass audio unchanged, and the Final Decode reads the result directly.

Press **STEPPEREFINE** to open its own **STEPPEREFINE SETTINGS** panel:

- `steppe_model` — `4step` (distilled, the default) or `base` (30 steps, much slower). Missing model files download once from Hugging Face.
- `steppe_steps` — `0` = model default: 4 for `4step` (1-4 supported) and 30 for `base`.
- `steppe_guidance` — `1.0` = off.
- `steppe_hff` — target detail, `0`-`1`. `-1` = no hff.

The mode is always 2x. The REFINE scale, steps, denoise and upscaler do not apply. The two buttons are exclusive. Changing either, or any Steppe setting, invalidates generated clips.

STEPPEREFINE needs the [ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe) node pack (1.4.1 or later) and the model in `models/latent_upscale_models`.

Steppe reports its progress in the console. One line prints per step, for example `Steppe 4step (distilled): step 2/4`. A summary prints when the pass ends: `upscale done in 96.5 s (2 steps, 48.2 s/step; model load 3.0 s)`.

Each cached clip now also stores its **base 1x latent** (about 17 MB). Clip 2 and later read that latent as Motion Context. Before v3.1.2 the context came from the upscaled latent, resized back to 1x. That round trip lost about 17% of the detail, so the next clip came out softer than the first. A clip cached by an older build has no stored base latent. Re-render Clip 1 once to store it; until then the old resize is used.

v3.1.3 fixes a data-loss bug in that cache. The progressive preview writer cut the file at the end of the refined audio, which is exactly where the base latent starts. It then wrote the preview mp4 over the stored latent. Clip 2 read those bytes as Motion Context, produced an all-NaN latent, and Final Decode failed with `Input contains (near) NaN/+-Inf`. Now three guards apply:

1. The payload end includes the base latent bytes.
2. A stored end can never fall below the real payload end.
3. A damaged or truncated base latent is ignored.

A damaged clip falls back to the old resize. Delete the chain, or uncheck **Validated** on Clip 1 and render it again, to get a clean base latent.

Two output fixes come with this release:

- **Filename tokens now expand.** The Final Decode builds its own filenames, so `%date:yyyy-MM-dd%` used to stay literal. It now expands `%date:...%` and `%time:...%`, and a prefix with a slash creates that subfolder.
- **A locked output file no longer aborts a run.** In `clip_by_clip`, if the previous autosave is still open in a player, the video goes to the next free numbered name instead of failing with `WinError 5`.

---

### 🚀 New: v3.0.5 — Latent Refine / Upscale

A new optional **Latent Refine / Upscale** mode is now available, inspired by the latent refine work introduced in **PR #83**.

When enabled, each clip is generated normally, then its latent is upscaled and passed through a second H3 refine pass before continuing through the Extender’s existing cache, Motion Context, preview and export pipeline.

There is no separate draft/refine workflow: the refined result becomes the clip’s final result directly.

For a faster path that skips the second H3 pass, see **STEPPEREFINE** above. It doubles the clip with one Steppe pass and keeps the first-pass audio unchanged.

Refine settings include:
- **Scale Factor**
- **Refine Steps**
- **Refine Denoise**
- **Upscaler** — `learned` (default, the 3D conv latent upscaler) or `trilinear` (interpolates the latent directly, skipping the model pass; faster and lighter on VRAM, but softer, so raise Refine Denoise to about 0.35–0.40)
- automatic display of the resulting final video resolution

The same H3 model is reused for both passes, and the required latent upscaler model is downloaded automatically on first use. The `trilinear` upscaler needs no model download.

---

## 🆕 v2.9.0 — Continue an Existing Video

MiniMax H3 Extender can now continue from an existing video.

- Connect a video to the new optional `continue_existing_video` input.
- The source becomes a locked **Clip 0** and is automatically included at the beginning of the preview and final export.
- Clip 0 can be resized directly from its card using **Original**, **Auto / MP**, or **Manual** working resolution.
- The source video is normalized to the Extender working format without modifying the original file.
- The final frames of Clip 0 are used as the visual context for the first generated clip.
- **Choose Ref** lets you pick any frame from the source video and use it as a normal `<Picture N>` reference, useful for preserving character identity when the end of the source video does not show the subject clearly.
- Existing Motion Context behavior between generated clips remains unchanged.

This makes it possible to take an existing video and continue building it directly inside the Extender.

---

## 🆕 v2.8.0 — Optional individual Full Batch clip export

Full Batch can now optionally save each final clip as a separate video file using the new **Save Individual Clips** option in **Final Decode / Preview**.

The option is disabled by default, so the existing Full Batch workflow remains unchanged unless explicitly enabled.

When enabled, individual clips are exported only after all normal processing is complete. They use the same final video segments as the assembled output, including seam correction, per-clip color adjustments and FL2VA visible-frame trimming/handoffs.

Audio is captured during the same final PCM assembly pass used for the complete video, so no additional audio reconstruction pass is required.

No additional sampling or VideoVAE decode is introduced. Individual video streams are reused with stream-copy and saved in a dedicated folder beside the final assembled video.

Supported in:
- Ref2VA Motion ON
- Ref2VA Motion OFF
- FL2VA

---

## 🆕 v2.7.7 — Full Batch Autosave

- Optional automatic `.ext` project save after a successful **Full Batch**
- Supports **Ref2VA Motion ON/OFF** and **FL2VA**
- Preserves the **actual generation seed** and project settings
- Clip-by-Clip behavior remains unchanged

---

### 🆕 v2.7.5 — New Project button

Added a new **New Project** button to quickly start from a completely clean state.

It clears all current project data and cached references, removes prompts, resets the timeline to a single empty clip, and wipes previous computed/validated state — while keeping all global node settings unchanged.

Useful when switching to a completely different project and helps prevent old references or cached project data from carrying over into the next generation.

---

### 🆕 Motion Context OFF

Ref2VA now includes a **Motion Context ON/OFF** option.

With **Motion Context OFF**, clips are fully independent from each other. This means you can **insert, rerender, or invalidate any clip without invalidating the clips before or after it**, making random-access editing much more flexible.

The trade-off is that there is **no continuity between clips**: each clip is generated as a separate shot, so characters, framing, camera position, motion, and scene composition are not automatically carried over from one clip to the next.

Use **Motion Context ON** when you want continuous multi-clip motion and seamless progression, and **Motion Context OFF** when you prefer independent shots and easier editing.

---

### 🆕 Per-Clip Motion Context

Inside a **Motion Context ON** timeline, every card now has its own **MOTION: ON / MOTION: OFF** button in the card footer.

- **MOTION: ON** means the clip continues the previous clip. The previous tail supplies the keyframe and audio context, and the overlap frames are trimmed.
- **MOTION: OFF** means the clip is an independent shot. Nothing from the previous clip reaches the sampler: no latent tail, no keyframe anchors and no audio tail. The clip starts fully fresh.
- Card 1 has no previous clip, so its button stays disabled.
- After a **MOTION: OFF** clip, the next **MOTION: ON** clip continues from that clip.
- The flag is saved in the workflow and in the `.ext` project file.

The global **MOTION: ON/OFF** toolbar button still selects the engine. Per-clip Motion requires the global button to be **ON**.

An OFF clip stays in the same causal chain. It does not get random-access editing. Changing the flag does not change any Validated checkbox. A Validated clip keeps its disk cache until you uncheck Validated.

The seam before an OFF clip is a real cut. The node decodes that clip on its own, so the pair decoder does not blend exposure or colour across the boundary. This is expected: the shot is independent.

H3 ref2va always places the reference picture on the timeline just before frame 0 of the target. An OFF clip therefore opens on a short hold of the reference image, then hard-cuts into the real shot. The node measures that hold on the decoded clip and removes it. The measured length varies per clip, so it is detected rather than fixed. The removed frames are dropped from the video and the audio together, so A/V stay aligned, and the clip stays a hard cut from its neighbour.

---

### 🆕 Per-Clip Local References

Ref2VA clips can now use their own **local Picture, Video and Audio references** in addition to the existing global references.

Each clip gets a compact **Refs** panel where local references can be added, removed and previewed without cluttering the main card UI.

Local references use the normal H3 slot numbering and share the same limits as global references:

- up to **9 Pictures**
- up to **3 Videos**
- up to **3 Audio references**

Global references remain global exactly as before. Local references simply use the next available slots for that clip.

If a slot is already used locally, the matching global slot is automatically reserved to avoid conflicts. References coming from a Ref Pack are also handled safely without remapping or blocking generation.

Local Pictures can be edited with the same image editor as global references, and local Video/Audio references include compact preview players directly inside the Refs panel.

All local references are fully included in **Project Save/Load**, so they are restored automatically with the project.

---

### 🆕 Full Batch: Interrupt, Save & Resume

Full Batch workflows are now much safer and easier to manage.

You can interrupt a long Full Batch, keep the clips that are already computed, save the project, close ComfyUI, reload it later, and resume from where you stopped without losing completed work.

This also works with project Save/Load, so long generations can now be split across multiple sessions instead of needing to finish in one run.

Available for both **Ref2VA** and **FL2VA**.

---

## 🆕 News — Dynamic FL2VA Guides & Native VIDEO Output

### 🎯 Dynamic Image Guides for FL2VA
FL2VA clips can now use up to **3 independent image guides**, each placed at an exact `frame_idx`.

This is based on ComfyUI's native **MiniMaxH3AddGuide** support introduced in PR [#15439](https://github.com/Comfy-Org/ComfyUI/pull/15439).

You can now build a real visual timeline inside a single generation:

`First → Guide 1 → Guide 2 → Guide 3 → Last`

MiniMax H3 automatically generates the transitions between these visual anchors, opening the door to controlled transformations, pose changes, camera evolution, action staging and much more.

### 🎬 Native VIDEO Output
The **Final Decode / Preview** node now exposes a native ComfyUI `VIDEO` output.

This makes it possible to connect the final result directly to compatible video nodes such as upscalers, post-processing pipelines and video encoders, without having to reload the generated MP4 manually.

---

## 🚀 MiniMax H3 Extender 2.0.0

Version **2.0.0** is now available!

This release introduces **FL2VA support**

It also includes major **speed and memory optimizations**, with reduced RAM/VRAM usage, faster continuity handling, smoother preview behavior, and improved performance on longer projects.

Project save/load, preview restoration, clip continuity, and overall stability have also been improved.

**MiniMax H3 Extender 2.0.0** is now the new base for the project.

Thanks to everyone testing, reporting issues, and helping improve the extension ❤️

---

## 🎛️ New — Per-Clip LoRAs

Each clip card can now use its own LoRA.

- choose a LoRA directly inside the clip card
- set its strength per clip
- add multiple LoRAs to the same clip
- LoRA rows grow automatically as needed
- remove a LoRA and the list compacts automatically
- clips without LoRAs continue to use the incoming model unchanged
- global LoRAs applied before the Extender still work as before
- per-clip LoRA choices are saved with the project

This makes it possible to change style, motion or behavior from one clip to another while keeping the Extender’s normal continuity workflow.

---
## 🎬 New — Video & Audio References for MiniMax H3

The Extender now supports **MiniMax H3 video references** directly inside the workflow.

You can now use external video frames as `<Video N>` references, combine them with image references, and optionally attach the matching video audio for motion, timing, camera behavior and lip-sync guidance.

### What’s new

- up to **3 video references**
- up to **3 matching video-audio references**
- up to **3 standalone audio references**
- `<Video 1>`, `<Video 2>`, `<Video 3>` support in prompts
- stable logical video slots with no automatic remapping
- dynamic AV inputs in the node UI
- optional paired `ref_video_audio_N` inputs
- long standalone audio references are automatically sliced along the clip timeline
- video soundtracks are cropped to the effective reference-video duration
- reference-video inputs are automatically aligned to H3’s required `17k+5` frame structure
- external Prompt Pack and Reference Pack sockets remain at the bottom of the node

### Automatic FPS correction

MiniMax H3 expects reference-video frames at **24 fps**, but real source videos can be 23.976, 25, 30, 45, 50, 60 fps, etc.

The Extender now accepts the original source FPS through:

- `ref_video_fps_1`
- `ref_video_fps_2`
- `ref_video_fps_3`

The reference-video frame batch is then automatically **resampled to 24 fps while preserving the original duration** before it is sent to H3.

This fixes cases where the end of a reference video appeared to be missing because a non-24-fps image batch was previously interpreted as if it were already 24 fps.

Typical workflow:

~~~text
Load Video
   ↓
Get Video Components
   ├── images → ref_video_1
   ├── fps    → ref_video_fps_1
   └── audio  → ref_video_audio_1
~~~

### Character replacement

Video references can be combined with image references for workflows such as:

- character replacement
- motion transfer
- pose and body-performance transfer
- camera-motion transfer
- timing preservation
- lip-sync guidance from the original video audio

For example:

- `<Picture 1>` defines the new character identity
- `<Video 1>` provides the original performance, timing and camera behavior
- `ref_video_audio_1` provides the matching audio reference

This keeps the Extender’s existing internal image-reference system fully intact while adding proper H3 Ref2VA video/audio support.


**Added support for an external prompt pack through the new MiniMax H3 Prompt Pack Bridge node.**

## Reference Pack Bridge

A new node **MiniMax H3 Reference Pack Bridge** has been added.

This allows external ComfyUI `IMAGE` outputs to be injected directly into the Extender’s existing internal reference slots, while keeping the current internal reference system fully intact.

You can now mix both approaches in the same workflow:

- internal references loaded with the Extender
- external references coming from `Load Image`, crop/resize nodes, video frames, Kontext-style preprocessing, or any other `IMAGE` source
- each external input maps directly to its matching `<Picture N>` slot
- empty external slots leave the existing internal reference untouched
- reference indices are never compacted or remapped
- once imported, the external image becomes a normal internal reference with thumbnail, project persistence and Save/Load compatibility
- disconnecting the external input does not remove the imported internal reference
- unchanged external images are not rewritten on every run

The Bridge is optional and does not replace the current reference workflow. It simply adds a flexible external entry point for advanced ComfyUI pipelines.

### 🎬 Save Preview

The **Final Decode / Preview** node now includes a dedicated **Save Preview** button.

It saves the currently assembled Extender preview exactly as shown, including:

- seam handling
- assembled audio
- per-clip color corrections
- ComfyUI workflow metadata
- ComfyUI prompt metadata

The saved MP4 can be dragged back into ComfyUI to restore the workflow.

### 🎨 Real-Time Per-Clip Color Editor

Each generated clip now has its own **color editor**, accessible directly from the clip card with the `🎨` button.

You can adjust:

- Saturation
- Contrast
- Brightness

The editor provides a **live looping preview around the selected clip**, including a short part of the previous and next clips, making it much easier to visually match colors between continuations.

Corrections are:

- stored independently for every clip
- editable again at any time
- non-destructive
- preserved in `.ext` Save/Load projects
- automatically included in Preview, Full Batch and Save Preview

Color correction is applied only to the decoded video and **does not modify Motion Context, latent data or clip validation**.

A small `✓` next to the palette indicates that a clip has an active color correction.

### 🧪 Image Color Match

The Extender can color match every generated clip against a reference image.

The node has an additional input pin named **color_match_image**.

Wire an image into that pin. The color match options then become available:

- **color_match_space** - LAB (default), YCbCr, RGB, LUV, YUV or XYZ
- **color_match_factor** - blend amount, 0.0 to 1.0, default 1.0
- **color_match_process_clip0** - also match the Clip 0 continuation source

The three rows appear directly under the `color_match_image` pin, with a left indent.
The indent shows that the rows belong to that pin.

Rules:

1. The options stay hidden while the pin is empty.
2. `color_match_process_clip0` appears only when a Clip 0 video is attached.
3. The match always uses the default GPU (device 0). A CPU is used only when the machine has no CUDA device. The reference statistics are always computed on the CPU.
4. The `device` and `reference_mask` options of the original node are not exposed.
5. `color_match_space` falls back to LAB when a saved workflow carries no value for it.

What the match does:

- The match is applied before the images are combined for the video compression.
- The match runs inside the final encode of each clip.
- The live preview, and the preview file that the node writes into the output folder, show the match too.
- The per-clip Saturation / Contrast / Brightness corrections apply on top of the match.
- Clip 0 is matched only when `color_match_process_clip0` is ON.
- Toggling `color_match_process_clip0` never invalidates a generated clip.

The `RGB` space needs no extra library. The other spaces need `kornia`. ComfyUI already installs `kornia`.

Matched preview:

- The node writes the matched preview of each clip to `<cache>.preview.match/preview_<index>_<match signature>.mp4`.
- The match signature is part of the file name. A change of space, factor, reference image or the Clip 0 switch builds new files. Old files are never shown again.
- The Clip 0 preview is matched only when `color_match_process_clip0` is ON.
- The node rebuilds a missing matched preview from the neutral preview clip of that clip. No VAE work is needed.
- Clip 0 keeps its original colors while `color_match_process_clip0` is OFF.
- The node does not rewrite the append-only cache body. That body stays neutral.
- The final export always carries the match. The node assembles it from the matched final sidecars.
- The first run after an update rebuilds the preview one time. Later runs reuse the files.

Console messages:

The node reports every match step on the ComfyUI console. Each step writes one `start` line and one `stop` line.

```text
[H3 Extender] Image Color Match: start (clip final encode target=ref2va_0002.mp4 space=LAB factor=1.00 frames=374 device=cuda:0)
[H3 Extender] Image Color Match: stop (clip final encode target=ref2va_0002.mp4)
```

The `device` field shows the accelerator in use. It reads `cuda:0` on a GPU machine. A `cpu` value means the machine has no CUDA device.

Tests:

`tests/test_color_match.py`, `tests/test_color_match_preview.py` and `tests/test_color_match_device.py` cover the match, the matched preview files and the device selection. Run a file with `python tests/<file>.py`. These modules cannot be imported outside ComfyUI, so each test loads only the functions that it exercises.

### Context Protection

Context Protection reduces color drift at clip boundaries. It is available only for **Ref2VA with Motion Context ON**. It is latent-only. It does not correct LAB or RGB color.

The feature is off by default. Enable `context_protection`, then choose an earlier clip in each card's source menu. The default source for clip 2 and later is the first clip. Clip 1 and Motion Context OFF clips do not use protection.

The six controls map to these operations:

1. `protection_keystone` copies the source clip's first video latent into the oldest held slot. When the source is the previous clip, that frame is already held, so the keystone uses **clip 1's** first latent instead.
2. `protection_capstone` adds the source clip's end-aligned latent block during late sampling.
3. `protection_late_step` sets the zero-based sampler step for Late Lock and Capstone.
4. `protection_noise_strength` sets the maximum Context Noise mask weight.
5. `protection_noise_ease` uses quadratic decay toward the newest held slot.
6. `context_protection` is the master switch.

`protection_source` stores a stable earlier clip ID. Reordering a clip never remaps that ID. An invalid, current, or future source fails before sampling.

Changing a protection setting invalidates cache from the first affected clip. Validated clips stay immutable. When a validated clip does not match the current protection settings, reuse stops at that clip and the node logs a warning. Uncheck Validated to apply the change.

Protection applies to the base pass and to the Refine pass. Each segment stores `protection_source` and `protection_signature`.

Manual acceptance:

1. Use a three-clip Ref2VA project with Motion Context ON and Context Protection ON.
2. Set Clip 2 and Clip 3 to use Clip 1.
3. Compare the boundaries with protection off and on.
4. Confirm Clip 1 and Motion OFF output does not change.
5. Confirm a current-clip or reordered invalid source fails before sampling.
6. Confirm a changed signature rerenders from the first affected clip.
7. Confirm Refine output keeps the same protection and restores the held prefix.

### ⚡ Full Batch Integration

Full Batch correctly preserves and applies all previously configured clip corrections during final assembly.

You can therefore:

1. Generate several clips
2. Color-correct individual clips
3. Continue generating additional clips
4. Run Full Batch
5. Obtain the complete sequence with all previous adjustments preserved

### 💾 Save / Load Project

Per-clip color adjustments are stored inside `.ext` projects.

Loading a project restores the clip settings and color correction state, allowing you to continue exactly where you stopped.

- **Internal reference manager**

  - Add thumb editor.
  - Up to 9 image references can now be loaded directly inside the Extender.
  - No external `Load Image` nodes are required anymore.
  - References are shown as thumbnails directly in the node.
  - Reference slots stay fixed, so prompt numbering remains stable.
  - Double-click a thumbnail to view it larger.

- **Portable `.ext` projects**
  - `Save Project` now embeds the actual reference images inside the project archive.
  - `Load Project` restores prompts, refs, validation state, cache, preview and resolution settings.
  - A saved project can therefore be reopened on another machine without needing the original image files.

- **Named clip cards**
  - Each clip card can now have its own optional name, making long sequences much easier to organize.

- **Improved audio joins** (work in progress)
  - Audio is now rebuilt from PCM and encoded only once at the end instead of concatenating separate AAC streams.
  - Additional gain matching, declicking and smooth entry ramps reduce audible bumps between clips.

---

https://github.com/user-attachments/assets/a18cc6a5-2340-474e-9d3b-b784cd41584a

<img width="987" height="922" alt="Capture d&#39;écran 2026-08-31 010245" src="https://github.com/user-attachments/assets/62cf39ce-5ec4-4a69-b472-3fbafa18cb81" />


<img width="1836" height="945" alt="Capture d&#39;écran 2026-08-29 141350" src="https://github.com/user-attachments/assets/490497ef-93a0-4442-89be-fc5589491c2f" />


<img width="2307" height="1028" alt="image" src="https://github.com/user-attachments/assets/c1126ae8-2d4b-416c-a8c2-b839cd4c6b15" />


<img width="2376" height="1163" alt="Capture d&#39;écran 2026-08-20 062155" src="https://github.com/user-attachments/assets/072885ca-8faa-4d58-b525-4b12d57fe75c" />


<img width="1860" height="691" alt="image" src="https://github.com/user-attachments/assets/9f2354a4-d8b7-485d-904f-76481e8fba15" />


<img width="2048" height="1103" alt="image" src="https://github.com/user-attachments/assets/f67ba34a-5b8a-4d3b-9c18-d6314db2c873" />


<img width="2091" height="948" alt="image" src="https://github.com/user-attachments/assets/905dcd01-09f8-4dfe-9d20-2f949637f938" />


<img width="2557" height="1212" alt="Capture d&#39;écran 2026-08-15 083401" src="https://github.com/user-attachments/assets/99ca1fc4-d8b9-4662-a869-1fa06e5e58e1" />

## Keeping References Consistent Across Clips

When using image references, it is strongly recommended to place a `subject_definitions` block at the **beginning of every clip prompt**.

This helps MiniMax H3 keep the same subjects, identities, clothing, visual roles and even the environment associated with a reference image from one clip to the next.

### Example

> **subject_definitions:**  
> `<Picture 1>` is the reference image defining the exact visual appearance, identity, face, hairstyle, body proportions, clothing, accessories, and overall look of `<Subject 1>`, as well as the established environment and visual context of the scene.  
> `<Picture 2>` is the reference image defining the exact visual appearance, identity, face, hairstyle, body proportions, clothing, accessories, and overall look of `<Subject 2>`.  
> `<Subject 1>` is the exact same woman shown in `<Picture 1>`.  
> `<Subject 2>` is her friend, the exact same woman shown in `<Picture 2>`.  
> `<Subject 3>` is the same street environment and scene context established in `<Picture 1>`.

Place this `subject_definitions` block at the **very beginning of every clip prompt**.

The important point is that a reference image does not have to represent only a character.

A reference can also define the **environment, location or visual context** of the sequence.

In the example above:

- `<Picture 1>` defines the appearance of `<Subject 1>`
- `<Picture 2>` defines the appearance of `<Subject 2>`
- `<Picture 1>` also defines the street environment used as `<Subject 3>`

So the same reference image can be used both to preserve a character **and** to preserve the environment established by that image.

Repeating these definitions at the beginning of each clip prompt helps MiniMax H3 maintain the intended reference roles throughout the entire sequence.

---

## Features

- Multi-clip MiniMax H3 generation
- Continuous Motion Context between clips
- Video and audio latent continuity
- Disk-based latent cache
- Clip-by-clip generation workflow
- Full batch generation mode
- Per-clip prompt
- Per-clip seed
- Seed modes:
  - Randomize
  - Fixed
  - Increment
  - Decrement
- Per-clip duration
- Clip validation system
- Dynamic image reference inputs
- Up to **9 image references**
- Optional **audio reference**
- Shared references automatically applied to all clips
- Native MiniMax H3 Ref2VA conditioning
- Optional CodecOPSD render path for Ref2VA
- Native ComfyUI sampling progress
- Final video preview
- Final video + audio export
- Seam correction between generated clips
- Audio seam correction / declick
- H.264, H.265 / HEVC and FFV1 export
- Persistent disk cache allowing generation to be resumed

---
# Clip Validation

Each clip has a **Validated** checkbox.

The validation system allows you to progressively build a long sequence without regenerating clips that have already been accepted.

When a clip is validated:

- its generated latent remains stored in the disk cache;
- the clip is locked and reused directly;
- it becomes the Motion Context source for the next clip;
- it will not be sampled again while it remains valid.

A typical workflow is:

    Clip 1 → Generate
    Clip 1 → Validate

    Clip 2 → Generate
    Clip 2 → Retry if needed
    Clip 2 → Validate

    Clip 3 → Generate
    Clip 3 → Retry if needed
    Clip 3 → Validate

This makes it possible to build a sequence one clip at a time while preserving all previously accepted generations.

Validation always forms a continuous chain from the beginning of the sequence.

For example:

    Clip 1 ✅
    Clip 2 ✅
    Clip 3 ⬜
    Clip 4 ⬜

If an earlier clip is unvalidated, every clip after it is automatically unvalidated as well, because each continuation depends on the previous generated clip.

Changing a generation parameter also invalidates the sequence when necessary. This includes changes to:

- prompt
- seed
- duration
- model
- sampling settings
- image references
- audio reference
- Motion Context settings

The affected clip and all dependent clips after it must then be regenerated.

In **clip_by_clip** mode, the Extender works on the first unvalidated clip in the sequence.

The intended workflow is therefore:

    Generate → Preview → Retry if needed → Validate → Continue

This allows long MiniMax H3 sequences to be created progressively without repeatedly regenerating clips that are already approved.

---

# Installation

## ComfyUI Manager

Search for:

    MiniMax H3 Extender

and install it directly from ComfyUI Manager.

## Manual Installation

Open a terminal in:

    ComfyUI/custom_nodes/

Then run:

    git clone https://github.com/tritant/ComfyUI_MiniMax_H3_Extender.git

Restart ComfyUI after installation.

### Optional: CodecOPSD render path

Ref2VA can render through CodecOPSD. This path is optional. NORMAL stays the default.

1. Install the [ComfyUI-H3-CodecOPSD](https://github.com/DrakenZA/ComfyUI-H3-CodecOPSD) node pack and its requirements.
2. Put `codecopsd_minimax_h3_ref2va.safetensors` in `ComfyUI/models/loras/h3/`, or in the `h3` folder of your configured LoRA path.
3. Restart ComfyUI.
4. In the Extender, select REF2VA, then click **RENDER: NORMAL** to switch to **RENDER: OPSD**.

OPSD keeps its own clip cache chain beside the normal chain. Switching back to NORMAL restores the normal chain if it exists. OPSD bypasses the CLIP conditioning cache, so the **Enable CLIP cache** checkbox is disabled while OPSD is active. **Enable LiteCa** stays available.

If the adapter is missing, the node reports the expected full path before it starts sampling.

### Optional: LiteCa feature cache

LiteCa is included in this fork. It does not need a separate node pack.

1. Connect the H3 model, CLIP, and references as usual.
2. Enable **Enable LiteCa** beside **Enable CLIP cache**.
3. Run the workflow. LiteCa applies after all Extender model patches.
4. Compare a render with LiteCa off and on before final output.

LiteCa uses the vendored `balanced` schedule. It is available in RENDER: NORMAL and RENDER: OPSD.

### ℹ️ About the old Disk Join nodes

The old low-level **Motion Context Disk Join** workflow is now considered **deprecated** and is no longer actively maintained.

New workflows should use the main **MiniMax H3 Extender** node, which now handles cache management, references, trimming, validation, preview, seam correction, project Save/Load, color correction and final assembly internally.

---

Thanks again to everyone testing the node and reporting edge cases.

The Extender is becoming much more comfortable to use for long H3 sequences.
