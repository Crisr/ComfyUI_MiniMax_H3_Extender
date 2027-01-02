# Notice

LiteCa Feature Cache for ComfyUI ports feature caching from **LiteCa: Memory-Efficient Feature
Caching for Diffusion Acceleration** (arXiv 2612.06318), Mian-Heng Shan, Cheng-De Fan, Cheng-Yu
Yang, Cheng-Kuan Lin, Yu-Chee Tseng, Yu-Lun Liu.

- Upstream: <https://github.com/samynhn/LiteCa>
- Taken at commit `1dc8211c685fe6e179313e502573eb12b397dfa5` (2026-12-04)
- Licence: Apache-2.0, in `LICENSE`
- Upstream notice: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration.
  Copyright 2026 Mian-Heng Shan.

## Taken from upstream

| File | Upstream path | Changed |
|---|---|---|
| `liteca/forecast.py` | `src/liteca/forecasters/`, `src/liteca/core/forecast.py` | The Taylor, Hermite, average and reuse series, kept as scalar weights over the cached steps |
| `liteca/basis.py` | `src/liteca/core/precision.py`, `src/liteca/core/basis.py` | The pooled temporal gate factorisation, with the generic basis's test for a direction without energy |
| `liteca/correction.py` | `src/liteca/core/solver.py`, `src/liteca/core/calibration.py`, `src/liteca/core/rank_policy.py`, `src/liteca/bindings/readout.py` | The box ridge solve, nested prefix fits, rank selection and the norm tangent, as plain functions |
| `liteca/schedule.py` | `src/liteca/schedules/fixed.py`, `src/liteca/schedules/manual.py` | The fixed and listed schedules, as sets of step indices; the fixed schedule always samples the last step in full. The speeds, planned from a run's step count, are new |
| `liteca/hosts.py` | `src/liteca/schedules/cgtaylor.py`, `dicache.py`, `rcs.py`, `teacache.py`, `seacache.py` | The five host schedules as classes over one watched tensor; SeaCache's filter also runs per frame of a clip |

## Written for ComfyUI

`liteca/run.py`, `liteca/bindings.py`, `liteca/channel.py`, `nodes.py` and `web/liteca.js` are
new: the ComfyUI sampler wrappers, the block patches, the feature hooks, the node, its panel, and
the gate layouts of ComfyUI's MiniMax H3, Qwen-Image, FLUX.1, FLUX.2, HunyuanVideo and Wan.
Upstream's ComfyUI backend, its Diffusers backend and its per-model adapters are not used.
Upstream's SenCache schedule is not taken: it reads a sensitivity profile file its authors
measured for one Wan model.

These files first shipped in [WAS Node Suite](https://github.com/WASasquatch/was-node-suite-comfyui)
as **LiteCa Feature Cache**.

**No weights are bundled.**
