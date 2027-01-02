# Third-Party Notices

This file supplements `THIRD_PARTY_NOTICE.md`.

## ComfyUI-MiniMaxH3-CLIPCached

Reference:

- https://github.com/Mu5hr00moO/ComfyUI-MiniMaxH3-CLIPCached

Upstream license: MIT. Copyright (c) 2026 Mu5hr00moO.

The `clip_cache/` package vendors the cache engine from this project. The files
`proxy.py`, `fingerprint.py`, `embeddings.py`, `locking.py`, `store.py`,
`serialize.py`, and `encoder_abi.py` keep the upstream MIT license. The
Extender adds `clip_cache_runtime.py` for incoming socket identity and proxy
setup. The original node pack is not required at runtime.

## Geiru Context Suite

Reference:

- https://github.com/roycho87/geiru_context_suite

Upstream license: GPL-3.0.

The Context Protection feature in this project is an independent implementation. It does not copy Geiru Context Suite source code. It uses the same high-level latent-context ideas: Keystone, Capstone, Late Lock, and Context Noise. The H3 Extender implementation is written for its own cache, clip, and sampler model.

## LiteCa feature cache

Reference:

- https://github.com/WASasquatch/liteca-comfyui
- https://github.com/samynhn/LiteCa

Upstream license: Apache-2.0. LiteCa notice: Copyright 2026 Mian-Heng Shan.

The `liteca/` package vendors the LiteCa engine from WASasquatch/liteca-comfyui
(commit `511ca8d`). The files `__init__.py`, `basis.py`, `bindings.py`,
`channel.py`, `correction.py`, `forecast.py`, `hosts.py`, `noise.py`, `run.py`,
and `schedule.py` keep the upstream Apache-2.0 license. `LICENSE` and
`NOTICE.md` are included in `liteca/`. The Extender calls the engine directly
without registering the original node. The original LiteCa node pack is not
required at runtime. No model weights are bundled.
