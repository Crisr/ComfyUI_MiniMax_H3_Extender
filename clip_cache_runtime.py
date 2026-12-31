"""H3 Extender glue for the vendored MiniMax H3 CLIP conditioning cache."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent / "cache" / "clip_cache"

_LOG = logging.getLogger(__name__)


def _enabled(value):
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _relative_encoder_name(path):
    try:
        import folder_paths
    except Exception:
        return None
    try:
        roots = folder_paths.get_folder_paths("text_encoders")
    except Exception:
        return None
    for root in roots or []:
        try:
            root_abs = os.path.abspath(os.fspath(root))
            if os.path.commonpath([path, root_abs]) == root_abs:
                return os.path.relpath(path, root_abs).replace(os.sep, "/")
        except (TypeError, ValueError, OSError):
            continue
    return None


def _clip_file_records(clip):
    patcher = getattr(clip, "patcher", None)
    init = getattr(patcher, "cached_patcher_init", None)
    if not isinstance(init, (tuple, list)) or len(init) < 2:
        return None
    args = init[1]
    if not isinstance(args, (tuple, list)) or not args:
        return None
    raw_paths = args[0]
    if isinstance(raw_paths, (str, os.PathLike)):
        raw_paths = [raw_paths]
    if not isinstance(raw_paths, (tuple, list)) or not raw_paths:
        return None
    records = []
    for raw_path in raw_paths:
        try:
            path = os.path.abspath(os.fspath(raw_path))
            stat = os.stat(path)
        except (TypeError, OSError):
            return None
        relative = _relative_encoder_name(path)
        name = relative or os.path.basename(path)
        path_key = relative or path
        records.append(
            {
                "name": name,
                "path_id": hashlib.sha256(
                    path_key.encode("utf-8", "surrogatepass")
                ).hexdigest()[:16],
                "file_size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "ctime_ns": int(stat.st_ctime_ns),
            }
        )
    return records


def _clip_layer_idx(clip):
    value = getattr(clip, "layer_idx", None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def _encoder_identity(clip, abi_id, abi_available):
    files = _clip_file_records(clip)
    if not files:
        return None
    return {
        "mode": "encoder",
        "files": files,
        "layer_idx": _clip_layer_idx(clip),
        "encoder_abi_id": abi_id if abi_available else "unavailable",
    }


def _clip_key(files, layer_idx):
    key = "|".join(
        "{}:{}:{}:{}:{}".format(
            item["path_id"],
            item["name"],
            item["file_size"],
            item["mtime_ns"],
            item["ctime_ns"],
        )
        for item in files
    )
    if layer_idx is not None:
        key = "{}|layer:{}".format(key, layer_idx)
    return key


def _clip_is_cacheable(clip):
    patcher = getattr(clip, "patcher", None)
    if getattr(patcher, "patches", None):
        return False
    if getattr(clip, "tokenizer_options", None):
        return False
    return getattr(clip, "apply_hooks_to_conds", None) is None


def _legacy_identity_changed(stored, identity):
    """Compare identities written before the socket-based encoder schema.

    Those manifests stored either ``{"mode": "socket"}`` or the selected
    encoder's size, mtime, ctime, and ABI. They cannot be compared field by
    field with the newer ``files`` list without a migration rule. Preserve the
    generated chain when a legacy identity matches or has no usable fields,
    and reset only when a recorded encoder field is provably different.
    """
    if not isinstance(identity, dict) or identity.get("mode") != "encoder":
        return stored != identity
    files = identity.get("files")
    if not isinstance(files, list) or len(files) != 1 or not isinstance(files[0], dict):
        return False
    file_record = files[0]
    mode = str(stored.get("mode") or "")
    if mode == "socket":
        return False
    if mode != "clip_cache":
        return False
    for key in ("file_size", "mtime_ns", "ctime_ns"):
        if key in stored and key in file_record:
            if stored[key] != file_record[key]:
                return True
    abi_key = "encoder_abi_id"
    if abi_key in stored and abi_key in identity:
        if stored[abi_key] != identity[abi_key]:
            return True
    return False


def clip_identity_changed(manifest, identity):
    """Return True when stored generated clips used another encoder identity.

    Old manifests without ``clip_identity`` stay valid. Legacy identity
    formats migrate without resetting clips when the recorded encoder fields
    match or cannot be compared. Once the current encoder identity is recorded,
    a different encoder file or ABI restarts the generated chain.
    """
    if not isinstance(identity, dict):
        return False
    stored = manifest.get("clip_identity") if isinstance(manifest, dict) else None
    if not isinstance(stored, dict) or not stored:
        return False
    if stored == identity:
        return False
    if stored.get("mode") != "encoder":
        return _legacy_identity_changed(stored, identity)
    return True


class ClipRuntime:
    """One run's CLIP input: the socket CLIP or a cached proxy around it."""

    def __init__(self, clip, identity, proxy=None):
        self.clip = clip
        self.identity = identity
        self.proxy = proxy

    @property
    def uses_cache(self):
        return self.proxy is not None


def build_clip_runtime(clip, use_cache, *, cache_dir=None, logger=None):
    """Wrap the incoming CLIP socket in a cached proxy when the toggle is on."""
    log = logger or _LOG
    use_cache = _enabled(use_cache)
    if clip is None:
        raise ValueError("MiniMax H3 Extender: the clip input is required.")
    if __package__:
        from .clip_cache.encoder_abi import get_encoder_abi_id
        from .clip_cache.proxy import CachedClipProxy
    else:
        from clip_cache.encoder_abi import get_encoder_abi_id
        from clip_cache.proxy import CachedClipProxy

    abi_id, abi_available = get_encoder_abi_id()
    identity = _encoder_identity(clip, abi_id, abi_available)
    if identity is None:
        if use_cache:
            log.warning(
                "MiniMax H3 Extender: the incoming CLIP encoder file cannot "
                "be identified, so the CLIP cache stays off for this run."
            )
        return ClipRuntime(clip, {"mode": "socket"})
    if not use_cache:
        return ClipRuntime(clip, identity)
    if not _clip_is_cacheable(clip):
        log.warning(
            "MiniMax H3 Extender: the incoming CLIP has custom patches or "
            "options, so the CLIP cache stays off for this run."
        )
        return ClipRuntime(clip, identity)

    target_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    abi_value = abi_id if abi_available else "unavailable"
    proxy = CachedClipProxy(
        lambda: clip,
        _clip_key(identity["files"], identity["layer_idx"]),
        0,
        0,
        cache_dir=str(target_dir),
        force_refresh=not abi_available,
        unload_fn=None,
        encoder_abi_id=abi_value,
        clip_ctime_ns=0,
    )
    return ClipRuntime(proxy, identity, proxy=proxy)
