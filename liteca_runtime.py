"""Extender glue for the vendored LiteCa engine."""

DEFAULT_SPEED = "balanced"

try:
    from .liteca import Settings, apply as apply_liteca
except ImportError:  # pragma: no cover - direct module import in isolated tests
    from liteca import Settings, apply as apply_liteca


def apply_liteca_to_model(model):
    """Return a LiteCa-patched clone of the final H3 sampling model."""
    try:
        patched, _binding, _settings = apply_liteca(
            model, Settings(speed=DEFAULT_SPEED)
        )
    except Exception as exc:
        raise RuntimeError(
            f"MiniMax H3 Extender: LiteCa could not prepare the model: {exc}"
        ) from exc
    return patched
