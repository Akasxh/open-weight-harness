"""Optional Pythia CPU adapter. Install the sdk extra before importing this module."""

try:
    from wsp import Column, Session
except ModuleNotFoundError as exc:
    if exc.name in {"tokenizers", "huggingface_hub", "huggingface_hub.constants"}:
        raise ImportError(
            "Install Open Weight Harness with the sdk extra in a fresh environment "
            "to enable the Pythia adapter (uv pip install '.[sdk]' from source)."
        ) from exc
    raise

__all__ = ["Column", "Session"]
