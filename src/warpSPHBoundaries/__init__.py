"""SPH boundary operators: use warpSPHBoundaries.fluxbridge.

FluxBridge is the canonical consumer API with native and Warp backends.
Independent validation implementations are exposed through .reference.
Original root integral names remain deprecated compatibility aliases.
See docs/fluxbridge-frontend.md and legacy/README.md before adding integrations.
"""
from importlib import import_module
import warnings

__version__ = "0.1.5"  # keep equal to pyproject.toml

# Preserve legacy Core precision selection during the consumer migration.
from .edge._precision_policy import ensure_default as _ensure_default
_ensure_default()

__all__ = ["fluxbridge", "reference"]


def __getattr__(name):
    if name in __all__:
        value = import_module("." + name, __name__)
    else:
        reference = import_module(".reference", __name__)
        if name not in reference._EXPORTS:
            raise AttributeError(name)
        warnings.warn(
            f"warpSPHBoundaries.{name} is deprecated; use warpSPHBoundaries.reference.{name} "
            "for validation or warpSPHBoundaries.fluxbridge for consumer evaluation",
            DeprecationWarning, stacklevel=2)
        value = getattr(reference, name)
    globals()[name] = value
    return value
