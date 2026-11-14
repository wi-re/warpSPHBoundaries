"""SPH boundary operators: use warpSPHBoundaries.fluxbridge.

FluxBridge is the canonical consumer API with Warp analytic execution.
Independent validation implementations are exposed through .reference.
Removed root integral aliases do not forward to legacy evaluators.
See docs/fluxbridge-frontend.md and legacy/README.md before adding integrations.
"""
from importlib import import_module

__version__ = "0.1.5"  # keep equal to pyproject.toml

__all__ = ["fluxbridge", "reference"]


def __getattr__(name):
    if name in __all__:
        value = import_module("." + name, __name__)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
