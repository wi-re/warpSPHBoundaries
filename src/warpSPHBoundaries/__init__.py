"""SPH boundary operators: use warpSPHBoundaries.fluxbridge.

FluxBridge is the consumer API with Warp analytic execution.
See PLAN.md and docs/fluxbridge-frontend.md before adding integrations.
"""
from importlib import import_module

__version__ = "0.1.5"  # keep equal to pyproject.toml

__all__ = ["fluxbridge", "scene"]


def __getattr__(name):
    if name in __all__:
        value = import_module("." + name, __name__)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
