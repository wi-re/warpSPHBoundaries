"""Analytic SPH wall terms for rigid body sets.

Entry point: ``BodySet`` of ``Body`` objects and ``Evaluator(bodies, terms)``.
Per-pair term functions are in ``terms``; the exact kernel table in ``kernels``.
See PLAN.md and docs/fluxbridge-frontend.md before adding integrations.
"""
from importlib import import_module

__version__ = "0.1.5"  # keep equal to pyproject.toml

_EXPORTS = {"Body": ("bodies", "Body"), "BodySet": ("bodies", "BodySet"),
            "Evaluator": ("evaluator", "Evaluator"), "TERMS": ("evaluator", "TERMS")}
_MODULES = ("fluxbridge", "scene", "terms", "kernels", "bodies", "evaluator")
__all__ = [*_EXPORTS, *_MODULES]


def __getattr__(name):
    if name in _EXPORTS:
        module, attribute = _EXPORTS[name]
        value = getattr(import_module("." + module, __name__), attribute)
    elif name in _MODULES:
        value = import_module("." + name, __name__)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
