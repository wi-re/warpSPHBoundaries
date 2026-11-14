"""Canonical SPH geometry, field and material frontend.

The active frontend uses Warp analytic evaluation and ordinary FP32/FP64.
Native dispatch, Scene bridging and numerical quadrature selectors are removed.
Unsupported geometry/consumer combinations remain implementation gaps.
See docs/fluxbridge-frontend.md and legacy/README.md.
"""
from importlib import import_module

_EXPORTS = {
    "CONTRACT_VERSION": ("contract", "CONTRACT_VERSION"),
    "Request": ("contract", "Request"), "baseline": ("contract", "baseline"),
    "monomials": ("contract", "monomials"),
    "Geometry": ("geometry", "Geometry"), "Adjacency": ("geometry", "Adjacency"),
    "adjacency": ("geometry", "adjacency"),
    "PolynomialField": ("field_plan", "PolynomialField"),
    "pullback_gradient": ("material_plan", "pullback_gradient"),
    "EvaluationChunk": ("streaming", "EvaluationChunk"),
    "DEFAULT_BACKEND": ("frontend", "DEFAULT_BACKEND"), "BACKENDS": ("frontend", "BACKENDS"),
    "Evaluator": ("frontend", "Evaluator"), "FieldEvaluator": ("frontend", "FieldEvaluator"),
    "differential": ("frontend", "differential"),
    "ResistanceMaterial": ("frontend", "ResistanceMaterial"),
    "AffineResistanceMaterial": ("frontend", "AffineResistanceMaterial"),
    "MaterialEvaluator": ("frontend", "MaterialEvaluator"),
    "local_response": ("frontend", "local_response"),
    "DeviceSearch": ("frontend", "DeviceSearch"), "DeviceAdjacency": ("frontend", "DeviceAdjacency"),

}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        module, attribute = _EXPORTS[name]
    else:
        raise AttributeError(name)
    value = getattr(import_module("." + module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
