"""Canonical SPH geometry, field and material frontend.

Warp analytic evaluation in ordinary FP32/FP64. Unsupported geometry/consumer
combinations are rejected. See PLAN.md and docs/fluxbridge-frontend.md.
"""
from importlib import import_module

_EXPORTS = {
    "CONTRACT_VERSION": ("contract", "CONTRACT_VERSION"),
    "Request": ("contract", "Request"), "baseline": ("contract", "baseline"),
    "monomials": ("contract", "monomials"),
    "Geometry": ("geometry", "Geometry"),
    "PolynomialField": ("field_plan", "PolynomialField"),
    "pullback_gradient": ("material_plan", "pullback_gradient"),
    "EvaluationChunk": ("streaming", "EvaluationChunk"),
    "Evaluator": ("evaluate", "Evaluator"), "FieldEvaluator": ("fields", "FieldEvaluator"),
    "differential": ("fields", "differential"),
    "ResistanceMaterial": ("material", "ResistanceMaterial"),
    "AffineResistanceMaterial": ("affine", "AffineResistanceMaterial"),
    "local_response": ("material", "local_response"),
    "DeviceSearch": ("device_search", "DeviceSearch"),
    "DeviceAdjacency": ("device_adjacency", "DeviceAdjacency"),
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
