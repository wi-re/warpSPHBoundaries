"""Canonical SPH geometry, field and material frontend.

Evaluators default to backend='native'; select backend='warp' explicitly for
Warp execution. Data preparation is shared. Numerical methods/precision retain
their qualified contracts; unsupported combinations never silently fall back.
See docs/fluxbridge-frontend.md and legacy/README.md.
"""
from importlib import import_module
import warnings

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
    "SolidEvaluator": ("frontend", "SolidEvaluator"), "SolidStep": ("frontend", "SolidStep"),
    "PolygonEvaluator": ("frontend", "PolygonEvaluator"), "PolygonStep": ("frontend", "PolygonStep"),
    "PolygonAdjacency": ("frontend", "PolygonAdjacency"),
    "RadialEvaluator": ("frontend", "RadialEvaluator"), "CircleEvaluator": ("frontend", "CircleEvaluator"),
    "CylinderEvaluator": ("frontend", "CylinderEvaluator"),
    "DiskQuadratureEvaluator": ("frontend", "DiskQuadratureEvaluator"),
    "WeightedDiskEvaluator": ("frontend", "WeightedDiskEvaluator"),
    "DiskArrayEvaluator": ("frontend", "DiskArrayEvaluator"),
    "SphereShellEvaluator": ("frontend", "SphereShellEvaluator"),
    "PlanarEvaluator": ("frontend", "PlanarEvaluator"), "BoxEvaluator": ("frontend", "BoxEvaluator"),
    "SceneBoundary": ("warpsph", "SceneBoundary"),
}
_LEGACY_EXPORTS = {
    "solid_functions": ("solid", "solid_functions"),
    "prepare_solid_geometry": ("solid", "prepare_solid_geometry"),
    "polygon_functions": ("polygon", "polygon_functions"),
    "round_functions": ("round", "functions"),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        module, attribute = _EXPORTS[name]
    elif name in _LEGACY_EXPORTS:
        warnings.warn(
            f"fluxbridge.{name} is a deprecated Warp-specific alias; "
            f"use fluxbridge.backends.warp.{name}", DeprecationWarning, stacklevel=2)
        module, attribute = _LEGACY_EXPORTS[name]
    else:
        raise AttributeError(name)
    value = getattr(import_module("." + module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
