"""Explicit Warp implementation and device-function surface; no native dispatch."""
from importlib import import_module

_EXPORTS = {
    "Evaluator": ("evaluate", "Evaluator"),
    "FieldEvaluator": ("fields", "FieldEvaluator"),
    "differential": ("fields", "differential"),
    "ResistanceMaterial": ("material", "ResistanceMaterial"),
    "AffineResistanceMaterial": ("affine", "AffineResistanceMaterial"),
    "MaterialEvaluator": ("material", "MaterialEvaluator"),
    "local_response": ("material", "local_response"),
    "DeviceSearch": ("device_search", "DeviceSearch"),
    "DeviceAdjacency": ("device_adjacency", "DeviceAdjacency"),
    "SolidEvaluator": ("solid_evaluate", "SolidEvaluator"),
    "SolidStep": ("solid_step", "SolidStep"),
    "PolygonEvaluator": ("polygon", "PolygonEvaluator"),
    "PolygonStep": ("polygon", "PolygonStep"),
    "PolygonAdjacency": ("polygon_search", "PolygonAdjacency"),
    "RadialEvaluator": ("radial", "RadialEvaluator"),
    "CircleEvaluator": ("round", "CircleEvaluator"),
    "CylinderEvaluator": ("round", "CylinderEvaluator"),
    "DiskQuadratureEvaluator": ("disk", "DiskQuadratureEvaluator"),
    "WeightedDiskEvaluator": ("weighted_disk", "WeightedDiskEvaluator"),
    "DiskArrayEvaluator": ("disks", "DiskArrayEvaluator"),
    "SphereShellEvaluator": ("sphere_shell", "SphereShellEvaluator"),
    "PlanarEvaluator": ("planar", "PlanarEvaluator"),
    "BoxEvaluator": ("box", "BoxEvaluator"),
    "solid_functions": ("solid", "solid_functions"),
    "prepare_solid_geometry": ("solid", "prepare_solid_geometry"),
    "polygon_functions": ("polygon", "polygon_functions"),
    "round_functions": ("round", "functions"),
}
_SHARED = {"CONTRACT_VERSION", "Request", "baseline", "monomials", "Geometry",
           "Adjacency", "adjacency", "PolynomialField", "pullback_gradient", "EvaluationChunk"}
__all__ = list(_EXPORTS) + sorted(_SHARED)


def __getattr__(name):
    if name in _EXPORTS:
        module, attribute = _EXPORTS[name]
        value = getattr(import_module("warpSPHBoundaries.fluxbridge." + module), attribute)
    else:
        # Shared data names are safe to obtain from the canonical package.
        if name not in _SHARED:
            raise AttributeError(name)
        from .. import __getattr__ as get_shared
        value = get_shared(name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
