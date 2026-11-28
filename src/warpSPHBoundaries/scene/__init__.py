"""Reusable geometry, bodies, poses and kinematics; no evaluation backend.

Use warpSPHBoundaries.fluxbridge for boundary integration. Historical providers,
fused evaluators and implicit numerical fallbacks are outside the installed
package (retired; tag pre-cleanup-20261128).
"""
_EXPORTS = {
    "Scene": "scene", "Body": "scene", "SurfaceRep": "scene", "BoxRep": "scene", "ImplicitRep": "scene", "SdfRep": "scene", "VolumeRep": "scene", "BodyField": "scene",
    "DiskBody": "implicitBodies", "HalfPlaneBody": "implicitBodies", "TierPolicy": "implicitBodies",
    "domain_scene": "domains",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        import importlib
        return getattr(importlib.import_module("." + _EXPORTS[name], __name__), name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
