"""Maintained independent references; use FluxBridge for simulation consumers.

See legacy/README.md for the deprecated original consumer paths.
"""
from importlib import import_module

_EXPORTS = {
    "value": ("edge.core", "value"), "gradient": ("edge.core", "gradient"),
    "moment": ("edge.core", "moment"), "moment_gradient": ("edge.core", "moment_gradient"),
    "prepare": ("edge.geometry", "prepare"),
    "KERNELS": ("edge.kernels", "KERNELS"), "kernel": ("edge.kernels", "kernel"),
    "disk_moment": ("edge.kernels", "disk_moment"),
    "polar_value": ("edge.oracle", "polar_value"), "polar_gradient": ("edge.oracle", "polar_gradient"),
    "polar_moment": ("edge.oracle", "polar_moment"), "polar_disk_value": ("edge.oracle", "polar_disk_value"),
    "polar_disk_moment": ("edge.oracle", "polar_disk_moment"),
    "polar_disk_gradient": ("edge.oracle", "polar_disk_gradient"),
}
__all__ = list(_EXPORTS) + ["curvbound", "mesh3d", "np2d", "torch2d"]


def __getattr__(name):
    if name in _EXPORTS:
        module, attribute = _EXPORTS[name]
        value = getattr(import_module("warpSPHBoundaries." + module), attribute)
    elif name in ("curvbound", "mesh3d", "np2d", "torch2d"):
        value = import_module("warpSPHBoundaries." + ("edge." if name in ("np2d", "torch2d") else "") + name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
