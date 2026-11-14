"""Reference implementation; original consumer path is legacy.

Use warpSPHBoundaries.reference for validation and fluxbridge for consumers.

warpSPHBoundaries.curvbound — curvature-aware SPH boundary integrals (the PLAN track; formerly the top-level package `curvbound`).

Closed forms (Maple-generated, data/symbolic/) plus independent
high-precision quadrature oracles, for the semi-analytic SPH boundary
handling of Winchenbach, Akhunov, Kolb (2020) extended to Wendland kernels
and to curved (solid-sphere) boundaries.
"""
from importlib import import_module

__all__ = [
    "KERNELS", "Kernel", "kernel",
    "PLANAR_EXPORT", "SPHERE_EXPORT",
    "planar2d", "planar3d", "sphere",
    "quad_planar2d", "quad_planar2d_cartesian", "quad_planar3d",
    "quad_sphere", "physical_planar3d",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = "kernels" if name in {"KERNELS", "Kernel", "kernel"} else (
        "oracle" if name.startswith("quad_") or name == "physical_planar3d" else "symbolic")
    value = getattr(import_module("." + module, __name__), name)
    globals()[name] = value
    return value
