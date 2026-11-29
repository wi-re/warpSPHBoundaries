"""Boundary interactions for warpSPH.

The library is being rebuilt from rigid-body poses, world-space element state,
adjacency construction and the interaction pipeline. Integrals, forces,
fields, materials, wall laws and closures are parked under ``parked/`` until
that pipeline works across geometries and cases. See PLAN.md.
"""

__version__ = "0.2.0"  # keep equal to pyproject.toml
