"""Geometry types at Core's configured precision."""

from typing import Any

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

point_t = wp.types.vector(length=Any, dtype=scalar_t)
transform_t = wp.types.matrix(shape=(Any, Any), dtype=scalar_t)

# Concrete geometry types for the current interaction ABIs.
vec1 = wp.types.vector(length=1, dtype=scalar_t)
vec2 = wp.types.vector(length=2, dtype=scalar_t)
mat22 = wp.types.matrix(shape=(2, 2), dtype=scalar_t)
mat33 = wp.types.matrix(shape=(3, 3), dtype=scalar_t)
