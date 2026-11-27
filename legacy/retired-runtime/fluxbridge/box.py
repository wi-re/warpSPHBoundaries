"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Exact rectangular geometry through the shared analytic polygon family.

This is an explicit geometry adapter, not a new lookup or a different integral.
It retains the complete requested degree-nine/derivative-two mesh contract.
"""
import numpy as np
from .contract import baseline
from .geometry import Geometry
from .box_plan import box_geometry
from .evaluate import Evaluator


class BoxEvaluator(Evaluator):
    """One or many disjoint/additive 2D rectangles, with optional rigid rotation.

    centres has shape (E,2), half_extents broadcasts to (E,2), and angles to E.
    Overlaps add; no implicit union is taken. Fields can use `self.geometry`
    with PolynomialField/FieldEvaluator just like other exact polygons.
    """
    def __init__(self,centres,half_extents,requests=None,*,angles=0.,kernel="w2",precision="float64",device="cpu",compact=True,method="analytic",nodes=16):
        super().__init__(box_geometry(centres,half_extents,angles),baseline(2) if requests is None else requests,
                         kernel=kernel,precision=precision,device=device,compact=compact,method=method,nodes=nodes)
        if precision=="float32" and method=="analytic":
            self.accuracy_status="experimental raw fp32 polygon recurrence; use the recorded box fixture failures"
