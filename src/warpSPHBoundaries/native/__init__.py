"""Deferred native implementation evidence, outside the canonical frontend.

Warp analytic evaluation is the active consumer path. Removed quadrature
components are not imported here; native porting follows the shared contract.
"""
from .edge import EdgePlan, edge_channels, indicator_vector, second_channels
from .box import BoxTables, box_tables
from .solid import SolidEvaluator
from .general import Evaluator
from .device_search import DeviceSearch,DeviceAdjacency
from .fields import FieldEvaluator,PolynomialField,differential
from .material import ResistanceMaterial,AffineResistanceMaterial,MaterialEvaluator,local_response
from .triangle import channels as triangle_channels
from .boxes import BoxEvaluator
from .polygon import PolygonEvaluator,PolygonAdjacency,PolygonStep

__all__=['EdgePlan','edge_channels','indicator_vector','second_channels','BoxTables','box_tables','SolidEvaluator','Evaluator','DeviceSearch','DeviceAdjacency','FieldEvaluator','PolynomialField','differential','ResistanceMaterial','AffineResistanceMaterial','MaterialEvaluator','local_response','triangle_channels','BoxEvaluator','PolygonEvaluator','PolygonAdjacency','PolygonStep']
