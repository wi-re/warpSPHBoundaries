"""Native implementation backend; direct consumer imports are legacy.

New consumers use warpSPHBoundaries.fluxbridge with backend='native' (default).
Compatibility imports remain; backend implementations are maintained.
See legacy/README.md, docs/fluxbridge-frontend.md and NATIVE_PORT_PLAN.md.
"""
from .edge import EdgePlan, edge_channels, indicator_vector, second_channels
from .box import BoxTables, box_tables
from .solid import SolidEvaluator
from .general import Evaluator
from .device_search import DeviceSearch,DeviceAdjacency
from .fields import FieldEvaluator,PolynomialField,differential
from .material import ResistanceMaterial,AffineResistanceMaterial,MaterialEvaluator,local_response
from .triangle import channels as triangle_channels
from .reduced import RadialEvaluator,CircleEvaluator,CylinderEvaluator,DiskQuadratureEvaluator
from .weighted import WeightedDiskEvaluator
from .shell import SphereShellEvaluator,PlanarShellEvaluator
from .disks import DiskArrayEvaluator
from .planar import PlanarEvaluator
from .boxes import BoxEvaluator
from .polygon import PolygonEvaluator,PolygonAdjacency,PolygonStep

__all__=['EdgePlan','edge_channels','indicator_vector','second_channels','BoxTables','box_tables','SolidEvaluator','Evaluator','DeviceSearch','DeviceAdjacency','FieldEvaluator','PolynomialField','differential','ResistanceMaterial','AffineResistanceMaterial','MaterialEvaluator','local_response','triangle_channels','RadialEvaluator','CircleEvaluator','CylinderEvaluator','DiskQuadratureEvaluator','WeightedDiskEvaluator','SphereShellEvaluator','PlanarShellEvaluator','DiskArrayEvaluator','PlanarEvaluator','BoxEvaluator','PolygonEvaluator','PolygonAdjacency','PolygonStep']
