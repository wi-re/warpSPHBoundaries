"""FluxBridge independent operators; execution backends load on first use."""
from importlib import import_module

_EXPORTS = {'CONTRACT_VERSION': ('contract', 'CONTRACT_VERSION'), 'Request': ('contract', 'Request'), 'baseline': ('contract', 'baseline'), 'monomials': ('contract', 'monomials'), 'Geometry': ('geometry', 'Geometry'), 'Adjacency': ('geometry', 'Adjacency'), 'adjacency': ('geometry', 'adjacency'), 'DeviceSearch': ('device_search', 'DeviceSearch'), 'DeviceAdjacency': ('device_adjacency', 'DeviceAdjacency'), 'Evaluator': ('evaluate', 'Evaluator'), 'PolynomialField': ('field_plan', 'PolynomialField'), 'FieldEvaluator': ('fields', 'FieldEvaluator'), 'differential': ('fields', 'differential'), 'ResistanceMaterial': ('material', 'ResistanceMaterial'), 'MaterialEvaluator': ('material', 'MaterialEvaluator'), 'local_response': ('material', 'local_response'), 'AffineResistanceMaterial': ('affine', 'AffineResistanceMaterial'), 'pullback_gradient': ('affine', 'pullback_gradient'), 'EvaluationChunk': ('streaming', 'EvaluationChunk'), 'SphereShellEvaluator': ('sphere_shell', 'SphereShellEvaluator'), 'WeightedDiskEvaluator': ('weighted_disk', 'WeightedDiskEvaluator'), 'solid_functions': ('solid', 'solid_functions'), 'prepare_solid_geometry': ('solid', 'prepare_solid_geometry'), 'SolidEvaluator': ('solid_evaluate', 'SolidEvaluator'), 'SolidStep': ('solid_step', 'SolidStep'), 'PolygonEvaluator': ('polygon', 'PolygonEvaluator'), 'PolygonStep': ('polygon', 'PolygonStep'), 'polygon_functions': ('polygon', 'polygon_functions'), 'CircleEvaluator': ('round', 'CircleEvaluator'), 'CylinderEvaluator': ('round', 'CylinderEvaluator'), 'round_functions': ('round', 'functions')}
__all__ = list(_EXPORTS)

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module,attribute=_EXPORTS[name]
    value=getattr(import_module('.'+module,__name__),attribute)
    globals()[name]=value
    return value

def __dir__():
    return sorted(set(globals()) | set(__all__))
