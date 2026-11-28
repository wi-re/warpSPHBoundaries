"""Warp analytic construction; no legacy provider or numerical-method dispatch.

Factories return implementations directly. Prepared launches add no proxy,
array copies, environment mutation or per-query frontend dispatch.
"""
from importlib import import_module
from .material_plan import MaterialData, AffineMaterialData

DEFAULT_BACKEND = "warp"
BACKENDS = ("warp",)
_IMPLEMENTATIONS = {
    "Evaluator": "evaluate", "FieldEvaluator": "fields",
    "DeviceSearch": "device_search", "DeviceAdjacency": "device_adjacency",
}


def backend_name(backend):
    if backend != "warp":
        raise ValueError("FluxBridge currently supports backend='warp' only; native porting is deferred")
    return backend


def implementation(name, backend):
    backend_name(backend)
    return getattr(import_module("warpSPHBoundaries.fluxbridge." + _IMPLEMENTATIONS[name]), name)


def _factory(name):
    def construct(cls, *args, backend=DEFAULT_BACKEND, **options):
        result = implementation(name, backend)(*args, **options)
        result.backend = backend
        return result
    return type(name, (), {
        "__module__": __name__,
        "__doc__": f"Construct analytic {name} with the Warp backend.",
        "__new__": construct,
    })


for _name in _IMPLEMENTATIONS:
    globals()[_name] = _factory(_name)


def _prepare_framed_bodies_device(bodies,requests,*,backend=DEFAULT_BACKEND,**options):
    """Prepare compact typed body frames over one shared particle producer.

    Each body supplies (Geometry, world centre, local-to-world rotation).
    Cell tasks, query snapshots, adjacency and bulk scratch are shared. The
    returned prepared batch uses update_device(world_positions, supports) and
    launch() after explicit geometry, pose or particle updates.
    """
    backend_name(backend)
    from ._framed_bodies import FramedBodyBatch
    return FramedBodyBatch(bodies,requests,**options)


Evaluator.prepare_framed_bodies_device = staticmethod(_prepare_framed_bodies_device)

_COMPILE_OPTIONS = {"kernel", "precision", "device", "compact", "search"}


class _MaterialFrontend:
    def __init__(self, *args, backend=DEFAULT_BACKEND, **options):
        self.backend = backend_name(backend)
        super().__init__(*args, **options)

    def compile(self, *, backend=None, **options):
        return MaterialEvaluator(self, backend=backend, **options)

    def prepare(self, queries, supports, *, backend=None, **options):
        raise ValueError('host query preparation is removed; compile then use prepare_device with typed queries/supports')


class ResistanceMaterial(_MaterialFrontend, MaterialData):
    """Shared PSD resistance model compiled to analytic Warp evaluation."""


class AffineResistanceMaterial(_MaterialFrontend, AffineMaterialData):
    """Supplied-affine work model, including its gradient load."""


class MaterialEvaluator:
    def __new__(cls, material, *, backend=None, **options):
        if not isinstance(material, MaterialData):
            raise TypeError("expected a resistance material model")
        selected = backend_name(getattr(material, "backend", DEFAULT_BACKEND) if backend is None else backend)
        module = import_module("warpSPHBoundaries.fluxbridge.material")
        affine = isinstance(material, AffineMaterialData)
        batch_module = import_module("warpSPHBoundaries.fluxbridge.affine") if affine else module
        batch_type = getattr(batch_module, "AffineMaterialBatch" if affine else "MaterialBatch")
        result = module.MaterialEvaluator(material, batch_type, **options)
        result.backend = selected
        return result


def differential(*args, backend=DEFAULT_BACKEND, **options):
    backend_name(backend)
    return import_module("warpSPHBoundaries.fluxbridge.fields").differential(*args, **options)


def local_response(*args, backend=DEFAULT_BACKEND, **options):
    backend_name(backend)
    return import_module("warpSPHBoundaries.fluxbridge.material").local_response(*args, **options)
