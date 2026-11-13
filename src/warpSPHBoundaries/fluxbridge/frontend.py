"""Canonical operator construction. Backend choice never changes numerical policy.

Factories return the selected implementation directly: no proxy, array copying,
environment mutation or dispatch overhead is added to prepared launches.
"""
from importlib import import_module

from .material_plan import MaterialData, AffineMaterialData


DEFAULT_BACKEND = "native"
BACKENDS = ("native", "warp")

# Names map to native and Warp implementations, respectively. These are private
# implementation paths; consumer code imports factories from fluxbridge.
_IMPLEMENTATIONS = {
    "Evaluator": ("native.general", "fluxbridge.evaluate"),
    "FieldEvaluator": ("native.fields", "fluxbridge.fields"),
    "DeviceSearch": ("native.device_search", "fluxbridge.device_search"),
    "DeviceAdjacency": ("native.device_search", "fluxbridge.device_adjacency"),
    "SolidEvaluator": ("native.solid", "fluxbridge.solid_evaluate"),
    "SolidStep": ("native.solid_step", "fluxbridge.solid_step"),
    "PolygonEvaluator": ("native.polygon", "fluxbridge.polygon"),
    "PolygonStep": ("native.polygon", "fluxbridge.polygon"),
    "PolygonAdjacency": ("native.polygon", "fluxbridge.polygon_search"),
    "RadialEvaluator": ("native.reduced", "fluxbridge.radial"),
    "CircleEvaluator": ("native.reduced", "fluxbridge.round"),
    "CylinderEvaluator": ("native.reduced", "fluxbridge.round"),
    "DiskQuadratureEvaluator": ("native.reduced", "fluxbridge.disk"),
    "WeightedDiskEvaluator": ("native.weighted", "fluxbridge.weighted_disk"),
    "DiskArrayEvaluator": ("native.disks", "fluxbridge.disks"),
    "SphereShellEvaluator": ("native.shell", "fluxbridge.sphere_shell"),
    "PlanarEvaluator": ("native.planar", "fluxbridge.planar"),
    "BoxEvaluator": ("native.boxes", "fluxbridge.box"),
}


def backend_name(backend):
    if backend not in BACKENDS:
        raise ValueError("backend must be 'native' or 'warp'")
    return backend


def implementation(name, backend):
    backend = backend_name(backend)
    module = _IMPLEMENTATIONS[name][BACKENDS.index(backend)]
    return getattr(import_module("warpSPHBoundaries." + module), name)


def _owned_backend(owner, backend):
    selected = getattr(owner, "backend", None)
    if selected is None:
        selected = "native" if type(owner).__module__.startswith("warpSPHBoundaries.native.") else "warp"
    if backend is not None and backend_name(backend) != selected:
        raise ValueError("workspace backend must match its owning evaluator/search")
    return selected


def _construct(name, args, options, backend):
    result = implementation(name, backend)(*args, **options)
    result.backend = backend
    return result


def _factory(name, *, owned=False):
    def construct(cls, *args, backend=None, **options):
        if owned:
            if not args:
                raise TypeError("an owning evaluator/search is required as the first argument")
            selected = _owned_backend(args[0], backend)
        else:
            selected = backend_name(DEFAULT_BACKEND if backend is None else backend)
        return _construct(name, args, options, selected)
    return type(name, (), {
        "__module__": __name__,
        "__doc__": f"Construct {name} with backend='native' (default) or 'warp'.",
        "__new__": construct,
    })


for _name in _IMPLEMENTATIONS:
    globals()[_name] = _factory(_name, owned=_name in {
        "SolidStep", "PolygonStep", "PolygonAdjacency", "DeviceAdjacency"})


def _polygon_box(cls, lo, hi, *, backend=DEFAULT_BACKEND, **options):
    backend = backend_name(backend)
    result = implementation("PolygonEvaluator", backend).box(lo, hi, **options)
    result.backend = backend
    return result


PolygonEvaluator.box = classmethod(_polygon_box)


_COMPILE_OPTIONS = {"kernel", "precision", "device", "compact", "method", "nodes",
                    "preparation", "search", "polynomial_degree"}


class _MaterialFrontend:
    def __init__(self, *args, backend=DEFAULT_BACKEND, **options):
        self.backend = backend_name(backend)
        super().__init__(*args, **options)

    def compile(self, *, backend=None, **options):
        """Snapshot this shared model in the selected execution backend."""
        return MaterialEvaluator(self, backend=backend, **options)

    def prepare(self, queries, supports, *, backend=None, **options):
        compile_options = {key: options.pop(key) for key in list(options) if key in _COMPILE_OPTIONS}
        return self.compile(backend=backend, **compile_options).prepare(queries, supports, **options)

    def prepare_control_vjp(self, queries, supports, *, backend=None, **options):
        selected = self.backend if backend is None else backend_name(backend)
        if selected != "native":
            raise NotImplementedError("material control VJPs require backend='native'")
        from ..native._material_controls import prepare_control_vjp
        return prepare_control_vjp(self, queries, supports, **options)


class ResistanceMaterial(_MaterialFrontend, MaterialData):
    """Shared PSD resistance model; compile/prepare select execution explicitly."""


class AffineResistanceMaterial(_MaterialFrontend, AffineMaterialData):
    """Shared supplied-affine work model, including its gradient load."""


class MaterialEvaluator:
    def __new__(cls, material, *, backend=None, **options):
        if not isinstance(material, MaterialData):
            raise TypeError("expected a resistance material model")
        selected = backend_name(getattr(material, "backend", DEFAULT_BACKEND) if backend is None else backend)
        affine = isinstance(material, AffineMaterialData)
        module = import_module("warpSPHBoundaries." + (
            "native.material" if selected == "native" else "fluxbridge.material"))
        batch_module = import_module("warpSPHBoundaries.fluxbridge.affine") if affine and selected == "warp" else module
        batch_type = getattr(batch_module, "AffineMaterialBatch" if affine else "MaterialBatch")
        result = module.MaterialEvaluator(material, batch_type, **options)
        result.backend = selected
        return result


def differential(*args, backend=DEFAULT_BACKEND, **options):
    module = import_module("warpSPHBoundaries." + (
        "native.fields" if backend_name(backend) == "native" else "fluxbridge.fields"))
    return module.differential(*args, **options)


def local_response(*args, backend=DEFAULT_BACKEND, **options):
    module = import_module("warpSPHBoundaries." + (
        "native.material" if backend_name(backend) == "native" else "fluxbridge.material"))
    return module.local_response(*args, **options)
