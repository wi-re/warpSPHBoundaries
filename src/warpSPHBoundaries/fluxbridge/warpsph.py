"""Transition bridge for warpSPH's existing wall-provider contract.

The full wall contract still uses qualified Scene kernels. Standalone W moments
alone do not supply its cone, tensile or viscosity profiles. No solver dependency
is introduced; importing this module does not import the legacy Scene runtime.
"""
from .frontend import DEFAULT_BACKEND, backend_name


class SceneBoundary:
    """Canonical provider entry point for existing Scene geometry.

    This is also an instance of legacy AnalyticBoundary, preserving downstream
    isinstance checks and shallow-copy behavior during the migration. Exact
    type guards must also allow provider_type(); they do not match this factory
    class itself. Configure the process backend before importing Scene/Core.
    """
    def __new__(cls, *args, **options):
        if cls is SceneBoundary:
            return object.__new__(cls.provider_type())
        return object.__new__(cls)

    @classmethod
    def provider_type(cls):
        """Concrete adapter type for explicit downstream provider allowlists.

        This loads the Scene runtime lazily. Keep exact-type checks against
        this result when arbitrary subclasses are outside the audited scope.
        """
        from ..scene.provider import AnalyticBoundary
        implementation = globals().get("_BoundSceneBoundary")
        if implementation is None:
            implementation = type("_BoundSceneBoundary", (SceneBoundary, AnalyticBoundary),
                                  {"__module__": __name__})
            globals()["_BoundSceneBoundary"] = implementation
        return implementation

    def __init__(self, scene, *, backend=DEFAULT_BACKEND, box_mode="polygon"):
        from ..native.backend import is_native
        self.backend = backend_name(backend)
        actual = "native" if is_native() else "warp"
        if self.backend != actual:
            raise ValueError(
                f"Scene runtime uses {actual!r}; configure WARPSPHBOUNDARIES_BACKEND="
                f"{self.backend} before importing/constructing the Scene runtime")
        super().__init__(scene, box_mode=box_mode)

    def aggregate(self, *args, **options):
        self._check_backend()
        return super().aggregate(*args, **options)

    def signed_distance(self, *args, **options):
        self._check_backend()
        return super().signed_distance(*args, **options)

    def _check_backend(self):
        from ..native.backend import is_native
        if ("native" if is_native() else "warp") != self.backend:
            raise RuntimeError("Scene backend changed after provider construction")
