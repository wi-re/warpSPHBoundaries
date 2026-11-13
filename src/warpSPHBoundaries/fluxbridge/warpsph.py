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

    @property
    def execution_dtype(self):
        """Configured edge arithmetic, independently of frame/output storage.

        Scene/Core share one process precision. In particular, FP32 surface
        evaluation can have FP64 kinematics/topology/output storage. Reporting
        that storage alone must not silently select FP64 edge execution.
        """
        self._check_backend()
        from warpSPHCore.type_config import get_torch_precision
        return get_torch_precision()

    def aggregate(self, *args, **options):
        self._check_backend()
        return super().aggregate(*args, **options)

    def profiles(self, ps, support, kernel, *, profiles, fixedAdjacency=True):
        """Explicit extra-profile request through the existing Scene evaluator.

        Select a unique tuple of 'cover' and/or 'tens'; empty requests
        prepare contact geometry only. No scheme-W
        or viscosity group is prepared. Values retain the existing raw profile
        normalization and world frame; cone/direction queries retain Scene
        topology/AD/precision contracts. This does not add integral algorithms.
        """
        self._check_backend()
        profiles=tuple(profiles)
        if len(set(profiles))!=len(profiles) or any(p not in ('cover','tens') for p in profiles):
            raise ValueError("profiles must select unique 'cover' and/or 'tens' entries")
        if self.box_mode=='polygon' and not fixedAdjacency:
            raise NotImplementedError('polygon box mode requires fixed adjacency')
        from ..scene.provider import FusedGroup, FusedWall, WallOutput, fixed_adjacency, tensile_factor
        family=self.family(kernel)
        key=('profiles',kernel,profiles,bool(fixedAdjacency))
        if key not in self._layouts:
            if 'tens' in profiles:tensile_factor(1.,family)
            self._layouts[key]=tuple(FusedGroup('cone' if p=='cover' else family+'p5',(3,4)) for p in profiles)
        props=self.properties(kernel)
        adjacency=(fixed_adjacency(self.scene,ps,props,support,box_mode=self.box_mode,dtype=self.compute_dtype(ps))
                   if fixedAdjacency else self.scene.adjacency(ps,props))
        aggregate=FusedWall(self.scene,adjacency,self._layouts[key])
        aggregate.output_dtype=self.compute_dtype(ps)
        aggregate.out=aggregate.evaluate(tuple(WallOutput(p,i,'g0') for i,p in enumerate(profiles))) if profiles else {}
        return aggregate

    def signed_distance(self, *args, **options):
        self._check_backend()
        return super().signed_distance(*args, **options)

    def _check_backend(self):
        from ..native.backend import is_native
        if ("native" if is_native() else "warp") != self.backend:
            raise RuntimeError("Scene backend changed after provider construction")
