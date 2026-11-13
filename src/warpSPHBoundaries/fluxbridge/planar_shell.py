"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Explicit spherical-shell quadrature for weighted 3D planes/bands.

Split radial intervals at material planes and kernel knots. Azimuthal trapezoid
and polar Gauss rules integrate the advertised angular polynomial exactly in
exact arithmetic. Radial Gauss is polynomial exact for Wendland profiles;
cubic's outer Hessian also contains bounded Laurent terms. Floating point
evaluation and the latter quadrature still require independent validation.
"""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import warp as wp
from ..curvbound.kernels import KERNELS as SHAPES
from .contract import Request
from .radial_plan import factored_profiles
from .shell_plan import COMMON,PLANE_CUTS,SPHERE_CUTS,PLANE_BOUNDS,SPHERE_BOUNDS,BUILD,INTEGRATE

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


from .quadrature_plan import gauss_rule


@lru_cache(None)
def functions(precision="float64", nodes=16, *, geometry="plane"):
    if geometry not in ("plane", "sphere"):
        raise ValueError("shell geometry must be plane or sphere")
    if precision not in ("float32", "float64"):
        raise ValueError("shell quadrature supports ordinary fp32/fp64 only")
    if not isinstance(nodes, int) or not 8 <= nodes <= 64:
        raise ValueError("quadrature nodes must be an integer in [8,64]")
    real = wp.float64 if precision == "float64" else wp.float32
    vec = wp.types.vector(length=3, dtype=real)
    pair = wp.types.vector(length=2, dtype=real)

    @wp.struct
    class Plan:
        requests: wp.array2d(dtype=int)
        terms: wp.array2d(dtype=int)
        coefficients: wp.array(dtype=vec)
        radial: wp.array(dtype=pair)
        polar: wp.array(dtype=pair)
        azimuth: wp.array(dtype=pair)
        cubic: int
        capacity: int

    def source(body):
        code = (COMMON + body).replace("SCALAR", "double" if precision == "float64" else "float")
        code = code.replace("SQRT", "sqrt" if precision == "float64" else "sqrtf")
        return code.replace("FMA", "fma" if precision == "float64" else "fmaf")

    build = BUILD.replace("GEOMETRY_CUTS", PLANE_CUTS if geometry == "plane" else SPHERE_CUTS)
    build = build.replace("GEOMETRY_BOUNDS", PLANE_BOUNDS if geometry == "plane" else SPHERE_BOUNDS)
    @wp.func_native(source(build))
    def sample(lo: real, hi: real, normal: vec, plan: Plan,
               facets: wp.array2d(dtype=vec), row: int, index: int): ...

    @wp.func_native(source(INTEGRATE))
    def integrate(plan: Plan, facets: wp.array2d(dtype=vec), row: int, column: int) -> real: ...

    @wp.func
    def output(plan: Plan, work: wp.array2d(dtype=real), row: int, column: int):
        return work[row, column]

    @wp.func
    def power(x: real, n: int):
        value = real(1.)
        for k in range(wp.abs(n)): value = value * x
        if n < 0: value = real(1.) / value
        return value

    @wp.func
    def element(lo: real, hi: real, normal: vec, plan: Plan, indices: wp.array2d(dtype=int),
                facets: wp.array2d(dtype=vec), work: wp.array2d(dtype=real), row: int):
        for i in range(plan.capacity): sample(lo, hi, normal, plan, facets, row, i)
        for j in range(plan.requests.shape[0]): work[row, j] = integrate(plan, facets, row, j)

    @wp.kernel
    def prepare_samples(lower: wp.array(dtype=real), upper: wp.array(dtype=real),
                        normals: wp.array(dtype=vec), plan: Plan, facets: wp.array2d(dtype=vec)):
        row, index = wp.tid()
        sample(lower[row], upper[row], normals[row], plan, facets, row, index)

    @wp.kernel
    def batch(lower: wp.array(dtype=real), upper: wp.array(dtype=real), normals: wp.array(dtype=vec),
              supports: wp.array(dtype=real), plan: Plan, indices: wp.array2d(dtype=int),
              scales: wp.array(dtype=int), facets: wp.array2d(dtype=vec),
              work: wp.array2d(dtype=real), out: wp.array2d(dtype=real)):
        row, col = wp.tid()
        value = integrate(plan, facets, row, col)
        work[row, col] = value
        out[row, col] = value * power(supports[row], scales[col])

    return SimpleNamespace(real=real, vec=vec, pair=pair, Plan=Plan, work_dtype=real,
        element=element, output=output, power=power, batch=batch,
        prepare_samples=prepare_samples, face_count=4*nodes*6*12)


def setup(evaluator, nodes, *, geometry="plane"):
    """Pack only the quadrature/profile contract, with no analytic DAG."""
    e = evaluator
    if e.kernel not in ("w2", "w4", "w6", "cubic"):
        raise ValueError("unsupported shell kernel")
    api = functions(e.precision, nodes, geometry=geometry)
    e.api = SimpleNamespace(**vars(api))  # capacity depends on this request mask
    requests = tuple(e.requests)
    if any(not isinstance(r, Request) or len(r.alpha) != 3 for r in requests):
        raise ValueError("shell request dimension must be three")
    degree = max((sum(r.alpha) + len(r.derivative) for r in requests), default=0)
    nphi, nt = degree + 1, (degree + 2) // 2
    e.api.face_count = 4 * nodes * nt * nphi
    plan = api.Plan()
    kw = dict(device=e.device)
    metadata = [[*r.alpha, len(r.derivative), *(list(r.derivative) + [0, 0])[:2]] for r in requests]
    plan.requests = wp.array(np.array(metadata, np.int32).reshape(-1, 6), dtype=int, **kw)
    ratio = SHAPES[e.kernel].c3_pi / SHAPES[e.kernel].c2_pi
    terms = factored_profiles(e.kernel)
    plan.terms = wp.array([[p, r, s] for p, r, s, lo, hi, c in terms], dtype=int, **kw)
    plan.coefficients = wp.array([[float(lo), float(hi), float(c * ratio) / np.pi]
                                  for p, r, s, lo, hi, c in terms], dtype=api.vec, **kw)
    for name, count in (("radial", nodes), ("polar", nt)):
        setattr(plan, name, wp.array(gauss_rule(count), dtype=api.pair, **kw))
    phi = np.arange(nphi, dtype=np.longdouble) * (2 * np.longdouble("3.141592653589793238462643383279502884") / nphi)
    plan.azimuth = wp.array(np.asarray(np.stack([np.cos(phi), np.sin(phi)], axis=-1), dtype=float), dtype=api.pair, **kw)
    plan.cubic, plan.capacity = int(e.kernel == "cubic"), e.api.face_count
    e.plan = plan
    e.host_plan = SimpleNamespace(requests=requests, kernel=e.kernel)
    e.width = len(requests)
    e.indices = wp.empty((0, 3), dtype=int, **kw)
    e.scales = wp.array([r.scale for r in requests], dtype=int, **kw)
    e.method = "spherical-shell-quadrature"
    e.accuracy_status = "explicit quadrature; finite roundoff/convergence gates, not a universal bound"
