"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Fast ordinary-fluid baselines for solid circles and infinite cylinders.

Exact circular geometry, fixed-order one-dimensional flux quadrature. Cylinders
use reusable projected 3D kernel profiles, not an ordinary 2D SPH kernel.
There is no material/permeability model or solver orchestration in this module.
"""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import warp as wp

from . import disk
from ._cylinder_profiles import projected_profiles
from ._disk_code import definitions
from ._round_code import ELEMENT
from .contract import KERNELS, Request, baseline

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@lru_cache(None)
def functions(kind='circle', precision='float32', solid='inside'):
    """Composable element/select functions, with ten caller-owned scratch slots.

    element(distance, radius, h, plan, work, row) takes signed outward distance.
    select additionally takes unit radial normal and cylinder axis. Directions
    and scratch are physical Cartesian quantities; no world positions are used.
    """
    if kind not in ('circle', 'cylinder') or solid not in ('inside', 'outside'):
        raise ValueError('circle/cylinder and inside/outside solid required')
    common = disk.functions(precision)
    real, vec, pair, Plan = common.real, common.vec, common.pair, common.Plan
    cylinder = kind == 'cylinder'
    code = ELEMENT.replace('CYLINDER', str(int(cylinder)))
    code = code.replace('OUTSIDE', str(int(solid == 'outside')))
    code = code.replace('FINE', str(int(precision == 'float64')))

    @wp.func_native(definitions(precision)+code)
    def element(distance: real, radius: real, h: real, plan: Plan,
                work: wp.array2d(dtype=real), row: int): ...

    @wp.func
    def select(work: wp.array2d(dtype=real), row: int, normal: vec, axis: vec,
               degree: int, i: int, j: int, order: int):
        value = real(0.)
        if degree == 0 and order == 0:
            value = work[row, 0]
        elif degree == 1 and order == 0:
            value = work[row, 1]*normal[i]
        elif degree == 0 and order == 1:
            value = work[row, 4]*normal[i]
        else:
            tangent, radial = int(2), int(3)
            if order == 1:
                tangent, radial = 5, 6
            elif order == 2:
                tangent, radial = 7, 8
            t = work[row, tangent]
            value = (work[row, radial]-t)*normal[i]*normal[j]
            if i == j:
                value += t
            if wp.static(cylinder):
                axial = work[row, 9]
                if order == 1:
                    axial = work[row, 0]
                elif order == 2:
                    axial = real(0.)
                value += (axial-t)*axis[i]*axis[j]
        return value

    @wp.kernel
    def batch(distances: wp.array(dtype=real), radii: wp.array(dtype=real),
              supports: wp.array(dtype=real), normals: wp.array(dtype=vec),
              axes: wp.array(dtype=vec), plan: Plan,
              requests: wp.array2d(dtype=int), work: wp.array2d(dtype=real),
              out: wp.array2d(dtype=real)):
        row = wp.tid()
        element(distances[row], radii[row], supports[row], plan, work, row)
        for col in range(out.shape[1]):
            out[row, col] = select(work, row, normals[row], axes[row],
                                   requests[col, 0], requests[col, 1],
                                   requests[col, 2], requests[col, 3])

    return SimpleNamespace(real=real, vec=vec, pair=pair, Plan=Plan,
                           element=element, select=select, batch=batch)


class _RoundEvaluator:
    def __init__(self, requests=None, *, kernel='w2', precision='float32',
                 nodes=None, solid='inside', device='cpu'):
        if kernel not in KERNELS:
            raise ValueError('supported kernels are w2, w4, w6 and cubic')
        if nodes is None:
            nodes = 32 if self.kind == 'cylinder' and kernel == 'cubic' and precision == 'float64' else 24
        if not isinstance(nodes, int) or isinstance(nodes, bool) or not 8 <= nodes <= 64:
            raise ValueError('integer quadrature order in 8..64 required')
        self.requests = baseline(self.dimension) if requests is None else tuple(requests)
        metadata = []
        for req in self.requests:
            if (not isinstance(req, Request) or len(req.alpha) != self.dimension or
                    sum(req.alpha)+len(req.derivative) > 2):
                raise ValueError('round evaluators support the standard baseline and subsets only')
            ids = [i for i, count in enumerate(req.alpha) for _ in range(count)]+list(req.derivative)
            metadata.append([sum(req.alpha), *(ids+[0, 0])[:2], len(req.derivative)])
        self.kernel, self.precision, self.nodes, self.solid = kernel, precision, nodes, solid
        self.device = wp.get_device(device)
        self.api = api = functions(self.kind, precision, solid)
        self.metadata = wp.array(np.array(metadata, dtype=np.int32).reshape(-1, 4),
                                 dtype=int, device=self.device)
        if self.kind == 'circle':
            reference = disk.DiskQuadratureEvaluator(self.requests, kernel=kernel,
                precision=precision, nodes=nodes, device=self.device)
            self.plan = reference.plan
        else:
            bounds, coefficients, constants = projected_profiles(kernel)
            self.plan = api.Plan()

            def paired(values):
                values = np.asarray(values, dtype=np.float64)
                high = values.astype(np.float32).astype(np.float64) if precision.startswith('float32') else values
                low = values-high if precision == 'float32_compensated' else np.zeros_like(values)
                return np.stack([high, low], axis=-1)

            kw = dict(device=self.device)
            # |T_k(x)| <= 1: the omitted coefficient tail directly bounds the
            # absolute profile perturbation on its declared interval. This is
            # a profile budget, not a bound on the completed flux quadrature.
            budget = 1e-15 if precision == 'float64' else 1e-9
            lengths = np.full(coefficients.shape[:2], coefficients.shape[2], dtype=np.int32)
            for p in range(coefficients.shape[0]):
                for j in range(5):
                    tail = 0.
                    while lengths[p, j] > 1:
                        k = lengths[p, j]-1
                        if tail+abs(coefficients[p, j, k]) > budget:
                            break
                        tail += abs(coefficients[p, j, k])
                        lengths[p, j] -= 1
            self.plan.bounds = wp.array(np.column_stack([bounds[:-1], bounds[1:]]), dtype=api.pair, **kw)
            self.plan.coefficients = wp.array(paired(coefficients), dtype=api.pair, **kw)
            self.plan.lengths = wp.array(lengths, dtype=int, **kw)
            self.plan.offsets = wp.array(paired(np.zeros((len(bounds)-1, 3))), dtype=api.pair, **kw)
            self.plan.constants = wp.array(paired(constants), dtype=api.pair, **kw)
            x, w = np.polynomial.legendre.leggauss(nodes)
            self.plan.nodes = wp.array(paired(x), dtype=api.pair, **kw)
            self.plan.weights = wp.array(paired(w), dtype=api.pair, **kw)
        self.accuracy_status = 'fixed-order numerical circle flux; validate order for the intended input range'

    def prepare(self, distances, normals, supports, *, radii, axes=None):
        """Freeze reduced geometry, allocating reusable device arrays.

        distances = centre/axis distance minus radius, positive outside.
        normals point from the centre/axis to the query. Cylinders additionally
        require unit axes perpendicular to normals. At the axis any such normal
        is equivalent. Scalars and directions broadcast over queries.
        """
        d = np.atleast_1d(np.asarray(distances, dtype=float))
        if d.ndim != 1:
            raise ValueError('distances must be a scalar or vector')
        count = len(d)
        try:
            n = np.broadcast_to(np.asarray(normals, dtype=float), (count, self.dimension)).copy()
            h = np.broadcast_to(np.asarray(supports, dtype=float), (count,)).copy()
            r = np.broadcast_to(np.asarray(radii, dtype=float), (count,)).copy()
            if self.kind == 'cylinder':
                if axes is None:
                    raise ValueError('cylinders require unit axes')
                a = np.broadcast_to(np.asarray(axes, dtype=float), (count, 3)).copy()
            else:
                if axes is not None:
                    raise ValueError('circles do not take cylinder axes')
                a = np.zeros((count, 3))
                n = np.pad(n, ((0, 0), (0, 1)))
        except ValueError as exc:
            raise ValueError('incompatible round geometry or missing/unexpected axes') from exc
        if (not all(np.isfinite(v).all() for v in (d, n, a, h, r)) or
                np.any(h <= 0) or np.any(r <= 0) or np.any(d < -r)):
            raise ValueError('finite inputs, positive radius/support and distance >= -radius required')
        tol = 1e-6 if self.precision.startswith('float32') else 1e-12
        if not np.allclose(np.linalg.norm(n, axis=1), 1., rtol=0., atol=tol):
            raise ValueError('normals must be unit outward vectors')
        n /= np.linalg.norm(n, axis=1)[:, None]
        if self.kind == 'cylinder':
            if (not np.allclose(np.linalg.norm(a, axis=1), 1., rtol=0., atol=tol) or
                    np.any(abs(np.sum(a*n, axis=1)) > tol)):
                raise ValueError('cylinder axes must be unit and perpendicular to normals')
            a /= np.linalg.norm(a, axis=1)[:, None]
            n -= np.sum(a*n, axis=1)[:, None]*a
            n /= np.linalg.norm(n, axis=1)[:, None]
        dtype = np.float32 if self.precision.startswith('float32') else np.float64
        lower = 1e-2 if dtype == np.float32 else 1e-4
        with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
            if np.any(r/h < lower) or np.any(r/h > 1e4):
                raise ValueError('radius/support outside round conditioning policy')
            dd, hh, rr = [v.astype(dtype) for v in (d, h, r)]
            square = hh*hh
            finite = (all(np.isfinite(v).all() for v in (dd, hh, rr, dd/hh, rr/hh, square, 1/square))
                      and np.all(square > 0))
        if not finite:
            raise ValueError('round inputs/support scaling exceed finite storage precision')
        return RoundBatch(self, d, n, a, h, r)

    def evaluate(self, distances, normals, supports, **kwargs):
        batch = self.prepare(distances, normals, supports, **kwargs)
        batch.launch()
        return batch.numpy()


class CircleEvaluator(_RoundEvaluator):
    """15-channel 2D fluid baseline; fixed-order regular circle flux."""
    kind, dimension, method = 'circle', 2, 'fixed-circle-flux'


class CylinderEvaluator(_RoundEvaluator):
    """28-channel infinite-cylinder baseline; projected 3D kernel circle flux."""
    kind, dimension, method = 'cylinder', 3, 'projected-cylinder-flux'


class RoundBatch:
    """Frozen input arrays; allocation-free launch, explicit output readback."""
    def __init__(self, evaluator, d, n, a, h, r):
        self.evaluator, self.count = evaluator, len(d)
        api, device = evaluator.api, evaluator.device
        self.distances = wp.array(d, dtype=api.real, device=device)
        self.normals = wp.array(n, dtype=api.vec, device=device)
        self.axes = wp.array(a, dtype=api.vec, device=device)
        self.supports = wp.array(h, dtype=api.real, device=device)
        self.radii = wp.array(r, dtype=api.real, device=device)
        self.work = wp.empty((self.count, 10), dtype=api.real, device=device)
        self.values = wp.empty((self.count, len(evaluator.requests)), dtype=api.real, device=device)

    @property
    def bytes(self):
        return sum(v.capacity for v in (self.distances, self.normals, self.axes,
                                        self.supports, self.radii, self.work, self.values))

    def launch(self):
        ev = self.evaluator
        if self.count and len(ev.requests):
            wp.launch(ev.api.batch, self.count,
                      inputs=[self.distances, self.radii, self.supports, self.normals,
                              self.axes, ev.plan, ev.metadata, self.work, self.values],
                      device=ev.device)
        return self.values

    def numpy(self):
        return self.values.numpy()
