"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Persistent solid-simplex search and moment cache for a simulation stage."""
from functools import lru_cache

import warp as wp

from .device_adjacency import _array
from .device_search import MAX_SEARCH_BYTES


@lru_cache(None)
def _kernels(dimension, kernel, precision, bundle, registers, conditioning):
    from .solid import solid_functions
    api = solid_functions(dimension, kernel, precision, bundle, registers, conditioning)
    real, vec, Geometry = api.real, api.vec, api.Geometry
    vector = {(2, 'float32'): wp.vec2f, (2, 'float64'): wp.vec2d,
              (3, 'float32'): wp.vec3f, (3, 'float64'): wp.vec3d}[dimension, precision]
    element = api.element
    has_cov = bundle not in ('density', 'pressure')

    @wp.kernel(module='unique', cuda_max_registers=registers,
               module_options={'enable_backward': False, 'fuse_fp': True, 'max_unroll': 1})
    def evaluate(q: wp.array(dtype=wp.vec3d), h: wp.array(dtype=wp.float64),
                 queries: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=wp.vec3d),
                 offsets: wp.array(dtype=wp.int64), n: int, status: wp.array(dtype=int),
                 geometry: Geometry, pairs: wp.array2d(dtype=real)):
        i = wp.tid()
        if status[0] == 0 and wp.int64(i) < offsets[n]:
            qi = queries[i]
            x = q[qi] - shifts[i]
            ignored = element(vec(x), real(h[qi]), elements[i], pairs, i, geometry)

    @wp.kernel(module='unique', module_options={'enable_backward': False})
    def assemble(pairs: wp.array2d(dtype=real), offsets: wp.array(dtype=wp.int64),
                 status: wp.array(dtype=int), aggregate: wp.array2d(dtype=real)):
        channel, query = wp.tid()
        total = real(0)
        if status[0] == 0:
            j = offsets[query]
            while j < offsets[query + 1]:
                total += pairs[channel, j]
                j += wp.int64(1)
        aggregate[channel, query] = total

    @wp.kernel(module='unique', module_options={'enable_backward': False})
    def contract(aggregate: wp.array2d(dtype=real), coefficients: wp.array(dtype=real),
                 gradients: wp.array(dtype=vector), status: wp.array(dtype=int), out: wp.array(dtype=vector)):
        i = wp.tid()
        value = vector(real(0))
        if status[0] == 0:
            for a in range(dimension):
                value[a] = coefficients[i] * aggregate[1 + a, i]
            if wp.static(has_cov):
                index = 1 + dimension
                for a in range(dimension):
                    for b in range(a, dimension):
                        covariance = aggregate[index, i]
                        value[a] += covariance * gradients[i][b]
                        if a != b:
                            value[b] += covariance * gradients[i][a]
                        index += 1
        out[i] = value
    return evaluate, assemble, contract, vector


class SolidStep:
    """One mutable geometry/moment snapshot, reused across pressure iterations.

    Construct using ``SolidEvaluator.simulation``. ``update`` rebuilds particle
    CSR and evaluates all geometry-only integrals once. Read ``aggregate``
    ([channel, query], see ``labels``), or call ``contract`` repeatedly to compute
    ``coefficient * G + Cov @ gradient`` without any search or flux evaluation.
    The result is a raw integral; solver-specific pressure/density/BC factors
    belong to the consumer. ``bundle='lean'`` is sufficient for lambda/G/Cov.

    Explicit update is mandatory after particle motion, reordering or support
    changes. Static mesh changes require a new evaluator. Arrays are reused and
    overwritten, so this object is one snapshot, not a history. Invalid builds
    zero aggregates (and subsequent contractions); inspect status or call
    check() before using a step in a solver. Zero results on failure are not a
    valid boundary solve.
    """
    def __init__(self, evaluator, query_count, pair_capacity, *, periods=None):
        from .device_search import DeviceSearch
        search = evaluator.search
        if search is None:
            search = getattr(evaluator, '_simulation_search', None)
            if search is None:
                search = DeviceSearch(evaluator.geometry, device=evaluator.device)
                evaluator._simulation_search = search
        self.evaluator = evaluator
        self.adjacency = search.workspace(query_count, pair_capacity, periods=periods, precision=evaluator.api.precision)
        api = evaluator.api
        self.query_count = self.adjacency.query_count
        self.pair_capacity = self.adjacency.pair_capacity
        self.device = evaluator.device
        self.labels = api.labels
        self.status = self.adjacency.status
        self._evaluate, self._assemble, self._contract, self.vector = _kernels(
            api.dimension, evaluator.kernel, api.precision, api.bundle, evaluator.registers, api.conditioning)
        n, k = self.query_count, self.pair_capacity
        scalar_bytes = 4 if api.precision == 'float32' else 8
        if self.adjacency.array_bytes + (api.channels * (k + n) + 2 * api.dimension * n) * scalar_bytes > MAX_SEARCH_BYTES:
            raise ValueError('solid simulation workspace exceeds 1 GiB budget')
        self.pairs = wp.empty((api.channels, k), dtype=api.real, device=self.device)
        self.aggregate = wp.zeros((api.channels, n), dtype=api.real, device=self.device)
        self.contraction = wp.zeros(n, dtype=self.vector, device=self.device)
        self._zero_gradient = wp.zeros_like(self.contraction)
        self._ready = False

    @property
    def array_bytes(self):
        """Workspace arrays, excluding shared prepared geometry/BVH internals."""
        return self.adjacency.array_bytes + sum(a.capacity for a in
            (self.pairs, self.aggregate, self.contraction, self._zero_gradient))

    def update(self, positions, supports):
        """Rebuild adjacency and cached moments from current device inputs."""
        a, e = self.adjacency, self.evaluator
        a.update(positions, supports)
        if self.pair_capacity:
            wp.launch(self._evaluate, self.pair_capacity, inputs=[a.positions, a.supports, a.query,
                      a.element, a.shift, a.offsets, self.query_count, a.status, e.prepared, self.pairs], device=self.device)
        if self.query_count:
            wp.launch(self._assemble, (len(self.labels), self.query_count),
                      inputs=[self.pairs, a.offsets, a.status, self.aggregate], device=self.device)
        self._ready = True
        return self

    def check(self):
        """Explicit synchronizing check, including required capacity on overflow."""
        return self.adjacency.check()

    def contract(self, coefficients, gradients=None):
        """Return reusable device vector buffer: coefficient*G + Cov@gradient.

        No integral/search kernels run here. Coefficients and gradients may
        change every pressure iteration; geometry moments stay fixed. The
        density-only bundle has no G; gradient input requires a Cov bundle.
        """
        if not self._ready:
            raise RuntimeError('call update before contracting moments')
        api = self.evaluator.api
        if api.bundle == 'density':
            raise ValueError('pressure contraction needs a bundle containing G')
        if gradients is not None and api.bundle == 'pressure':
            raise ValueError('gradient contraction needs a bundle containing Cov')
        _array(coefficients, api.real, self.query_count, self.device, 'coefficients')
        if gradients is None:
            gradients = self._zero_gradient
        _array(gradients, self.vector, self.query_count, self.device, 'gradients')
        if self.query_count:
            wp.launch(self._contract, self.query_count, inputs=[self.aggregate, coefficients, gradients,
                      self.status, self.contraction], device=self.device)
        return self.contraction
