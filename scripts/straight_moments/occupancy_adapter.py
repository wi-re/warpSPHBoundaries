"""Measure elementary edge occupancy on supplied triangles and oriented loops."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.edges.occupancy import segment_occupancy_flux
from warpSPHBoundaries.fluxbridge.triangles.terms import triangle_kernel_occupancy
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


@wp.kernel(enable_backward=False)
def triangles(vertices: wp.array2d(dtype=vec2), queries: wp.array(dtype=vec2),
              supports: wp.array(dtype=scalar_t), kernels: wp.array(dtype=wp.int32),
              out: wp.array(dtype=scalar_t)):
    i = wp.tid()
    out[i] = triangle_kernel_occupancy(queries[i], supports[i], vertices, i, kernels[i])


@wp.kernel(enable_backward=False)
def polygons(vertices: wp.array2d(dtype=vec2), queries: wp.array(dtype=vec2),
             supports: wp.array(dtype=scalar_t), kernels: wp.array(dtype=wp.int32),
             offsets: wp.array(dtype=wp.int32), bases: wp.array(dtype=scalar_t),
             out: wp.array(dtype=scalar_t)):
    i = wp.tid()
    flux = scalar_t(0)
    for edge in range(offsets[i], offsets[i + 1]):
        flux += segment_occupancy_flux(queries[i], vertices[edge, 0], vertices[edge, 1], supports[i], kernels[i])
    out[i] = bases[i] - flux


def prepare(rows):
    cases, names = zip(*rows, strict=True)
    device = wp.get_device()
    dim = len(cases)
    out = wp.empty(dim, dtype=scalar_t, device=device)
    state = [wp.array([c["query"] for c in cases], dtype=vec2, device=device),
             wp.array([c["h"] for c in cases], dtype=scalar_t, device=device),
             wp.array([KernelFunctions[name].value for name in names], dtype=wp.int32, device=device)]
    if "triangle" in cases[0]:
        vertices = wp.array([c["triangle"] for c in cases], dtype=vec2, device=device)
        return triangles, dim, [vertices, *state], [out]
    vertices, offsets = [], [0]
    for case in cases:
        for loop in case["loops"]:
            vertices.extend(zip(loop, loop[1:] + loop[:1], strict=True))
        offsets.append(len(vertices))
    edges = wp.array(vertices, dtype=vec2, device=device)
    spans = wp.array(offsets, dtype=wp.int32, device=device)
    bases = wp.array([c["base"] for c in cases], dtype=scalar_t, device=device)
    return polygons, dim, [edges, *state, spans, bases], [out]


def evaluate(cases, kernels):
    rows = [(case, k) for case in cases for k in kernels]
    operation, dim, inputs, outputs = prepare(rows)
    wp.launch(operation, dim, inputs=inputs, outputs=outputs, device=wp.get_device())
    return {(case["id"], k): [value] for (case, k), value in zip(rows, outputs[0].list(), strict=True)}


def evaluate_polygons(cases, kernels):
    return evaluate(cases, kernels)


def prepare_benchmark(cases, kernel):
    return prepare([(case, kernel) for case in cases])
