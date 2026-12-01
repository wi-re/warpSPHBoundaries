"""Measure elementary edge occupancy on supplied triangles and oriented loops."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.edges.occupancy import (
    occupancy_edge_chart,
    occupancy_interval,
    segment_occupancy_flux,
    signed_chord_angle,
)
from warpSPHBoundaries.fluxbridge.triangles.search import cross
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


@wp.kernel(enable_backward=False)
def triangles(vertices: wp.array2d(dtype=vec2), queries: wp.array(dtype=vec2),
              supports: wp.array(dtype=scalar_t), kernels: wp.array(dtype=wp.int32),
              out: wp.array(dtype=scalar_t)):
    i = wp.tid()
    a, b, c = vertices[i, 0], vertices[i, 1], vertices[i, 2]
    orientation = wp.sign(cross(b - a, c - a))
    if orientation == scalar_t(0):
        out[i] = scalar_t(0)
        return
    q, h, k = queries[i], supports[i], kernels[i]
    da, a0, a1 = occupancy_edge_chart(q, a, b, h)
    db, b0, b1 = occupancy_edge_chart(q, b, c, h)
    dc, c0, c1 = occupancy_edge_chart(q, c, a, h)
    inside = wp.min(orientation * da, wp.min(orientation * db, orientation * dc))
    base = scalar_t(0)
    if inside > scalar_t(0):
        base = scalar_t(1)
    elif inside == scalar_t(0):
        theta = signed_chord_angle(da, a0, a1) + signed_chord_angle(db, b0, b1) + signed_chord_angle(dc, c0, c1)
        base = orientation * theta / (scalar_t(2) * wp.atan2(scalar_t(0), scalar_t(-1)))
    flux = occupancy_interval(da, a0, a1, k) + occupancy_interval(db, b0, b1, k) + occupancy_interval(dc, c0, c1, k)
    out[i] = base - orientation * flux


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
