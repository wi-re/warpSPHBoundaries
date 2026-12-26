"""CUDA scaling of Fluxbridge gas images, validation and search reach.

Repeat Maple 108's radial witnesses and lower-left gas rows from the
registered bowShock box. Include signed radial and planar witness pairs in
the same geometries. Maple 128 supplies an oblique wedge and a cross-face
convex image in the Sod channel. The typed evaluator uses prebuilt adjacency,
one donor per query, and live clipping. Validation includes clearing maximum
depth before each launch. Reach includes initializing the search radii to the
physical supports before each launch.

    warpSPHCore_PRECISION=float32 python scripts/bench_crk_images.py --device cuda:0
    warpSPHCore_PRECISION=float64 python scripts/bench_crk_images.py --device cuda:0
"""

import argparse
import json
import sys
from types import SimpleNamespace

from mpmath import mp
import torch
import warp as wp
from warpSPHCore._models import DomainDescription
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import get_torch_precision, scalar_t

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2

from driver_support import ROOT


@wp.kernel(enable_backward=False)
def _images(rows: fb.InteractionRows, donors: wp.array(dtype=vec2), depth: wp.array(dtype=scalar_t),
            out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    positions = vec2(scalar_t(0))
    normals = vec2(scalar_t(0))
    second_normals = vec2(scalar_t(0))
    weights = scalar_t(0)
    count = int(0)
    h = rows.supports[i]
    image_band = h + depth[0]
    for candidate in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, candidate)
        for mode in range(fb.image_count(rows)):
            geometry = fb.image_geometry(rows, hit, mode)
            if geometry.active and geometry.distance < image_band:
                image = fb.reflect_image(geometry, donors[i], rows)
                offset = image.position - geometry.query
                if image.active and wp.dot(offset, offset) < h * h:
                    positions += image.position
                    normals += image.normal
                    second_normals += image.second_normal
                    weights += image.jacobian
                    count += 1
    out[i, 0] = positions[0]
    out[i, 1] = positions[1]
    out[i, 2] = normals[0]
    out[i, 3] = normals[1]
    out[i, 4] = second_normals[0]
    out[i, 5] = second_normals[1]
    out[i, 6] = weights
    out[i, 7] = scalar_t(count)


# Query/donor lattice indices and expected candidate/active-map counts.
WORKLOADS = {
    "radial": ("discs", ((31, 87), (58, 101)), ((28, 90), (57, 105)), 1, 1),
    # Maple 125. The expanding wake reaches H > R. Check equality too.
    "radial-at-radius": ("discs", ((61, 93),), ((46, 121),), 1, 1),
    "radial-wide": ("discs", ((61, 93),), ((46, 121),), 1, 1),
    "plane": ("polygons", ((0, 92),), ((1, 92),), 1, 1),
    "corner": ("polygons", ((0, 0),), ((1, 1),), 2, 3),
    # These reciprocal pairs have real separation above H although each
    # reflected donor is inside H. One real row lies on each side.
    "signed-radial": ("discs", ((26, 92), (32, 92)), ((32, 92), (26, 92)), 1, 1),
    "signed-plane": ("polygons", ((4, 92), (-2, 93)), ((-2, 93), (4, 92)), 1, 1),
    # Opposite face violations require more than H + 2P. Only the double
    # reflection is inside H (the sharp family in Maple 125).
    "signed-corner": ("polygons", ((3.5, -2), (-2, 3.5)), ((-2, 3.5), (3.5, -2)), 2, 1),
}
POLYGON_WORKLOADS = ("convex-wedge", "convex-cross-face")


def _geometry(device, polygon=None):
    length, height = (2.6, 1.2) if polygon is None else (2.0, 1.0)
    dx = length / 400

    def tensor(values):
        return torch.tensor(values, device=device, dtype=get_torch_precision())

    lower = tensor([0, -height / 2])
    upper = tensor([length, height / 2])
    domain = DomainDescription(lower, upper, torch.zeros(2, device=device, dtype=torch.bool), 2)
    corners = tensor([[0, -height / 2], [0, height / 2],
                      [length, height / 2], [length, -height / 2]])
    box = fb.Discretization("polygons", torch.stack((corners, corners.roll(-1, 0)), dim=1))
    if polygon is None:
        centre = tensor([[0.3, 0]])
        radius = tensor([0.1])
        obstacle = fb.Discretization("discs", centre[:, None], radius)
    else:
        # Maple 128 uses binary-exact transforms for its oriented witnesses.
        if polygon == "convex-wedge":
            centre, radius = tensor([[5/4, 0]]), tensor([5/32])
            vertices = tensor([[-1, 0], [1, -1], [1, 1]])
        else:
            centre, radius = tensor([[3/4, -1/4]]), tensor([1/2])
            vertices = tensor([[0, 0], [1, 0], [1, 1], [0, 1]])
        vertices = centre + radius * vertices
        obstacle = fb.Discretization("polygons", torch.stack((vertices, vertices.roll(-1, 0)), dim=1))
    descriptors = (obstacle, box) if polygon is None else (box, obstacle)
    bodies = tuple(SimpleNamespace(discretization=item) for item in descriptors)
    fb.require_terms(bodies, {fb.Term.reflected_image}, KernelFunctions.B7, domain)
    groups = fb.ElementGroups(bodies, device=str(device))
    groups.update(torch.eye(3, device=device, dtype=lower.dtype).repeat(len(bodies), 1, 1))
    return groups, domain, centre[0], radius[0], dx


def _reference(name, donors, centre, radius, floor):
    """Evaluate the Maple 108/109 radial map and exact axis-aligned mirrors."""
    expected = []
    with mp.workdps(50):
        cx, cy = map(mp.mpf, centre.tolist())
        r, bottom = mp.mpf(radius.item()), mp.mpf(floor.item())
        for row in donors.tolist():
            x, y = map(mp.mpf, row)
            if WORKLOADS[name][0] == "discs":
                vx, vy = x - cx, y - cy
                distance = mp.sqrt(vx * vx + vy * vy)
                nx, ny = vx / distance, vy / distance
                image_radius = 2 * r - distance
                values = cx + image_radius * nx, cy + image_radius * ny, nx, ny, 0, 0, image_radius / distance, 1
            elif name in ("plane", "signed-plane"):
                values = -x, y, 1, 0, 0, 0, 1, 1
            elif name == "signed-corner":
                values = -x, 2 * bottom - y, 0, 1, 1, 0, 1, 1
            else:
                # Left, bottom and their shared corner. The bottom edge owns
                # the corner, so the corner's second normal is the left normal.
                values = -x, y + 2 * (2 * bottom - y), 1, 2, 1, 0, 3, 3
            expected.append(tuple(map(float, values)))
    return donors.new_tensor(expected)


def _reference_depth(name, samples, centre, radius, floor):
    if name == "signed-corner":
        return max(-samples[1, 0].item(), floor.item() - samples[0, 1].item())
    if name == "signed-plane":
        # The left edge is at x = 0 and the other three gaps are positive.
        return -samples[1, 0].item()
    if name == "signed-radial":
        with mp.workdps(50):
            x, y = map(mp.mpf, samples[1].tolist())
            cx, cy = map(mp.mpf, centre.tolist())
            return float(mp.mpf(radius.item()) - mp.sqrt((x - cx) ** 2 + (y - cy) ** 2))
    return 0.0


def _repeat(rows, size):
    repeats = (size + rows.shape[0] - 1) // rows.shape[0]
    return rows.repeat(repeats, 1)[:size]


def _polygon_samples(name, centre, radius):
    """Maple 128's exact world-space images on the same binary inputs."""
    if name == "convex-wedge":
        rows = [[-1/8, -3/4], [-1/16, -5/8], [1/16, -3/8]]
        with mp.workdps(50):
            normal = (-float(1 / mp.sqrt(5)), -float(2 / mp.sqrt(5)))
        support, weight, candidates = 5/32, 1.0, 4
    else:
        rows = [[-1/16, 11/16], [3/8, -11/32], [3/8, 11/32]]
        normal = (0.0, -1.0)
        support, weight, candidates = 9/32, 11/24, 7
    samples = centre + radius * centre.new_tensor(rows)
    expected = torch.cat((samples[2:3], centre.new_tensor([[*normal, 0, 0, weight, 1]])), dim=1)
    return samples[:1], samples[1:2], expected, support, candidates


def _workload(name, size, groups, domain, centre, radius, dx):
    polygon = name in POLYGON_WORKLOADS
    if polygon:
        kind, image_count = "polygons", 1
        position_samples, donor_samples, expected, support, candidate_count = _polygon_samples(name, centre, radius)
    else:
        kind, query_indices, donor_indices, candidate_count, image_count = WORKLOADS[name]
        position_samples = (centre.new_tensor(query_indices) + 0.5) * dx + domain.min
        donor_samples = (centre.new_tensor(donor_indices) + 0.5) * dx + domain.min
        expected = _reference(name, donor_samples, centre, radius, domain.min[1])
        support = 4 * dx
    positions = _repeat(position_samples, size)
    donors = _repeat(donor_samples, size)
    supports = positions.new_full((size,), support)
    if name == "radial-at-radius":
        supports.copy_(radius)
    elif name == "radial-wide":
        supports.copy_(1.1 * radius)
    # The signed and cross-face queries can see images whose owner is
    # farther than H. The prebuilt CSR includes that extra reach.
    signed = name.startswith("signed-")
    verlet_scale = 3.0 if polygon else (1.5 if signed else 1.0)
    adjacency = fb.build_adjacency(groups[kind], positions, supports, domain, capacity=None,
                                   verlet_scale=verlet_scale)
    status = wp.to_torch(adjacency.status)
    if status.item() or adjacency.csr.numEdges != size * candidate_count:
        raise RuntimeError(f"Invalid or mismatched {name} candidate batch")

    def evaluate(kernel, inputs=(), outputs=(), result=status):
        fb.evaluate({kind: adjacency}, positions, supports, domain, operation={kind: kernel},
                    status=status, inputs=inputs, outputs=outputs)
        return result

    def valid_status(_):
        if status.item() != 0:
            raise RuntimeError(f"{name} failed the Fluxbridge stage status check")

    depth = supports.new_zeros(1)
    depth_array = wp.from_torch(depth)
    expected_depth = _reference_depth(name, position_samples, centre, radius, domain.min[1])
    eps = torch.finfo(supports.dtype).eps

    def validate_geometry():
        depth.zero_()
        return evaluate(fb.validate_reflection, outputs=(depth_array,), result=depth)

    def valid_depth(result):
        valid_status(status)
        torch.testing.assert_close(result, result.new_tensor([expected_depth]), atol=8 * eps, rtol=0.0)

    valid_depth(validate_geometry())

    out = positions.new_empty((size, 8))
    image_inputs = (wp.from_torch(donors, dtype=vec2), depth_array)
    image_outputs = (wp.from_torch(out),)

    def valid_images(result):
        valid_status(status)
        # Inspect both ends of the repeated pattern outside the timed stream.
        width = min(len(expected), size)
        torch.testing.assert_close(result[:width], expected[:width], atol=32 * eps, rtol=0.0)
        sample_rows = torch.arange(size - width, size, device=result.device) % len(expected)
        torch.testing.assert_close(result[-width:], expected[sample_rows], atol=32 * eps, rtol=0.0)

    yield ("images", _images, lambda: evaluate(_images, image_inputs, image_outputs, out),
           valid_images, adjacency.csr.numEdges, size * image_count, 8 * out.element_size())

    if name != "plane":
        yield ("validation", fb.validate_reflection, validate_geometry, valid_depth,
               size * len(groups[kind]), None, 0)

    if kind == "discs" or signed or polygon:
        reach = torch.empty_like(supports)
        reach_outputs = (wp.from_torch(reach),)
        real_distance = (position_samples.double() - donor_samples.double()).norm(dim=1)
        image_distance = (position_samples.double() - expected[:, :2].double()).norm(dim=1)
        if not (image_distance < supports[0]).all().item():
            raise RuntimeError(f"{name} does not have an image inside physical support")
        if name != "convex-wedge" and not (real_distance > supports[0]).all().item():
            raise RuntimeError(f"{name} does not exercise image-specific search reach")

        def search_reach():
            reach.copy_(supports)
            return evaluate(fb.reflection_search_support, inputs=(depth_array,), outputs=reach_outputs, result=reach)

        def valid_reach(result):
            valid_status(status)
            witness_reach = result[:len(expected)]
            if signed:
                # Core takes the larger radius of the two endpoints.
                witness_reach = witness_reach.max()
            if not (witness_reach > real_distance).all().item():
                raise RuntimeError(f"{name} reach excludes an active reflected donor")
            if not (torch.isfinite(result) & (result >= supports)).all().item():
                raise RuntimeError(f"Invalid {name} search reach")

        yield ("search-reach", fb.reflection_search_support, search_reach,
               valid_reach, size, None, reach.element_size())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--levels", type=int, nargs="+", default=list(range(10, 21)))
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--resources", action="store_true")
    args = parser.parse_args()
    device = wp.get_device(args.device)
    if not device.is_cuda:
        parser.error("CRK image throughput is measured on CUDA.")
    if min(args.levels) < 1 or min(args.calls, args.repeats) < 1:
        parser.error("Levels, calls and repeats must be positive.")

    sys.path.insert(0, str(ROOT.parent / "warpSPHCore" / "scripts" / "benchmarks"))
    from _single_device import measure

    precision = scalar_t.__name__
    levels = "_".join(map(str, args.levels))
    folder = ROOT / "results" / "crk-image-throughput" / f"{precision}-{str(device).replace(':', '')}-{levels}"
    folder.mkdir(parents=True, exist_ok=True)
    records, kernels = [], {}
    torch_device = wp.device_to_torch(device)
    with torch.cuda.device(torch_device):
        geometry = _geometry(torch_device)
        workloads = dict.fromkeys(WORKLOADS, geometry)
        workloads.update((name, _geometry(torch_device, name)) for name in POLYGON_WORKLOADS)
        for level in args.levels:
            size = 2**level
            for name, geometry in workloads.items():
                for action, kernel, launch, validate, interactions, images, output_bytes in _workload(
                        name, size, *geometry):
                    timing = measure(launch, torch_device, warmup=3, repeats=args.repeats,
                                     calls=args.calls, validate=validate)
                    stream_ms = timing["stream_ms"]["median"]
                    rate = interactions / stream_ms / 1000
                    records.append(dict(operator=action, workload=name, queries=size, interactions=interactions,
                                        active_images=images, output_bytes_per_query=output_bytes,
                                        million_interactions_per_second=rate, **timing))
                    kernels[action] = kernel
                    print(f"{precision} {name} {action} N={size} {stream_ms:.4f} ms {rate:.3f} M interactions/s",
                          flush=True)
        if args.resources:
            from kernel_resources import capture

            for action, kernel in kernels.items():
                out_dir = folder / action
                out_dir.mkdir(exist_ok=True)
                capture(kernel, device, 256, out_dir)
    info = dict(precision=precision, device=device.name, architecture=device.arch, levels=args.levels,
                calls=args.calls, repeats=args.repeats, results=records)
    (folder / "throughput.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
