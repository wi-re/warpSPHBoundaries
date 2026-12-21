# Boundary validation

Write validation output and benchmark measurements under the checkout’s
git-ignored `results/` directory. Commit the inputs, independent references
and runnable drivers. The original local experiment reports are indexed in
[the evidence archive](../results/consistency-audit/history/validation.md).
The reports and their original relative paths are also recoverable from
commit `ffd65ec`.

[Published studies](../../warpSPHCases/docs/PAPER_REPRODUCTIONS.md#executable-studies)
own solver comparisons, measurement data and experimental protocols.

## Current checks

The active tests cover world-space placement, particle-to-element adjacency
and the shared element stage on registered warpSPH cases. Run in the
warp environment with CUDA available to exercise the replay check
alongside the CPU and CUDA overlap tests. Set up the matching sibling
revisions in the same Warp environment before installing this library.
Tank and flume studies use wall construction and surface measurements
from warpSPHCases. The CUDA benchmarks load shared helpers directly from
the sibling warpSPHCore and warpSPH checkouts.
[warpSPH installation](../../warpSPH/README.md#install)

```bash
python -m pip install -e '.[test]' -e ../warpSPHCases
warpSPHCore_PRECISION=float32 python -m pytest -q -p no:cacheprovider
warpSPHCore_PRECISION=float64 python -m pytest -q -p no:cacheprovider
maple -q maple/25_element_adjacency.mpl
```

CPU runs of registered cases take minutes each, single-threaded on Warp's
CPU backend, and are marked `slow` (modules marked `registered_case`). During a
step, run the rest in both precisions, plus the test files that
touch the change in full; at a review gate, run everything:

```bash
# per step
warpSPHCore_PRECISION=float32 python -m pytest -q -p no:cacheprovider -m "not slow"
warpSPHCore_PRECISION=float64 python -m pytest -q -p no:cacheprovider -m "not slow"
# review gate: drop -m "not slow"
```

For an unfiltered review gate on a host with room for four workers per run,
install the optional test runner `pytest-xdist`. Group scheduling keeps each
of the Carlson and Gauss modules on one worker so its shared Maple reference
setup runs once per precision. Individual affine cases remain eligible for
parallel execution. Give each precision a fresh Warp cache, a separate
temporary directory and its own report.

```bash
python -m pip install pytest-xdist
mkdir -p results
run_dir="$(mktemp -d "$PWD/results/pytest.XXXXXX")"
OMP_NUM_THREADS=1 warpSPHCore_PRECISION=float32 WARP_CACHE_PATH="$run_dir/warp-float32" \
    python -m pytest -q -p no:cacheprovider -n 4 --dist=loadgroup \
    --basetemp="$run_dir/float32" --junitxml="$run_dir/float32.xml"
OMP_NUM_THREADS=1 warpSPHCore_PRECISION=float64 WARP_CACHE_PATH="$run_dir/warp-float64" \
    python -m pytest -q -p no:cacheprovider -n 4 --dist=loadgroup \
    --basetemp="$run_dir/float64" --junitxml="$run_dir/float64.xml"
```

Report elapsed time separately from summed item durations, which include
overlapping work. A fresh cache includes Warp compilation time for modules
that a warm run can load from disk.

Maple-referenced tests skip without Maple, as in CI. Check the skip count
before using a run as evidence. For the standalone special functions,
run the checks with Maple available and give each Warp process a fresh cache.

```bash
bash maple/verify_scripts.sh 74_gauss_reference_check 75_reciprocal_gamma
mkdir -p results
special_dir="$(mktemp -d "$PWD/results/special-functions.XXXXXX")"
for precision in float32 float64; do
    warpSPHCore_PRECISION="$precision" WARP_CACHE_PATH="$special_dir/pytest-$precision" \
        python -m pytest -q -s tests/test_hypergeometric_library.py tests/test_carlson_library.py
    warpSPHCore_PRECISION="$precision" WARP_CACHE_PATH="$special_dir/benchmark-$precision" \
        python scripts/benchmark_special_functions.py --device cuda:0
done
```

The [Gauss tests](derivations/gauss-hypergeometric.md) require finite
condition estimates and report unresolved cases by region.
The [elliptic tests](derivations/carlson-qualification.md) cover the
normalized Carlson and Legendre charts. Measure wall costs with the
separate wall driver. The former wall inputs in the Gauss benchmark
exercise standalone regression cases.

Run the reciprocal-gamma arithmetic diagnostic in both Core precisions with
Maple and CUDA available. It compares device values and divided differences
with direct Gamma and Psi references from [Maple 75](../maple/75_reciprocal_gamma.mpl).
The scaled divided-difference error uses $u(|G(a)|+|D|)$, where $D$ includes
the rising-factorial prefactor. The relative error also exposes loss of
relative precision near a zero of $D$.

```bash
python tests/test_hypergeometric_library.py
```

The Maple script evaluates the exact rational overlap expectations in
`tests/test_adjacency.py`. The earlier implementation, its tests and its derivations
are preserved at `5092c76:parked`. Use `git show 5092c76:parked/README.md`
to inspect the historical layout.

The registered-case checks also require the sibling warpSPH checkout on
the Python path and Maple on `PATH` or at `MAPLE_BIN`. They run at the cases'
configured resolutions and compare world placements, live overlaps,
owning bodies and periodic levers on selected particle rows against
`maple/26_registered_geometry.mpl`. The channel has multiple triangle or
polygon bodies alongside its fixed disc. The moving-obstacle and driven
square cases use their existing box or circle options to check rotation,
periodic seams and translation. These short probes retain the cases'
sampled walls for the fluid equations. The multi-disc group has an exact
library test and a registered flow case.

`obstaclePair` drives streamwise flow through a periodic box with two fixed
obstacles side by side. At `nx=128` the gap is six particle spacings wide.
The default uses two circles. Run `warpsph-run obstaclePair --upperObstacle box`
for the circle and square, also available as the `circleBox` configuration
variant. The geometry checks compare two discs, a disc with directed edges,
and a disc with an area mesh against Maple. They check the sum from all
geometry dispatches on the same fluid particles in the gap.

`tests/test_continuity_wall.py` qualifies the first boundary operation, the
δ⁺-SPH continuity wall term, on triangle, directed-edge and disc probe bodies.
It evaluates the term read-only at the scheme's region-13 call in `openFlow`,
`movingObstacle`, `drivenSquare` and `obstaclePair`, and compares it against
`maple/27_continuity_wall.mpl` on the same inputs.
`tests/test_wall_laplacian.py` checks the kernel Laplacian `L_0` on the same
stages' boundary adjacencies for triangles and directed edges in
`openFlow`, `movingObstacle` and `obstaclePair`, and for discs in
`obstaclePair`. Its reference is
`maple/54_wall_laplacian.mpl`, which forms `L_0` from the separate area
moments `I_0[W_rr]` and `I_0[K_1]`. `tests/test_wall_viscosity.py` uses
those area moments to check the returned mirror acceleration, each
element's reaction and the reductions by body in both `obstaclePair`
variants, including the square as directed edges and as a triangle mesh.
`tests/test_affine_trace.py` checks
`C − λI` the same way against `maple/62_affine_trace.mpl`: triangles from
the area moments `I_{e_j+e_k}[K_1]` and `I_0[W]`, directed edges from their
exact line share. `tests/test_pressure_wall.py` qualifies the read-only δ⁺
pressure wall against `maple/61_pressure_wall.mpl`. `tests/test_wall_shift.py`
uses `maple/65_element_wall_shift.mpl` to check the read-only exterior
projection at the unshifted accepted positions of both `obstaclePair`
variants. It checks that the inward component is removed and the remaining
shift agrees with Maple, and compares the step with a sampled-only run.
A moving `drivenSquare` element checks the projection on accepted CUDA
replays. For Warp throughput, run
`scripts/bench_continuity_wall.py --device cuda:0` in FP32 and FP64, sweeping
`--levels` through large batches, with `--term laplacian` for `L_0`,
`--term viscosity` for mirror acceleration and reaction reduction, and
`--term pressure` for the pressure caller and its element-to-body load
reduction. `--renormalized` measures the opt-in acceleration with its
reaction channel unmeasured. The pressure timings reuse prepared element
adjacencies. `--term shift` measures the contact-normal projection,
including placement, eager validity checks and the read-only output copy.

The benchmark driver writes to the checkout's `results/` directory.
For viscosity, `--allocation` records compiled CUDA function attributes
and offline spill counts when `ptxas` is available. The sampled-wall and
ghost-particle tests live in [warpSPH](../../warpSPH).

### Disc tensile gradient and CUDA row layout

Run the registered `obstaclePair` check with Maple available as `MAPLE_BIN`.
It compares signed disc contributions in inverse metres, including contact,
both tangencies and `R < h`, on CPU and CUDA in both Core precisions.
From the checkout root with the sibling repositories available:

```bash
export PYTHONPATH="$PWD/src:$PWD/../warpSPHCore/src:$PWD/../warpSPH/src:$PWD/../warpSPHCases/src:$PWD/tests:$PWD/scripts"
export WARPSPHCORE_BACKEND=warp WARPSPHCORE_OPERATORS=warp WARPSPH_FRONTEND_OPERATORS=warp
export NUMBA_CACHE_DIR="$PWD/results/numba-cache" WARP_CACHE_PATH="$PWD/results/warp-cache"
for precision in float32 float64; do
    export warpSPHCore_PRECISION="$precision"
    python -m pytest -q -s tests/test_disc_tensile_gradient.py
    for kernel in Wendland2 Wendland4; do
        for layout in sparse packed; do
            options=()
            if [ "$layout" = packed ]; then
                options+=(--tensile-packed-rows)
            elif [ "$kernel" = Wendland4 ]; then
                options+=(--allocation)
            fi
            python -c 'import warp as wp; wp.config.cuda_output="ptx"; from bench_continuity_wall import main; main()' \
                --device cuda:0 --geometry discs --term tensile --tensile-dispatch \
                --kernel "$kernel" --levels 5 6 7 8 9 10 --repeats 5 "${options[@]}"
        done
    done
done
```

The timed control already checks equality between shared and direct disc
evaluation on each prepared CSR. The following separate diagnostic aligns
the sparse and packed layouts using warpSPH's Morton ordering and compares
the geometry, candidate identities and both gradient outputs bitwise.
Run it in each Core precision with the same `PYTHONPATH`. Its occupied-warp
census is a row-layout statistic and packing also changes memory access.

```bash
python - cuda:0 5 6 7 8 9 10 <<'PY'
import sys

import torch
import warp as wp
from warpSPH.evaluation.layout import morton_order
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from bench_continuity_wall import _channel, _tensile_operations

device = sys.argv[1]
dtype, bits = {wp.float32: (torch.float32, torch.int32),
               wp.float64: (torch.float64, torch.int64)}[scalar_t]
wp.config.cuda_output = "ptx"

def snapshot(level, packed):
    dx = 2.0**-level
    queries, bodies, domain = _channel(dx, dtype, device, "discs", packed_rows=packed)
    supports = queries.new_full((len(queries),), 4 * dx)
    groups = fb.ElementGroups(bodies, device=device)
    groups.update(torch.eye(3, dtype=dtype, device=device).unsqueeze(0))
    group = groups["discs"]
    adjacency = fb.build_adjacency(group, queries, supports, domain)
    boundary = fb.BoundaryAdjacency(tuple(bodies), groups, {"discs": adjacency}, wp.to_torch(adjacency.status))
    order = morton_order(queries, domain)
    csr = adjacency.csr
    degrees = csr.numNeighbors
    assert int(degrees.max()) == 1
    offsets = csr.edgeOffsets[order[degrees[order] == 1]].long()
    values = [queries[order].view(bits), supports[order].view(bits), degrees[order],
              csr.paddedJ[offsets], wp.to_torch(group.world_points).view(bits),
              wp.to_torch(group.radii).view(bits)]
    gradients = torch.empty_like(queries)
    operations = _tensile_operations("discs")
    for kernel in (KernelFunctions.Wendland2, KernelFunctions.Wendland4):
        for name, operation in operations.items():
            boundary.evaluate({"discs": operation}, queries, supports, domain,
                              inputs=(kernel.value,), outputs=(wp.from_torch(gradients, dtype=vec2),))
            if name == "shared":
                assert torch.isfinite(gradients).all()
                original = gradients.clone().view(bits)
            else:
                assert torch.equal(original, gradients.view(bits))
        values.append(gradients[order].view(bits))
    assert int(boundary.status[0]) == 0
    lanes = torch.nn.functional.pad(degrees != 0, (0, (-len(degrees)) % 32)).reshape(-1, 32).sum(1)
    print(level, "packed" if packed else "sparse", "warps by occupied lanes", torch.bincount(lanes).tolist())
    return values

for level in map(int, sys.argv[2:]):
    sparse, packed = snapshot(level, False), snapshot(level, True)
    assert all(torch.equal(a, b) for a, b in zip(sparse, packed, strict=True)), level
    del sparse, packed
PY
```

## Historical experiment sources

The solver reports, equation audits and old case commands are available at
`5092c76:docs`. The original driver sources and substitutions are at
`0ba759f:scripts/experiments`. To inspect a report, use e.g.
`git show 5092c76:docs/dualsphysics-wall-equation-audit.md`.
Use the published studies for current commands.

Cleanup stage 7 removed the 2D Warp prototypes and comparison drivers, the
tank and obstacle case drivers, the HTML and plot report builders and the
notebooks. Their sources and the procedures that ran them are at
`80e009d:scripts`, `80e009d:notebooks` and `80e009d:docs/validation.md`.
Derivation work without a production evaluator is in
[experimental/](../experimental/README.md).

## One-dimensional CRK intervals

Use the matching warpSPH experiment branch and a local Maple executable.
The registered test evaluates the placed box at the rounded input
coordinates on Warp CPU and CUDA. Check that both devices ran in each
precision. The [live comparison](derivations/crk-live.md) then exercises
the solver's completed sums, reaction and work.

Run the CUDA scaling sweep once per Core precision. It repeats the eight
initial `closedBox` queries that overlap the two intervals at the
configured support. The warmed stream interval includes shared
interaction dispatch, analytic evaluation and the particle output
store. The records include the wall-clock and stream timings separately.
The driver measures occupancy, the Owen occupancy and norm pair, and
the full CRK moments. Optional compiled resource records go beside the
timings in `results/crk-interval-throughput/`.

```bash
for precision in float32 float64; do
    export warpSPHCore_PRECISION="$precision"
    MAPLE_BIN="$HOME/maple2026/bin/maple" python -m pytest -q tests/test_crk_intervals.py
    python scripts/bench_crk_intervals.py --device cuda:0 --resources
    python scripts/bench_crk_intervals.py --device cuda:0 --resources --levels 20 21 22 23
done
```

The [Maple interval reference](../maple/crk_interval_terms.mpl) integrates
the exact B7 pieces in world coordinates with `directIntegrals`. For a
primal comparison, pass the representable endpoint, query and support
values as exact binary rationals. The [interval derivation](derivations/crk-intervals.md)
specifies the signs and includes a registered-case example.

## Planar first moments and C2 occupancy

`tests/test_first_wall_moments.py` checks the first kernel moment $m_1$
and first Laplacian moment $L_j$ on the registered `obstaclePair` discs
and square for all seven layered kernels. Maple evaluates the area
moments per disc and triangle, the independent integral per directed
edge, and the closed polygon total. Both requests pass the same setup
check on the mixed rosters. The comparison uses the same representable
inputs and the dimensionless outputs $m_1/h$ and $h L_j$.
[FP32 first moments](../results/step14/audit/first-wall-moments-current-float32.log)
· [FP64 first moments](../results/step14/audit/first-wall-moments-current-float64.log)

`tests/test_wall_occupancy.py` checks the individual and combined support
integrals against Maple on the registered `obstaclePair` geometry. The
occupancy checks cover Wendland C2 and C4 for triangles, directed polygon
edges and discs. Other checks integrate the unit direction and the area
inside a full circle or a sector. They include exact face and corner
contact, a triangle partition and a disc smaller than the support.
The joint C4 result reconstructs both diagonal covariance components and
the mixed component from occupancy and trace for comparison with Maple.
`tests/test_circular_cavity.py` checks the complementary solid outside
the Taylor–Couette outer circle, including the C2 joint trace.
[FP32](../results/surface-integrals/support-float32.log) ·
[FP64](../results/surface-integrals/support-float64.log)

With surface detection enabled for a diagnostic, the registered
`obstaclePair` variant `elementCircleBox` ran two steps at its configured
resolution. Both the polygon and disc supplied wall area. All four
detector calls classified zero of the 14,548 particles as free surface,
as expected for a filled periodic domain. This checks the two detector
passes together. It does not establish open-tank containment.
[FP32 stages](../results/surface-integrals/mixed-float32.json) ·
[FP64 stages](../results/surface-integrals/mixed-float64.json)

Use `--term first-mass` and `--term first-laplacian` for each planar
geometry. Use `--term occupancy`, `cover-vector`, `sector-area` or
`affine-trace` for individual integrals and `surface-support` for the
first Barecasco wall pass on prepared adjacency. For example,

```sh
warpSPHCore_PRECISION=float64 python scripts/bench_continuity_wall.py \
    --device cuda:0 --geometry discs --term surface-support --kernel Wendland4 \
    --levels 6 8 9 10 --repeats 50 --allocation
```

[CUDA measurements and resource reports](../results/surface-integrals/final/README.md)

## Open hydrostatic tank with mirrored pressure

`tests/test_mirrored_tank.py` runs the registered dam-break fluid as a
full-width open tank with a floor and two side walls of filled triangles,
using the solver's mirrored pressure and continuity pair. It checks the
first floor row against an independently integrated Maple kernel chord.
`tests/test_affine_wall_viscosity.py` and `tests/test_projected_wall_moments.py`
use the same [fixture](../tests/tank_fixture.py) with one stationary body
each for the floor, the side walls and a dry ceiling.

## Periodic hydrostatic tank

For the field reproduction check, run `bash maple/verify_scripts.sh 70_affine_field_reproduction`.
It applies raw kernel interpolation and the raw kernel gradient to the same
three fields on both sides of the floor, using the tank's equal-volume lattice
and support. In query-centred coordinates the fields are $1$, $x-x_i$ and
$y-y_i$. The rows of the reported matrix are value, tangential derivative and
normal derivative. The exact target is the identity matrix.

Run `bash maple/verify_scripts.sh 67_hydrostatic_floor` for the half-plane
integral and the finite fluid lattice sum. For positive constant pressure
the acceleration is $-2p(G_{fluid}+G_{wall})/\rho_i$.

The polygon floor satisfies the free-surface detector's term requests. The
[setup check](../results/surface-integrals/floor/sampling.json) still stops
before the first step because gravity is active and the configuration has
no hydrostatic pressure law for element walls. The
[mirrored tank](#open-hydrostatic-tank-with-mirrored-pressure) uses filled
triangles and a separate pressure law.

**Historical setup failure.** Revision `33c86a4` contains the old polygon
trajectories' driver and the pressure experiments that depended on it.
It hid gravity and free-surface detection during validation, omitted the
polygon from detection during evolution and optionally cleared flags below
a specified height. This invalidates those trajectories for open-tank
qualification.

## Obstacle cases

The compact mean-driven periodic box compares `default` with `elementDiscs`
and `circleBox` with `elementCircleBox` on the same initial fluid lattice,
with the impulse off for the containment check. The comparison belongs
with the [published studies](../../warpSPHCases/docs/PAPER_REPRODUCTIONS.md#executable-studies).

## Freestream cylinder wake

The [obstacle wake study](../../warpSPHCases/reproductions/dennis1970/specialized/obstacle-wakes/README.md) owns the
open-inlet DualSPHysics cases and the separate driven periodic warpSPH
case. The periodic comparison uses registered `cylinderWake` dynamics,
measures midpoint reactions and counts centre crossings at each accepted
step. Pressure is available for both walls. Viscous and total drag are
available only when the wall measures the viscous reaction.

The archived wake experiments at `5092c76:docs/validation.md` include
the floor patch that failed against the clean solver.

## Local signed contact and impulse

`tests/test_wall_impulse.py` checks the read-only impulse on both
`obstaclePair` variants, using the registered radius, spacing, support and
body poses. It queries the face, the interior, the cutoff, the square corner
and a point closer to the triangle partition than to the exposed wall.
The separate validation queries include a wall translation and rotation.
[Maple](../maple/63_signed_wall_contact.mpl) evaluates the corresponding
exact circle or square, rigid contact velocity and impulse on the same
representable inputs. The moving `drivenSquare` replay compares the
read-only result with eager execution. The sampled-state comparison uses
the original sampled case and the same case with read-only element probes.

## Maple reference for 2D wall integrals

Use the same physical query, support, world geometry and kernel as the implementation. Supply coordinates as integers or exact fractions, including the exact binary fractions represented by FP32/FP64 inputs. The Maple reference returns an analytic expression. Apply `evalf[80]` to the assembled result for comparison and increase the precision to check convergence on a poorly conditioned input. [Callable reference](../maple/moment_reference.mpl) · [Worked checks](../maple/32_moment_reference.mpl)

From a Maple session at the repository root:

```maple
read "maple/moment_reference.mpl":
disc := ["disc", [1/2,0], 1/2]:
mass := MomentReference:-Moment(disc, [0,0], 1, "CubicSpline", "W", [0,0]):
evalf[80](mass);

vertices := [[-3,-1],[5,-1],[1,3]]:
tri := ["triangle", vertices]:
poly := ["polygon", [vertices]]:
MomentReference:-EdgeGradient(vertices[1], vertices[2], [1,-1], 2, "Wendland2");
MomentReference:-Gradient(poly, [1,-1], 2, "Wendland2");
MomentReference:-Laplacian(tri, [1,-1], 2, "Wendland2");
```

The first query lies on the disc contour and crosses the cubic knot. Its occupancy is about $0.381143008861806565$. The straight-sided example covers the upper half of the support. The directed bottom edge contributes the entire gradient $(0,7/(3\pi))$ in inverse length units. The direct Laplacian is zero by symmetry.

| Call | Returned quantity |
| --- | --- |
| `Moment(geometry, query, h, kernel, profile, [i,j])` | $\int_S y_1^i y_2^j K(r)\,dA$ in world axes, with $y=s-x$. Profiles are `W`, `K1` ($-W_r/r$), `Wrr`, `Wr/r^3`, `Wrr/r^2`, `unit` (area) and `coneK1` ($3/(\pi h^3r)$). Tensor indices include both coordinate factors. |
| `Gradient(geometry, query, h, kernel)`, `Laplacian(...)`, `HessianComponent(..., j, k)` | Integrated query gradient, direct Laplacian or Hessian component. An optional final spatial index weights the kernel derivative. Hessian axes are 1 and 2. |
| `EdgeGradient(a, b, query, h, kernel)` | One directed edge's physical contribution $-\int Wn\,d\ell$ with solid on the left. Summing these vectors around a contour gives its integrated gradient. |

The seven simulation kernels share one set of [exact radial profiles](../maple/kernel_profiles.mpl). Triangles accept either vertex order. Polygon input is a list of closed loops, each given by its vertices with an implicit closing edge. Orient outer loops counterclockwise and holes clockwise. The bulk moment uses the full oriented contour, including edges outside support when the support lies wholly inside the solid. Disc moments assemble elementary terms and Maple's Legendre elliptic endpoint values. The exact geometry includes concentric discs, tangencies, and queries on the contour. [Straight-edge derivation](derivations/triangle-polygon-moments.md) · [Disc derivation](derivations/disc-moments.md)

Run `bash maple/verify_scripts.sh 32_moment_reference` to check assembled values against independent analytic calculations. The registered continuity tests call the same directed-edge reference and the exact analytic disc gradient on observed geometry. The current reference covers the ungated bulk families and directed-edge gradient. Field-dependent clipping, wedge-restricted counts and separately prescribed surface loads remain to be added.

## Straight-edge identities in Maple

These Maple scripts check the straight-edge line primitives independently
of any Warp evaluator. Run each with `bash maple/verify_scripts.sh <name>`.

| Script | What it checks |
| --- | --- |
| [`41_wendland_bernstein_trace`](../maple/41_wendland_bernstein_trace.mpl) | Positive Bernstein coefficients and weights of the Wendland tangential traces |
| [`42_wendland_bernstein_occupancy`](../maple/42_wendland_bernstein_occupancy.mpl) | Positive radial tail of the Wendland6 occupancy contraction |
| [`43_grazing_occupancy`](../maple/43_grazing_occupancy.mpl) | Factored half-angle cap and partial-fraction terms near grazing |
| [`44_grazing_enclosure`](../maple/44_grazing_enclosure.mpl) | Eight-term finite-distance enclosure and its omitted-term bound |
| [`45_occupancy_interval`](../maple/45_occupancy_interval.mpl) | Direct interval identity and cancellation between its elementary parts |
| [`46_occupancy_backward`](../maple/46_occupancy_backward.mpl) | Scaled backward recurrence and its sensitivity to the angle seed |
| [`47_laplacian_log_seed`](../maple/47_laplacian_log_seed.mpl) | Constant Laplacian line primitives and their asinh-seed sensitivity |
| [`48_occupancy_appell`](../maple/48_occupancy_appell.mpl) | Appell reduction of the occupancy interval residual |

The Warp comparison drivers, dense field inventories, notebooks and HTML
reports for these terms were removed in cleanup stage 7. The registered
tests above qualify the shipped evaluators on consumer geometry.

## 3D derivation checks

Run `bash maple/verify_scripts.sh 22_mesh3d 23_radial_terms_3d 33_spatial_wall_moments` to verify the face and radial identities and the exact 3D examples. The examples compare a hexahedral skin with six tetrahedra and a Cartesian integral, and compare coaxial and offset cylinders with support-ball sections. The [planar-face inventory](derivations/polyhedral-moments.md) and [uncapped cylinder inventory](derivations/cylinder-moments.md) identify which endpoint integrals remain open. The callable geometry reference above covers 2D.

Run `bash maple/verify_scripts.sh 34_unit_support_and_cuts` for dimensional restoration, finite cap and side traces, offset rim moments and a one-sided projected force under affine strain. The [finite-cylinder reference](../maple/cylinder_reference.mpl) evaluates a complete coaxial bulk moment per kernel power and knot interval. The [derivation and worked call](derivations/capped-cylinder-and-one-sided-moments.md#maple-reference-and-checked-scope) distinguish these values from the remaining angular integrals on general offset or clipped geometries.

Run `bash maple/verify_scripts.sh 35_infinite_cylinder_endpoints` for the [whole-arc Appell reduction](derivations/infinite-cylinder-endpoints.md). Load `maple/cylinder_reference.mpl`, set `Digits := 50`, and call `CylinderReference:-InfiniteWeight("log",2,1,2)` for the logarithmic weight at offset 2, radius 1 and knot radius 2. The same reference provides `"angle0"` and `"angle1"`. The suite checks partially and fully covered rings against independent moment expansions, and compares an assembled Wendland gradient with its spherical-volume integral.

### Elementary 3D face traces

[Open the isolated-edge report](../results/polyhedral-face/edge-fields.html) for all seven kernels. The [full viewer](../results/polyhedral-face/tetrahedral-fields.html) also opens on edges and lets you select face or tetrahedron explicitly. Selecting a measured cell updates the preview beside the table. **Open full field** shows both precisions and the difference map. Browser Back and Forward restore the selected cell, filters and view. The query-plane selector also supports comparing the worst measured plane per cell. CUDA resource counts belong to the compiled geometry entry shared by its terms. The edge entry computes seven primitives for density, affine fields and direct viscosity through quadratic torque. [Definitions and assembly](derivations/polyhedral-moments.md#seven-edge-integrals-for-the-wall-requests)

Select **Edge** to start with $A=(0,0,0)$, $B=(1,0,0)$ in support units. Use `--edge` with the same measure and plot commands below. Changing the sign of $y/h$ reverses the signed face contributions and preserves the line moments. Each full-resolution grid compares the same representable queries in both precisions. At marked coordinates the viewer also reports absolute FP32 error against Maple, percent of the local Maple magnitude and percent of the same field’s peak at $z/h=0.25$. The last denominator is a fixed numerical comparison scale, without a solver tolerance attached. The default edge length is one support radius.

The [Maple reference and independent checks](derivations/polyhedral-moments.md#independent-reference-evidence) cover both scalar face traces and the assembled tetrahedral gradient and constant Laplacian. The Warp face grid measures the two **face** traces together at unit support. The tetrahedron also integrates $J$ and assembles the three outward face fluxes across its four faces. Each knot layer uses its finite polynomial degree. The normalizations come from Core in dimension three. [Warp face evaluator](../experimental/polyhedral/face_traces.py) · [Slice driver](../experimental/plot_polyhedral_face.py)

For a layer $(R-r)^k$, put $a$ equal to the absolute face height, $A=R-a$ and $u=R-r$. The radial tails for $K_1$ and $W$ are $u^k$ and $R u^{k+1}/(k+1)-u^{k+2}/(k+2)$, respectively. On the interior edge interval each tail power uses

$$
\frac{A^k-u^k}{r^2-a^2}
=\frac{1}{r+a}\sum_{j=0}^{k-1} A^{k-1-j}u^j .
$$

Outside that interval the radial primitive retains the full tail at $a$, multiplied by the subtended angle. For signed edge offset $w$ and edge coordinate $t$, the interior evaluator starts from the elementary half-angle integral of $w/(r+a)$. It generates the next weighted integral using $V_{j+1}=(R+a)V_j-w\int u^j\,dt$, where $V_j=\int w u^j/(r+a)\,dt$. Close to grazing the two terms in this subtraction can each exceed the result. The dense comparison measures the combined effect of the recurrence and edge assembly.

Run the complete table sweep in the Warp environment with Maple available for the probes. It uses all seven simulation kernels for every edge, face and tetrahedron on both devices. The dense grids have 513 points per side at $z/h=-0.875,0,0.25,0.875$. Two 65-point grids cover coplanar vertices and the base-plane support limit at $z/h=0,1$. For the edge and face the entire $z/h=1$ field vanishes. Its absolute error is defined and its slice-relative percentage has a zero denominator.

```bash
for device in cuda:0 cpu; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python experimental/plot_polyhedral_face.py measure --all-slices --resources --device "$device"
        env warpSPHCore_PRECISION="$precision" python experimental/plot_polyhedral_face.py edge-timings --device "$device"
    done
    python experimental/plot_polyhedral_face.py plot --all-slices --device "$device"
done
```

### Exact disc gradient and direct Laplacian

[Open the standalone normalized disc fields](../results/disc-moments/disc-fields.html). Each row of the grid fixes the radius $R/h$ and each column fixes the signed gap $(\lVert x-c\rVert-R)/h$. The dyadic grid covers 127,360 physical geometries, including exact contact. The two measured quantities are the signed radial gradient $hG$ and direct Laplacian $h^2L_0$. Both use the same arc moments. The broad fields compare precisions. The probe table measures error against independent Maple area integrals at the exact represented inputs. Its peak percentage uses the largest sampled reference magnitude at the same radius. A vanishing local reference leaves the local percentage undefined.

Reproduce from the checkout root with the Warp environment active and Maple available. Make CUDA's `ptxas` available on the path for the offline spill measurement.

```bash
mkdir -p results/disc-moments results/disc-factored
bash maple/verify_scripts.sh 55_disc_arc_flux > results/disc-moments/maple-identities.log 2>&1
cp results/disc-moments/maple-identities.log results/disc-factored/
for device in cpu cuda:0; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python experimental/check_disc_moments.py measure --device "$device"
        env warpSPHCore_PRECISION="$precision" python experimental/check_disc_moments.py primitives --device "$device"
    done
done
python experimental/check_disc_moments.py reference
```

When using the original Maple probe CSVs, run `python experimental/check_disc_moments.py new-extrema` after measuring both devices to add the new extrema. The per-device `wendland6-contraction.csv` separates the contribution of the measured moments from the final kernel sum at two independently checked queries.

The normalized Maple suite checks the centre, both tangencies, an independently integrated contact, and restoration of units under rotation and translation. Additional probes straddle support and kernel-knot transitions by one representable step and include the largest precision disagreements at selected radii. The reference driver checks its area integrals at 165 and 215 decimal digits, rising to 215 and 265 for unresolved grazing probes. The radial-power prototype's `python experimental/check_disc_moments.py verify` reports its outstanding violations. The shipped factored disc gradient is qualified by the registered tests. [Derivation and cost](derivations/disc-wendland6.md#checks-and-cost) · [Factored per-kernel checks](../results/disc-factored/) · [Radial-power checks](../results/disc-moments/bounds-check.csv) [Flux bounds and moment recurrence](derivations/disc-moments.md#normalized-gradient-and-direct-laplacian-experiment)

## Independent controls for closed geometries

The [Maple controls](../maple/closed_moment_controls.mpl) use the seven kernel profiles and direct angular and radial integration. They bypass the runtime edge, Carlson and face formulas. The coordinates are exactly representable in both Core precisions. [`check_polyhedral_local`](../experimental/check_polyhedral_local.py) compares the polyhedral rows with them.

| Control at unit support | What the comparison exercises |
| --- | --- |
| Reflected quadrant | A triangle and a square each fill the same quadrant of the support disk. Reflection fixes the sign of projected $xy$. Both projected diagonals and scalar Morris have independent closed values. |
| Disc with $R=d=5/8$ | On a radial shell the two angular weights are $\arccos z\pm z\sqrt{1-z^2}$ with $z=4r/5$. Integrating them against $r^3\Delta W$ gives the two diagonal quadratic Laplacian moments and their trace without Carlson functions. A rotation with direction $(3/5,-4/5)$ also fixes all three world-frame components. |
| Reflected octant of a cube | Six tetrahedra with alternating input windings and twelve independently constructed outward faces describe the same cube. Exact spherical octant moments at its corner check all 27 stored components, including mixed Cartesian signs, the zero constant Laplacian and occupancy $1/8$. |

Generate the oracle from the checkout root.

```sh
mkdir -p results/closed-moment-controls
maple -q maple/closed_moment_controls.mpl > results/closed-moment-controls/final-reference.csv
```

## Support-local edge and face rows

A surface row supplies the oriented edges or triangles of one solid that meet the particle support. The evaluator sums their compact flux and adds the occupied-direction correction once. The correction on a planar corner includes the mixed tensor component. In 3D its scalar fraction $f$ contributes $f$ to occupancy, $fI$ to the affine moment, $2fI$ to the quadratic Laplacian and $6f$ to its trace. A filled triangle or tetrahedron can determine full containment from its own vertices. For an empty surface-only row, the contact calculation contributes zero under the local-interaction convention. The same empty list can describe a remote exterior or a deeply penetrated interior. A finite facet touching the support at exactly $h$ still identifies the side. Its compact flux is zero. A facet whose infinite plane touches the support but whose triangle misses it supplies no side information. Each intersecting triangle still uses its own three vertices to describe the finite face.

The [local-row checker](../experimental/check_support_local_moments.py) physically withholds distant faces from Warp. Maple integrates the complete tetrahedron for each probe and its complement for each reversed row. The checks include a face from either side, an edge, a vertex, oblique features, and a filled tetrahedron containing the support. Its 2D rows used a notebook evaluator removed in stage 7; the registered tests cover the 2D edge evaluators. The mesh inputs give each triangle independent indices, including copies of shared vertices at identical represented coordinates. With only three incident outward faces the orthogonal corner gives occupancy $1/8$, and reversing those faces gives $7/8$. With two faces at the edge it gives $1/4$ and $3/4$. [Signed values](../results/support-local-controls/)

From the checkout root in the Warp environment:

```sh
python experimental/check_support_local_moments.py reference
for device in cpu cuda:0; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python experimental/check_support_local_moments.py measure --device "$device"
    done
done
```

Percentages from this checker divide each absolute error by the largest absolute Maple value for the **same kernel and component across these controls**. The dense inventory viewers use a field-grid peak.

## Infinite cylinder inventory

Run these from the checkout root in the Warp environment. Both devices
are needed to select the combined reference extrema.

```bash
for precision in float32 float64; do
  export warpSPHCore_PRECISION="$precision"
  python experimental/check_cylinder_axis.py reference --output "results/cylinder-axis/reference-$precision"
  for device in cpu cuda:0; do
    python experimental/check_cylinder_geometry.py measure --device "$device"
    python experimental/check_cylinder_axis.py measure --device "$device" \
      --reference "results/cylinder-axis/reference-$precision/reference.csv"
  done
  python experimental/check_cylinder_axis.py bench --device cuda:0
done
python experimental/check_cylinder_geometry.py reference
python experimental/check_cylinder_geometry.py reference --volume
```

### Off-axis cylinder references

The [infinite-cylinder identities](derivations/infinite-cylinder-endpoints.md)
and [finite-cylinder reduction](derivations/capped-cylinder-side-period.md)
are mathematical groundwork. The experimental fitted evaluator and its
measurements belong to revision `3004508`. There is no 3D cylinder
discretization in the solver. The 2D wake uses the disc operator.

```sh
bash maple/verify_scripts.sh cylinder_gradient_appell cylinder_gradient_bounds cylinder_gradient_field
bash maple/verify_scripts.sh capped_solid_controls capped_weighted_side 52_cylinder_appell_moments
mkdir -p results/capped-log-period
maple -q maple/capped_log_period.mpl > results/capped-log-period/maple.log
python experimental/check_capped_log_period.py
```

### Solid capped cylinder on its axis

Run from the checkout root in the Warp environment with local Maple and CUDA.
Put the CUDA toolkit's `ptxas` on `PATH` to reproduce the offline spill counts.

```bash
mkdir -p results/capped-cylinder
bash maple/verify_scripts.sh capped_cylinder_axis > results/capped-cylinder/maple.log
for precision in float32 float64; do
  export warpSPHCore_PRECISION="$precision"
  python experimental/check_capped_cylinder.py --device cpu
  python experimental/check_capped_cylinder.py --device cuda:0
done
```

### Solid capped cylinder through the rim

```bash
mkdir -p results/capped-cylinder-rim
bash maple/verify_scripts.sh capped_cylinder_rim > results/capped-cylinder-rim/maple.log
bash maple/verify_scripts.sh capped_cylinder_rim_controls > results/capped-cylinder-rim/trace-controls.log
for precision in float32 float64; do
  export warpSPHCore_PRECISION="$precision"
  python experimental/check_capped_cylinder_rim.py --device cpu --bench
  python experimental/check_capped_cylinder_rim.py --device cuda:0 --bench
done
```
