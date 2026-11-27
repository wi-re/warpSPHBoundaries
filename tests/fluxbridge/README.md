# Warp analytic tests and historical numerical evidence

`test_direct_materials.py` checks the control-only material action selected by
`precompute=False`: 80 checks per CPU/CUDA device set cover independent physical
oracles, every degree combination, all kernels, units, guards, ownership and
graphs. `test_periodic_channel.py` exercises both execution paths. See
[the measured comparison](../../docs/fluxbridge-direct-material.md); the separate
typed conditioning script keeps failed thin FP32 cells visible and exits nonzero. The register
revision adds 240 current CPU/CUDA checks plus 238-module audits per precision.
`scripts/bench/fluxbridge_register_profile.py` emits raw Nsight metrics and a
ready-to-read summary normalized by the first tile's actual live interactions;
this matters when the cubic FP64 tile is smaller than the requested count.
The comparison reports the remaining material spills and FP64 slowdown explicitly.

The active frontend requires exact-type Warp arrays. F1 constructor, ownership,
update/recovery, graph and stream tests are in `test_device_foundation.py`,
`test_device_lifetimes.py`, `test_resident_search.py` and
`tests/test_fluxbridge_frontend.py`. Wrong metadata and retired host constructors
reject with allocator/copy/kernel/readback/host numerics blocked. F1 accepts
fixed triangle snapshots; other geometry construction rejects explicitly.

Historical host-construction tests are preserved under
`legacy/removed-host-frontend-tests/`. They are not current 3D/periodic/native
support. Active `test_triangle_primals.py` retains frozen 2D moments/profiles,
P3/small-element independent accuracy/work/torque checks and unsupported W^5
request rejection. `test_power5_scalar.py` checks the narrow CPU/CUDA W2^5 scalar and
x-gradient against refined independent area oracles, with units, storage,
changed-input reuse and resident execution guards at unchanged budgets.
`test_affine.py` retains typed 2D physical/covariance/work
checks. No implementation was restored for retired input contracts.

`test_resident_search.py` exercises the typed triangle branch and the Core
compact-hash ABI, with independent host hash/AABB/integral oracles outside
runtime. It blocks host numerical operations/readbacks during construction and
preparation, blocks allocator calls during warmed actions, and checks changed
queries/coefficients, overflow, stale indices and CUDA graph replay. The actual
Core builder interoperability/cost receipt uses `fluxbridge_particle_hash.py`;
the older host-input producer remains unaccepted. The typed Core specialization
and full producer/consumer lifetime are covered by `test_particle_producer.py`.
`test_benchmark_stages.py` guards state-correct per-kernel event profiling.

`test_device_materials.py` checks typed P0–P3 bases/controls and degree-nine
material products against direct barycentric values, plus independent area
force/reaction/work checks. It blocks host numerics/readbacks through actual Core
production, construction, updates and actions; tests snapshot ownership,
allocation-free changed controls, graph replay, PSD/domain guards and recovery.
The former P3 FP32 nodal/energy failures now pass unchanged budgets with
element-centred coordinates. Checks cover every resistance/velocity degree
combination through nine, rotated/small elements, vertices and nodal points,
deformation/controls, one direct affine pack, static metadata and empty models.
See docs/fluxbridge-fields.md for current CPU/CUDA receipts.
`fluxbridge_field_preparation.py` measures construction/update cost in elements/s,
with independent barycentric checks; it does not count integration interactions.
`fluxbridge_material_foundation.py` measures complete material paths, including
control updates, all device outputs, stages/storage and large GPU scaling.

`test_device_consumers.py` covers F4 material/transpose physical-input guards,
disjoint invalid rows, status isolation/recovery, empty results, wrong-type
rejection before mutation, retained buffers and changed-input CUDA graph replay.
Device total dissipation is checked against independent area/work references
and `math.fsum`; block-boundary sizes and selected-type reduction storage are
checked with host numerics/readback/allocation blocked during warmed execution.

`test_search_foundation.py` checks same-layout coordinate/domain updates, 2D/3D
forward/reverse candidates, ordinary periodic seams, retained capacities and
Scene's support < half-period guard. In-domain positions retain their exact bits
through Core and FluxBridge. Seam interactions reach independently checked P1
fields and point/affine force/reaction/dissipation/work. Oversized-support accuracy
is not a requirement. Per-element vertex pose updates have been removed.
`test_device_frames.py` checks 2D/3D body-local queries and world bounds, periodic
motion, unchanged local geometry/bases/material coefficients, graph/lifetime
rejection, independent bodies sharing one world hash, empty/invalid recovery and
metadata/alias rejection. The existing Scene.Pose adapter is checked with Warp
and zero-copy Torch inputs while numerical Torch operations are blocked. Refined
radial-sector area oracles independently check density/gradient, P1 fields and
point/affine force/reaction/power/gradient loads and virtual work. Runtime warm
updates/actions additionally block allocator calls; quadrature stays in tests.

`test_device_differential.py` checks the bounded union field jets through degree
nine against frozen independent 70-digit C2/C4/C6/cubic moments, including scalar,
vector and tensor fields, poisoned buffers, retained pointers, changed controls,
invalid data/recovery and changed-query CUDA graphs. Contained small triangles
also use a separately refined area oracle, covering the general derivative path
where the value-only interior shortcut is unavailable. `test_device_response.py`
uses a 160-digit independent inverse, including synthetic dt*D up to 1e60 and
extreme diagonal PSD inputs. These invented ranges do not establish physical
requirements or justify the solver's additional numerical machinery (see the
HANDOFF design audit). Status/recovery, alias rejection, retained outputs and zero-copy
material-integral views. Both types and CPU/CUDA are exercised. The benchmark
`fluxbridge_differential_foundation.py` compares six separate device derivative
actions with a shared CSR against the bounded union action, and reports local
response queries/s separately from the complete material-integral chain's
interactions/s. Its polar angular oracle is outside runtime execution.

`test_device_pullback.py` checks the supplied physical reconstruction transpose
and final force assembly on CPU/CUDA in both types. Independent refined area
integration checks every physical output; force/work/torque identities cover
the complete G/material/G^T chain. Tests block host numerics/readback/allocation,
exercise changed velocities/invalid-input recovery with graph replay, aliases,
empty outputs and nonrepresentable force sums. The benchmark
`fluxbridge_reconstruction_foundation.py` separates material action, final force
assembly, particle search-index rebuild, search, complete action and storage.

`test_device_body_loads.py` checks P0 force/P1–P3 force and torque against
independent sums, refined complete material integrals, rigid virtual work,
torque-origin shifts, changed ownership/centres, many empty bodies, concentrated
cancellation, invalid input/recovery, overflow, metadata/alias rejection and
CUDA graphs. Construction/update/action block host numerics/readback; warmed
updates/actions additionally block allocator calls. The isolated benchmark
`fluxbridge_body_loads.py` uses exact integer/rational fixtures and reports
element/nodal-load rates, not integration throughput. The complete benchmark
`fluxbridge_reconstruction_foundation.py --bodies 64` reports actual interaction
rates; `--body-center origin` preserves failed synthetic FP32 torque diagnostics,
not a representative body/centre qualification or a new acceptance requirement.

`test_periodic_channel.py` checks a practical x-periodic channel with only
top/bottom walls. It covers a single full-period mesh tile, seam-crossing/moving
tiles, no y images, finite wall strips and exterior bands covering the full
kernel reach. Independent circle/strip quadrature checks density/gradient,
P1 interpolation, point/affine forces, power, gradient loads and world body
force/torque, with particle and rigid-body virtual work. Separate motion/action
CUDA graphs and stale results are checked. Tensor tests include non-symmetric
conjugate work and strided views of packed material integrals. Framed hierarchical
P0-force/P1/P3-force/torque tests reuse independent fsum references and enforce
unchanged bounded workspace and frame generations. Device tensor body counts
reject before extraction. These are primal tests; no new geometry integration,
native implementation or AD scope is implied.
