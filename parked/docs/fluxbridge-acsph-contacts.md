# ACSPH contact geometry and support classification

Package 1 of the [2D continuation](../parked/plan-fluxbridge-acsph.md) is accepted for the
current fixed rectangular consumer. Prepare explicitly with
`resolveFluxBridgeWall(state, config, scheme, acsph_contacts=True)`, then call
`wall.contact_geometry(state)`. Preparation adds only the requested distance,
normal, feature and `solid_support` results; it neither replaces the existing
moment batch nor adds requests. Default runs allocate none of these outputs.
The returned dictionary borrows reusable tensors; call the action after input
changes before consuming their current values.

Distance is positive in fluid, negative in solid and zero on the boundary.
Normals point into fluid, with zero z in the canonical vec3 layout. The first
directed edge wins exact nearest ties. `solid_support` is true for positive-area
solid overlap (`distance < support`), including queries already inside solid;
an exactly tangent fluid support is false. Invalid batch status poisons geometry
and clears the flag. These are geometry results, not a pressure projection,
isolation decision or bounce law. Simultaneous corner policies remain package 3;
this nearest result selects one feature and never averages opposing normals.

Contacts are computed on demand. Position/support changes invalidate them;
pressure/velocity changes do not. An unchanged read has zero launches. Requested
results add **21 / 37 bytes per query FP32/FP64**, including the padded vec3 normal,
with zero analytic workspace and no per-pair contact arrays. The same traversal
computes nearest geometry and the support flag; it uses no area threshold.

| Device/type | Queries | Contact M query-edge interactions/s | Twelve moments + contacts M/s | Query refresh + geometry M/s | Contact ms | Retained total MiB |
|---|---:|---:|---:|---:|---:|---:|
| CPU FP32 | 32,768 | 107.740 | 3.006 | 2.531 | 1.217 | 19.517 |
| CPU FP64 | 32,768 | 79.983 | 2.738 | 2.415 | 1.639 | 33.394 |
| CUDA FP32 | 1,048,576 | 20448.050 | 1736.674 | 492.066 | 0.205 | 624.137 |
| CUDA FP64 | 1,048,576 | 2802.540 | 263.872 | 134.686 | 1.497 | 1068.139 |

These rates count all four actual query-edge pairs, once each, since nearest
contact visits the complete boundary. The twelve moments visit only live support
candidates. Full geometry excludes fluid residuals/smoothing and the pseudo-time
solve. CUDA scaling uses 32,768/262,144/1,048,576 queries; GPU access is shared.
Large complete geometry times are 2.415 / 15.895 ms and refresh times
8.524 / 31.141 ms (FP32/FP64). Complete geometry has seven counted launches;
refresh has 37 CPU / 79 CUDA. Stage/preparation timings are archived separately.
Contact uses 47 / 82 CUDA registers, zero stack/spills and compiler-reported
1 KiB shared storage. Precision audits pass; hardware occupancy/traffic counters
remain unavailable. Warmed native allocations and CUDA pool growth are zero.

Independent box projection checks faces, corners, exact ties, boundary/outside
points, tangent/next-representable supports and scales .7/1/2. Canonical tests
also cover bounded solids/complements, invalid status and output aliases. The
real pseudo-time stage passes resident allocation/transfer/cast/sync guards.
Paired 100-step, 128-particle dam-break runs on CPU/CUDA in both types have
bitwise-identical positions, velocities, pressure, density and mass with/without
requested contacts. All solves meet -6. Each enabled run checks 12,928 live
queries: worst scaled errors are 2.122e-6 / 3.952e-15 CPU and
2.861e-6 / 5.329e-15 CUDA (FP32/FP64), with zero support-flag mismatches. This is
live geometry qualification; the preceding one-second impact baseline remains
separate. No new pressure/contact policy is enabled by this package.

[Exact sources, scaling, memory and paired runs](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-contacts-20261120/README.md)
are archived externally. Reproduce operators with
`scripts/bench/fluxbridge_ac_contacts.py --device cuda:0 --precision float32
--counts 32768 262144 1048576 --repeats 7 --output /tmp/ac-contacts.json`;
add `--ac-contacts` to the ACSPH simulation driver for explicit per-step checks.

