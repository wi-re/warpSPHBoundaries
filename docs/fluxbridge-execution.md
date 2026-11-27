# FluxBridge whole-path execution acceptance

F6 applies to the current 2D triangle consumers accepted by F1–F5. It does not
implement the missing triangle terms or qualify another geometry, native code
or AD. Numerical budgets remain 1e-5 for FP32 and 1e-10 for FP64. The
[F5 operator baseline](fluxbridge-cost-stability.md) supplies the independent
numerical/cost inventory and the register/local-storage comparisons.

## Enforced boundaries

`validation.execution.ResidentExecution` is an opt-in validation instrument,
never a production dependency. It runs physical construction, preparation,
same-layout updates, search, evaluation and assembly with these boundaries:

- Numerical-library aliases in the frontend, scene helpers and Core search/math
  dependencies are blocked, including imported function aliases. NumPy array
  constructors are also blocked globally, so a dependency cannot silently use
  Warp's NumPy-backed sequence loader. Python numerical helper calls from
  project dependencies are monitored.
- Warp host extraction, device transfers, host sequence assignment, opposite
  scalar-type copies and host sequence construction reject. Torch extraction,
  conversion and precision-changing methods reject; exact zero-copy views and
  shape/stride/dtype metadata remain permitted.
- Host/device synchronization rejects at both public Warp and native context,
  stream and event entry points. Device stream dependencies remain operational.
- Warmed complete actions additionally block native host, pinned, managed,
  default CUDA and pooled CUDA allocation entry points, not only `wp.empty`.
- The acceptance driver records actual Python dependency functions and kernel
  launches, pins file/code hashes, and checks every floating array argument
  against the selected precision. Generated arithmetic inspection remains the
  separate FP32/FP64 compiler audit; array dtype checks alone are insufficient.

The only host-to-device copies permitted inside physical preparation serialize
exact compiler tables: the internal `_static_array.static_array` helper and
Core's fixed integer stencil. Neither accepts physical data. The helper accepts
only Python scalar constants in rectangular lists/tuples, fills an ordinary
typed CPU staging allocation and uploads it; no NumPy, sampled profile,
precision-converting input loader or numerical material assembly is involved.
The existing tables and evaluation algorithms are unchanged. The Core change
is required in the loaded sibling dependency, not just in this checkout.

Input loading and explicit `check()`/readback are outside guarded phases. Static
JIT compilation is warmed separately. Ordinary Warp type/shape metadata remains
allowed; this does not ban importing a vendor package that itself depends on
NumPy. These are tested/reviewed execution paths, not a proof about arbitrary
future Python code or unused legacy modules. Guard failure is a test failure,
never an alternative runtime branch.

## Coverage

The memory/execution driver uses the actual typed Core hash producer, then
geometry/search construction, field/material preparation, complete updates and
actions. It covers P0/P9 raw moments, P3/P9 polynomial values, P9 value/gradient/
Hessian forward and physical coefficient transpose, P3/R3 point and affine
materials, all four kernel profiles, optional centred Du preparation, explicit
cached weights, bounded streams and body force/torque assembly. CPU uses 4,096
interactions; CUDA scales through 65,536, 1,048,576 and 4,194,304.

Regression tests additionally enforce ownership, changed physical inputs,
poisoned outputs, independent integral/work/units checks, zero/empty rows,
invalid data and recovery, stale generations, capacity overflow, CUDA graphs,
stream ordering, supplied reconstruction transpose/local response, moving
frames and spanning periodic walls. Unsupported host wrappers still reject.
No expected failure qualifies an accepted cell. Exhaustive unchanged polynomial
product/oracle and compiler evidence remains in the F5 archive.

The pinned execution matrix has 84 passing cells (28 CPU, 56 CUDA), 157
exercised Python definitions and 167 kernel specializations, all from one
source set. Its repeated complete actions make zero new native allocations.
An AST comparison finds all 653 decorated Warp kernel/function definitions
unchanged from the F5 source snapshots. This permits reuse of the F5 generated
FP32/FP64 arithmetic inspection; host dtype assertions alone do not replace it.

The final reconciled regression inventory is **1,535 passed, 32 skipped**. All
32 skips are the already unsupported P0 affine-reconstruction combinations:
constant test functions cannot reproduce position. They are not hardware skips
or accepted numerical failures. Four rejection tests initially built invalid
NumPy fixtures inside the guard; moving fixture construction outside it gives
four passing reruns. Both the initial and rerun receipts are preserved, with
case-by-case reconciliation. The separate 36-case guard/rejection check passes;
its overlapping cases are not added to the regression total.

## What the memory counters mean

The native Warp allocation tracker observes allocations and frees in its C++
allocator paths, on CPU and CUDA. It reports live bytes, high-water live bytes,
allocation count and cumulative allocated bytes. Thus it includes a temporary
freed before the next Python sample. CPU tensor peaks are not inferred from
Python `tracemalloc` or process RSS. CPU/pinned staging is included in native
totals; separately allocated independent host fixtures are not.

CUDA default-pool counters separately report current/peak used bytes and
current/peak reserved bytes. High-water counters are reset after JIT warmup and
physical warm data is released. Each workload runs in a fresh process. Explicit
synchronization at diagnostic phase boundaries is outside canonical execution.
Reserved memory is pool capacity, not live analytic scratch. These metrics
exclude driver/JIT code/context memory, kernel register/local-memory allocation
and allocations in unrelated GPU processes; they are not total-board VRAM peaks.
Hardware profiling counters remain restricted. F5 static spill reports are not
executed traffic or achieved occupancy measurements.

The driver includes explicitly loaded inputs, geometry, the Core hash, sparse
adjacency/search tasks, static tables, public outputs, requested caches and
bounded analytic workspace. It does not call this complete allocation total
"scratch". The [field](fluxbridge-fields.md) and
[material](fluxbridge-direct-material.md) contracts describe what is retained
and why. Repeated complete actions must allocate zero new bytes; stable retained
pointers alone would not establish this.

### Measured complete peaks

MiB means 2^20 bytes. These are measured native allocator peaks for the complete
worker, including loaded physical inputs and requested public outputs. They
are **not analytic scratch sizes**. Material rows use cubic degree-three
resistance and skeleton controls (R3/P3); the affine row includes body force
and torque assembly. The differential row requests the vector value, all first
and second spatial derivatives and their physical coefficient transpose.

| CPU, 4,096 interactions | FP32 peak MiB | FP64 peak MiB |
|---|---:|---:|
| P0 raw moments | 1.233 | 1.660 |
| P9 raw moments (55 outputs) | 5.926 | 11.023 |
| P3 vector values | 1.852 | 2.893 |
| P9 vector values | 6.252 | 9.999 |
| P9 differential forward/transpose | 10.196 | 11.530 |
| P3/R3 point material | 2.416 | 3.999 |
| P3/R3 affine material + body loads | 2.607 | 4.378 |

| CUDA, 4,194,304 interactions | FP32 peak MiB | FP64 peak MiB | FP32 pool reserved peak MiB | FP64 pool reserved peak MiB |
|---|---:|---:|---:|---:|
| P0 raw moments | 1,190.488 | 1,557.965 | 1,216 | 1,568 |
| P9 raw moments (55 outputs) | 3,039.563 | 5,128.093 | 3,040 | 5,152 |
| P3 vector values | 1,260.206 | 1,697.397 | 1,280 | 1,728 |
| P9 vector values | 1,494.044 | 2,066.115 | 1,504 | 2,080 |
| P9 differential forward/transpose | 2,283.547 | 3,616.080 | 2,304 | 3,648 |
| P3/R3 point material | 1,811.082 | 2,798.628 | 1,824 | 2,816 |
| P3/R3 affine material + body loads | 2,006.595 | 3,186.152 | 2,016 | 3,200 |

Raw P9 explicitly requests all 55 moment outputs and retains the per-pair values
consumed by its deterministic query reduction, as well as the reduced outputs;
this is why its complete peak exceeds ordinary vector evaluation. Ordinary
values retain no per-pair weights. The raw/value analytic workspace ceilings
remain 8 MiB CPU / 128 MiB CUDA; other allocation categories are visible in the
phase receipts. Requested field caches remain opt-in.

At 1,048,576 CUDA interactions the storage choices have these complete peaks:

| Operator / explicit choice | FP32 peak MiB | FP64 peak MiB |
|---|---:|---:|
| P9 values, default | 458.662 | 612.608 |
| P9 values, cached weights | 684.216 | 1,104.108 |
| P9 values, 65,536-query windows | 332.892 | 489.799 |
| P3/R3 affine + body loads, default | 547.406 | 888.033 |
| P3/R3 affine + body loads, prepared Du | 554.406 | 902.033 |
| P3/R3 affine + body loads, 65,536-query windows | 341.380 | 532.288 |

The [F5 baseline](fluxbridge-cost-stability.md) reports streaming's repeated
search cost and the benefit/scope of repeated cached contractions. Lower memory
does not imply faster complete execution. F6 does not retime unchanged kernels;
the constant uploader changes preparation serialization only, so older cold
preparation timings are historical source-pinned measurements.

## Reproduction

Use `scripts/bench/fluxbridge_f6.py` in a fresh worker per cell, for example:

```bash
PYTHONPATH=src python scripts/bench/fluxbridge_f6.py \
  --device cuda:0 --precision float32 --operator value --degree 9 \
  --count 4194304 --output "$WARPSPH_DEVELOPMENT_ROOT/results/f6-value9.json"
PYTHONPATH=src python scripts/bench/fluxbridge_f6.py \
  --device cuda:0 --precision float64 --operator affine --body \
  --precompute --count 1048576 \
  --output "$WARPSPH_DEVELOPMENT_ROOT/results/f6-affine64.json"
```

Use `--window 65536` for bounded streams and `--cache` for an explicit value
weight cache. Memory tracking/profiling overhead is not a throughput result.
Use the F5 benchmark drivers for timing, with matching accuracy/workloads.
