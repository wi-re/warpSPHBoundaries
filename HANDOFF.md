# FluxBridge handoff

Read the [foundation repair plan](FLUXBRIDGE_FOUNDATION_PLAN.md) first, then the
[consumer contract](docs/fluxbridge-frontend.md),
[consumer/units matrix](docs/fluxbridge-primal-matrix.md) and
[implementation plan](docs/plan-fluxbridge-analytic.md).

Repair the supporting execution path before further geometry work. After its
gates pass, work on Warp analytic primals in this order: triangle areas -> polygon
boundaries -> discs -> tetrahedra -> triangle skins -> cylinders. Complete
analytic term coverage before scheme comparisons and targeted tuning. Native,
VJP and JVP sweeps remain later work. Preserve the intentional frontend cleanup;
do not restore Scene bridging, removed evaluators or numerical integration.

Current state:

- Triangles share prepared endpoints, moments and translated weights across
  field/material contractions. Cone gradients and support area are implemented.
- W^5 has no runtime implementation. Rejected iterative and inaccurate expanded
  evaluators were removed; requests fail before compilation/device allocation.
- Independent frozen triangle kernel jets pass in FP32/FP64. Thin/rotated FP32
  P3 material conditioning remains unresolved; triangle qualification is open.
- Missing terms include angular wedge areas, Morris/alpha no-slip closure
  profiles/frame contractions and canonical contact/body state. Moving culled/
  periodic search and broader geometry-update lifetimes also remain incomplete.
- Prepared device actions reuse buffers and support changed inputs. Their
  preparation still builds candidates/reverse adjacency on the CPU. Device
  search promotes FP32; wrappers/streaming assemble and read material data on
  the host. Even device wrappers retain NumPy shape calls. These violate the
  execution rules; the complete canonical path is not accepted.

Next: implement F1–F6 in the foundation plan. The canonical backend fails the
no-conversion/no-host-assembly/no-NumPy/no-material-readback rules; SciPy, CPU
Torch and indirect numerical substitutes are also prohibited. Native has real
device kernels but shares several defects; its read-only audit is in that plan.
Resume missing analytic terms only after foundation acceptance, with finite,
shared primitive work.
Catastrophic errors and brute-force special-function iteration are rejected
implementations, not coverage to retain for later tuning. Preserve units,
physical models, domain guards and the unchanged accuracy budgets.

The [operator baseline table](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/operator-baseline-20261114/operator-baseline.md)
contains per-operator FP32/FP64 errors and CPU/CUDA interactions/s, large-batch
scaling, preparation/storage and pinned comparisons. The failing
[execution audit](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/operator-baseline-20261114/execution-audit.md)
lists host processing, transfers and promotions with source locations. Run
`scripts/bench/fluxbridge_execution_audit.py` to reproduce its nonzero gate.
See [validation.md](docs/validation.md) for evidence policy. This file is a short
current handoff; measurement history and worklogs stay outside the repository.
