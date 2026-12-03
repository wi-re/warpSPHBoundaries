# Standalone special-function development

**Scope of the user's approval.** Bounded iterative algorithms and
precision-specific approaches are approved only for the non-elementary
functions listed here. This approval does not extend to elementary wall
integrals, general residuals, geometry evaluation or solver operations.
Use the active Core scalar type for all arithmetic. The restriction on
quadrature and sampled integration still applies.

This document tracks standalone numerical development. The
[overall rewrite plan](../PLAN.md) governs geometry integration and
qualification.

| Order | Function | Review gate |
| --- | --- | --- |
| 1 | Real Carlson \(R_F,R_D\) and Legendre \(F,E\) | Share duplication. Compare normalized incomplete and complete endpoints, the degenerate second-kind limit, and near-zero complements with Maple. |
| 2 | Principal-branch dilogarithm | Cover the closed complex unit disk and retain the output components the endpoint formulas use. Verify conjugates, unit-circle values and approach to \(1\). |
| 3 | Real Carlson \(R_J\) and its \(R_C\) reduction | Cover the normalized cylinder and cap domains. Verify the \(R_D\) degeneration and both characteristic extremes against Maple. |
| 4 | Three real cylinder Appell weights | Approximate only the bounded smooth factors in the special-function identities and use shared analytic endpoint contractions. Compare clipped and whole arcs, far tangency, and side and axis limits against independent Maple Appell references. |
| 5 | Real Gauss hypergeometric function | Check bounded real argument charts against Maple. Compare common and newly supported finite inputs in separate CUDA scaling runs. |

Use the [derived domains](derivations/boundary-coupling-integrals.md#special-function-domains-in-unit-support)
and the [bounded cylinder formulas](derivations/infinite-cylinder-endpoints.md#5-a-bounded-real-approximation-of-the-three-cylinder-weights).
For each row, compare results on the same representable inputs in FP32 and
FP64 on CPU and CUDA. Record standalone throughput on CUDA with a large-batch
sweep. Generate the interactive evaluation from
raw measurements with `python scripts/special_function_report.py`. Review
each row before starting the next.

**Current step.** The [real Gauss evaluator](derivations/gauss-hypergeometric.md)
has bounded continuation near unity, including integral gaps and nearby
offsets, and a Gauss endpoint chart. The tail and conditioning checks still
decline some inputs at the outer edge of the near-one chart.
[Interactive evaluation](../results/gauss-hypergeometric/index.html)

**Capped-cylinder period.** A [standalone Warp evaluator](derivations/capped-cylinder-bulk.md#standalone-warp-evaluator-for-the-cap-and-mixed-arc)
covers bounded mixed and fixed-cap charts, including the Wendland2 mixed
witness. The wider far-rim expansion has independent analytic checks.
Physical contractions and coverage outside the implemented charts remain open.
[Interactive evaluation](../results/capped-cylinder-log-warp/index.html)

**Capped-cylinder weighted seed.** The [direct K7 chart](derivations/capped-cylinder-side-period.md#standalone-warp-seed)
covers all cap heights for clipped arcs through κ = 5/8, including
the large-radius mixed witness. Shallower caps at exact far tangency,
wider clipped arcs and whole rims remain open, along with the shared
elliptic backward corrections and the three physical contractions.
[Interactive evaluation](../results/capped-cylinder-k7/index.html)
