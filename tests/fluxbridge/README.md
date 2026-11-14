# Warp analytic tests and historical numerical evidence

The active frontend regression is `tests/test_fluxbridge_frontend.py`.
Analytic portions of test_native, test_fields, test_material and test_affine
provide independent fixture/work/transpose checks. Tests for removed paired,
quadrature and specialized evaluator contracts are historical and no longer
apply to the canonical frontend; do not restore implementations for them.
Device search tests remain useful for the retained wider-preparation policy.
Native tests are deferred implementation evidence, not the active backend.
