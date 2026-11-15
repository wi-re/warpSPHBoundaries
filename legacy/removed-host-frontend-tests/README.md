# Retired host-construction frontend tests

Preserved when F1 removed NumPy/FP64 host geometry, dictionary-field and material
construction, the wider host-prepared BVH, and the promoting adjacency branch.
These tests exercise that removed input contract, including unqualified 3D and
periodic paths. They do not qualify the current typed Warp frontend and are not
collected by the active test configuration. Do not restore production routes to
make them pass.

Active equivalents use explicit same-type Warp fixtures in
`tests/test_fluxbridge_frontend.py`, `tests/fluxbridge/test_device_foundation.py`,
`test_triangle_primals.py`, `test_affine.py` and the resident field/material/search
suites. Independent oracles and unchanged budgets stay in the active tests.
