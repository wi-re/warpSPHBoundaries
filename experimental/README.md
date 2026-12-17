# Experimental and derivation work

Scripts here are not part of the library. No source or test imports them.
They hold derivation work and prototypes that have no production evaluator
yet. Run them from the checkout root, for example
`python experimental/check_cylinder_axis.py reference`. Write their outputs
to the ignored `results/` directory.

Use the Warp environment and sibling checkouts described in
[validation](../docs/validation.md#current-checks). Set `MAPLE` to the Maple
executable when generating experimental references.

- `cylinder_moments/`, `polyhedral/` and the `check_capped_*`,
  `check_cylinder_*`, `*_reference.py` and polyhedral drivers: 3D cylinder
  and tetrahedral prototypes and their Maple comparisons. They wait for the
  3D milestones in [PLAN.md](../PLAN.md).
- `check_disc_moments.py`, `disc_moments/` and `plot_polyhedral_face.py`:
  helpers that the cylinder and polyhedral drivers import.
- `support.py`: imports the shared typing, timing and error-unit helpers
  from `scripts/driver_support.py`.

The wall and special-function benchmarks stay in [scripts/](../scripts/).
The [Gauss](../tests/test_hypergeometric_library.py) and
[Carlson](../tests/test_carlson_library.py) checks run under pytest.
