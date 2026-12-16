# Experimental and derivation work

Scripts here are not part of the library. No source or test imports them.
They hold derivation work and prototypes that have no production evaluator
yet. Run them from the checkout root, for example
`python experimental/check_cylinder_axis.py reference`. Write their outputs
to the ignored `results/` directory.

- `cylinder_moments/`, `polyhedral/` and the `check_capped_*`,
  `check_cylinder_*`, `*_reference.py` and polyhedral drivers: 3D cylinder
  and tetrahedral prototypes and their Maple comparisons. They wait for the
  3D milestones in [PLAN.md](../PLAN.md).
- `check_disc_moments.py`, `disc_moments/` and `plot_polyhedral_face.py`:
  helpers that the cylinder and polyhedral drivers import.
- `check_hyp2f1.py`, `check_carlson.py`, `check_carlson_third.py`: special
  function drivers, until cleanup stage 6.5 replaces them with tests.
- `support.py`: typed inputs, timing and error units shared by the drivers.

Maintained benchmark drivers stay in [scripts/](../scripts/).
