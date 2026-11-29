# Factored material contractions

The physical action needs a force-density polynomial and moments, not separate
stored fields for every eventual output. Use centred barycentrics
ζ=(λ1−1/3,λ2−1/3), and write D(ζ), us(ζ) and test functions Ni(ζ).
For resistance degree r and velocity/test degree p, define

```
Du(ζ) = D(ζ) us(ζ),             degree r+p <= 6,
g(ζ)  = D(ζ) u_fluid(ζ) - Du(ζ),
Tα    = integral ζ^α g(ζ) W_h(x-q) dx.
```

For affine fluid velocity, u_fluid=u+G(x−q). Physical x−q is affine in ζ.
The analytic moment producer already covers the maximum r+2p degree required
by nodal reaction/power (nine at P3/P3; affine position terms are no higher).
Finite polynomial projections consume those moments locally:

```
fluid force       = -m T0,
nodal reaction i  =  m sumα Ni,α Tα,
dissipated power  =  m integral (u_fluid-us) dot g W dx,
gradient load     = -m integral g outer (x-q) W dx.
```

Power consumes the slip polynomial against the same Tα. Position/test factors
are short local contractions; they need no ND, NDu, energy or affine product
packs. The affine RHS retains the existing supplied-gradient correction.
Summing nodal reactions gives minus fluid force by partition of unity. Combining
fluid, skeleton and supplied-gradient work gives negative dissipated power.
Thus this factorization preserves the existing force/work identity and units.
No AD is introduced.

The optional preparation retains only Du at its actual degree: two components
and (r+p+1)(r+p+2)/2 monomials. P3/P3 needs 56 scalars per element. Default
recomputation retains zero. Both modes own original D/us controls for updates,
guards and the existing exterior Bernstein contraction.

Query moments are translated in place into this centred chart using the existing
finite two-axis binomial translation, shared with compact A/b. Outside the
bounded query chart, original Bernstein controls and their existing physical
contraction remain in use. Replacing that exterior chart with a centred-cache
translation is not justified by this algebra. A homogeneous Bernstein cache
forced through every chart failed retained thin-W6 checks and was rejected.

Compact A=∫D W and b=∫Du W consume the degree-six-or-lower moments; b never includes
the affine-gradient correction. Preparation, moment translation and contractions
all remain in the selected runtime scalar type. Independent pointwise cache,
physical oracle, work, updates and storage tests are in
`tests/fluxbridge/test_compact_prepared_materials.py`, `test_material_defaults.py`
and `test_material_integrals.py`. See the
[current execution/storage contract](../fluxbridge-direct-material.md) for
qualification and measured tradeoffs.
