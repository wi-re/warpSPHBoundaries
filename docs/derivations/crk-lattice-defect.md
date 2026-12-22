# Exact B7 wall lattice discrepancy in the stationary box

The geometric interval and its midpoint lattice are distinct measures.
For the same fixed gas query and support, their difference has a finite
polynomial expression that includes all B7 knots and the phase of each
knot relative to the wall sites. The identity is an offline comparison
with the registered sampled reference.

Let [a,b) be the solid in the source coordinate s, with uniformly
spaced sites s=a+(j+α)δ, 0≤α<1. The existing midpoint lattice has α=1/2.
Use the Core displacement q=(x−s)/H, grid spacing η=δ/H and signed
anchor κ=(x−a−αδ)/H. The right-closed interval (L,U] in signed q
corresponds to a left-closed source segment. Splitting at q=0 and
q=±1/7, ±3/7, ±5/7, ±1 gives the signed B7 polynomial panels.
Intersect each panel with ((x−b)/H,(x−a)/H]. At a panel endpoint u define

```
theta(u) = 1 + floor((u-kappa)/eta) - (u-kappa)/eta
```

Thus θ is the distance to the next grid point strictly to the right of
u, in units of η. At a grid point θ=1. With Bernoulli polynomials defined
by B₁(v)=v−1/2 and a polynomial p of degree m on a panel, the exact
difference between the sum and integral is

```
eta sum_{L < q_i <= U} p(q_i) - integral_L^U p(q) dq
  = sum_{j=1}^{m+1} eta^j/j! *
      [B_j(theta(U)) p^(j-1)(U) - B_j(theta(L)) p^(j-1)(L)].
```

For the monomial p=qᵐ, including the polynomial integral on the
right gives the difference of ηᵐ⁺¹ Bₘ₊₁(u/η+θ(u))/(m+1) at the two
ends, by the Bernoulli addition identity. The two arguments differ by
the exact number of grid sites in (L,U]. The identity
Bₘ₊₁(v+1)−Bₘ₊₁(v)=(m+1)vᵐ then telescopes over those sites, including
when there are none. Linearity gives the formula for any panel. No
assumption that a panel endpoint or kernel knot lies at a lattice cell
edge is needed. At a support rim the kernel and all the integrands below
vanish, so a site exactly at either rim contributes zero.

Put b(q)=b₇(|q|), and let `defect(p)` denote the sum of the panel
expression above. The geometric difference uses a length weight δ per
midpoint site.

| Term | Polynomial p on each panel | Defect multiplier |
| --- | --- | --- |
| Occupancy or signed moment Mₖ | qᵏ b(q), k=0,1,2 | C₁Hᵏ |
| Full fixed-support spatial derivative Dₖ | d[qᵏ b(q)]/dq | C₁Hᵏ⁻¹ |
| Owen absolute spatial gradient integral U | −sign(q)b′(q) | C₁/H |

Here C₁=823543/92160. B7 decreases in radial distance and has zero
gradient at q=0, so the last row is valid on both sides of the query.
At q=0 the origin panel choice has no effect on any point value. D₁
includes differentiation of the explicit factor q. Its geometric
multiplier is dimensionless. For a one-sided wall the signs under
reflection are (M₀,−M₁,M₂,−D₀,D₁,−D₂,U), and D₀=σU for a
gas-to-solid normal σ, separately for both measures.

At a nonzero interior knot or a rim, the moment polynomials join to
order five. The terms with j≤6 therefore cancel between adjacent
panels. The derivative and norm join to order four at those knots,
giving cancellation for j≤5. At the origin the kernel is an even
polynomial locally. The signed moments and derivatives join smoothly
there. The norm has an origin cusp when the solid contains the query.
Only its common zeroth derivative is needed for j=1 cancellation.
The largest panel degree is eight, so there are at most nine endpoint
coefficients. Endpoint phase and these coefficients can be shared
across the terms. Empty intervals contribute zero. These statements
apply to the mathematical expression in exact arithmetic. Small-defect
cancellation and floor classification near an event would need checking
at Core precision before drawing any production conclusion.

To compare the one-per-site raw counts of the sampled lattice, divide
the geometric differences by δ. For `closedBox`, the raw count,
Owen occupancy statistic and Owen norm statistic differences are
respectively ΔM₀/δ, HΔM₀/δ and H²ΔU/δ, with Δ defined as lattice minus
continuum. A constant continuum density n_b multiplies the geometric
results in the existing interval consumer. Its incident estimate is
a separate, observed model input. The raw midpoint comparison uses
n_b=1/δ and does not fit n_b to any row.

The exact source sums require fixed site spacing, phase, weights and
source support over the segment. If they are used with a different
support for each donor, a gradient or mass profile, or an off-lattice
gas cloud, the identity still evaluates the specified uniform solid
lattice measure. Whether that measure describes the required
continuation is a separate physical assumption. Even a complete
uniform lattice has its own kernel normalization error at H/δ=4.
A correct wall-lattice correction does not imply volume δ, preserve
the affine or gradient moments on a distorted gas cloud, or show
balance when those terms are passed to the current repulsive endpoint
traction.

At the nominal H=4δ=0.02, the signed differences are the same on
opposite faces after reflecting the odd terms. Number-count differences
for the first four gas rows, in inverse length units, are −2.14787174,
−1.79870636, −0.15709004 and −0.000121744. The dimensionless
Owen norm-statistic differences are +0.23741571, −0.19056499,
−0.04691493 and −0.000136353. At the fourth row the first wall site is
at the support rim, giving zero discrete contribution despite positive
continuum overlap. On the full nominal lattice, δΣW is exactly
2097151/2097152. The uniform-lattice count residual is therefore
present even away from walls, with much smaller relative magnitude.

## Checks and ownership

The Maple proof tests both symbolic Bernoulli identities for degrees
zero through eight. It compares the endpoint expression against direct
exact physical B7 sums minus the existing direct world-coordinate
integrals. The summation selects one polynomial piece per actual site
and differentiates the full integrand. The error formula builds the
polynomials independently from the four truncated layers. The script
checks all gas rows of the registered 200-centre, 16-layer-per-wall
box at its nominal H=4δ, and each saved binary query and retained H
in the first-RHS replay. The arbitrary-phase algebra controls use
the same spacing and finite wall length. They sweep all radii where a
site or endpoint belongs to a B7 knot, include radii between events,
and include an origin case in the mathematical domain. The replay
uses exact midpoint spacing about the observed face. Actual sampled
device coordinates can round differently and are a distinct check.

Core B7 supplies the shared point profile. Core's `latticeDensity`
offers full-lattice shell and Fourier normalization and a closed
Wendland specialization. It supplies no clipped or phase-dependent
B7 moment sum. warpSPH's Owen table uses full-lattice point
statistics and its sampled wall branch already owns the actual wall
particles and their neighbour traversal. The analytic incident path
uses the interval terms at the live Gather or frozen Scatter radius.
warpSPHPlotting maps particles to grids through Core and supplies
the existing plotting/export views. No clipped analytic B7 lattice
sum was found there. The bounded polynomial result supports offline
diagnosis with no new solver construction. Replacing the geometric
wall terms by sums over virtual sites would change the wall measure
and introduce lattice data and ownership questions. That change
requires an explicit user decision and is outside this derivation.

[Maple 96](../../maple/96_crk_lattice_defect.mpl) also checks the
[half-line sum](../../maple/crk_lattice_terms.mpl) with a shifted first
site, including a clearance greater than one spacing. Twice the gas
count at a nominal face times δ is 24159220729/24159191040. Its bias
has the opposite sign to the full lattice bias. Use the existing
first-RHS and support replay files for exact binary inputs.

```sh
CRK_REST=results/crk-rest-20261222/cuda-float64.json \
CRK_SUPPORT=results/crk-continuation-20261221/support-closedBox-float64-cuda.json \
bash maple/verify_scripts.sh 96_crk_lattice_defect
```
