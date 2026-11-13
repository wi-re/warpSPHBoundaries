"""LEGACY consumer paths; maintained reference and backend machinery.

New consumers use warpSPHBoundaries.fluxbridge. Shared plan compilers and
independent numerical references here remain required; see legacy/README.md.

Layer A, the edge machinery: exact 2D kernel integrals over polygons as edge line integrals (mpmath reference -> numpy -> torch -> Warp),
FEM nodal weights, tier 3 (curvature expansion) and tier 4 (slender bodies), golden-fixture definitions.  Derivations: docs/derivations/."""
