# Edge reduction of the gradient (2D)

**Status:** [V] Maple (half-plane symbolic, per block and per kernel) ; mpmath `h`-scaling; Warp frontend vs the mpmath edge reference
**Tier(s):** 1, 2 · **Dimension:** 2D
**Depends on:** `edge-value-identity.md`
**Implemented in:** `tests/oracles/core.py::gradient`, `::moment_gradient` (stage 1)
**Verified by:** `maple/11_truncated_monomials.mpl`, `maple/13_halfplane.mpl`, `tests/oracles/test_moments.py`, `tests/test_fluxbridge_frontend.py`

## 1. Statement

$$\nabla_x\!\int_T W(|x-x'|)\,dA' \;=\; -\sum_e n_e \int_{\text{chord}_e} W(r)\,ds ,$$

and the first moment

$$\int_T y\,W\,dA \;=\; -\sum_e n_e\int_{\text{chord}_e}\Psi(r)\,ds,\qquad \Psi(r)=\int_r^1 tW(t)\,dt .$$

More generally `∂_{x_j} ∫_T y^α f = −Σ_e n_{e,j} ∫_chord y^α f ds`.

## 2. Assumptions and validity

As for the value identity. Both are **purely local**: only edges whose chord
is non-empty contribute; no indicator term (the gradient of `1[x∈T]` is zero
almost everywhere, and the chord jump at `x` crossing an edge cancels it). The gradient is
continuous across an edge (the chord is), so there is no convention needed on an edge or at a
vertex.

## 3. Derivation

`∂_{x_j}∫_T g(x'−x) dA' = −∫_T ∂_{y_j} g = −∮ n_j g ds` (Reynolds / Gauss–Green for a bounded
function `g`, jumps included: it holds **per truncated block**, no cancellation between blocks of a
continuous kernel is required). First moment: `y W = ∇_y(−Ψ)` with `Ψ` compact.

## 4. Special cases and limits

Half-plane (solid `{y > d}`, `n = (0,−1)`): `∇λ = (0, ∫_{−L}^{L} W ds)` and `∫ W ds = −dλ_2/dd`
(Maple symbolic, 4 kernels).

## 5. Checks

| check | how | tolerance | status |
|---|---|---|---|
| per block, half-plane symbolic: `−dV/dd = 2 I_n(L)`, `n = 0…12` | Maple | exact | [V] |
| per kernel, half-plane vs `−dλ_2/dd` (`diff` of the exported closed forms; w2/w4/w6, cubic A/B) | Maple symbolic (`simplify = 0`) + 50 digits | exact / 7e-46 | [V] |
| `h`-scaling of moment gradients, `∂m_α ∝ h^{k−1}` | `test_moments.py::test_h_scaling_of_moments` | 1e-35 | [V] |
| Warp occupancy gradient vs the mpmath edge reference on the same representable inputs, FP32/FP64 | `tests/test_fluxbridge_frontend.py` | per precision | [V] |

Retired quadrature, polar-oracle and finite-difference comparisons are at tag `pre-cleanup-20261128`; they are not oracles.
| `x` on an edge / at a vertex vs polar | `test_degenerate.py` | 1e-30 | [V] |
| first moment (`k = 1`) | `maple/12`, `maple/13`, `test_moments.py` | see `moments-recursion.md` | [V] |

## 6. Known failure modes

Float32/autodiff traps listed in `../backends-and-verification.md` (clipping, jumps of individual terms).
In float64 the 53-bit emulation gives ≲ 6e-14 absolute (largest for generic cases: cancellation among
the large alternating kernel coefficients).

## 7. Open questions

Shape derivative (w.r.t. vertices): edge-local, to be derived for the adjoint
(see `../backends-and-verification.md`).
