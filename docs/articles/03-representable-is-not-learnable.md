# Article 3 (outline): Representable ≠ learnable: a 31-parameter network gradient descent can't find

**Thesis (edit):** Approximation theorems are about existence. A width-2, depth-5 ReLU net with 31 hand-set
parameters represents a function with 32 linear pieces exactly. Gradient descent on a 193-parameter deep net
collapsed to one piece, and a shallow net with the same budget found 11. What GD finds is decided by
trainability and spectral bias, not by expressivity.

**Hook:** the side-by-side of the target sawtooth, the hand-built net and the trained nets.

## Skeleton
1. Universal approximation by construction: the 1-hidden-layer interpolant, with the h²/8 bound tested (the error quarters when K doubles).
2. What UAT doesn't say: how many units, whether you can learn it, whether it generalizes.
3. Depth separation (Telgarsky): composing the tent map, 2^L pieces from O(L) parameters, and why shallow nets need ≥ 2^L − 1 units.
4. The trained-net experiment: deep collapse, shallow partial fit. Then *why* (dead units? init?) and what fixed it in your drills.
5. Spectral bias: frequency-by-frequency residuals over training; Fourier features as the fix; link to NeRF and positional encodings.
6. Takeaway for practitioners: when a model underfits, ask whether it's capacity, optimization or spectral bias, because the fixes differ.

## Claims → evidence
| claim | evidence |
|---|---|
| interpolation error ∝ 1/K², under the bound | `test_error_decays_quadratically_in_units`, `figures/p3_approximation.json` (A) |
| tent^L net: exactly 2^L pieces with 6L+1 params | `test_exponential_pieces_linear_parameters` |
| trained deep: 1 piece, shallow: 11 (same params) | `figures/p3_approximation.json` (B), plus your drill reruns |
| MLP learns f = 1 → 5 → 20 in order; Fourier features fit all | (C) |
