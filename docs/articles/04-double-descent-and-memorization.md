# Article 4 (outline): Double descent and memorization on a laptop: what the bias-variance curve leaves out

**Thesis (edit):** The U-shaped bias-variance curve is a special case. Measured directly, variance isn't even
monotone in model degree. Past the interpolation threshold, error comes back down, and the spike is a spike in
the solution's *norm*. Whether the second descent *beats* the classical optimum depends on the problem: it didn't
on my synthetic task (0.62 vs 1.55) and it did on MNIST (0.047 vs 0.026).

**Hook:** "Variance went *down* when I went from a line to a cubic." Or: the norm-spike plot.

## Skeleton
1. The decomposition, measured: bias² + variance + noise = test MSE (to MC error), using a known generator.
2. The non-monotone-variance surprise and its explanation (random design).
3. Double descent in closed form: random ReLU features plus minimum-norm least squares. The peak at p = n, the coefficient norm, the ridge curves.
4. Why gradient descent picks the minimum-norm interpolator (implicit regularization, UDL 9.2).
5. The same on MNIST, with and without label noise.
6. Rethinking generalization on a CPU: random labels, shuffled pixels, random pixels; epochs to memorize; test accuracy vs corruption.
7. Counterpoint: Wilson (2025) argues none of this is mysterious. Where your results agree with that view, and where they don't.

## Claims → evidence
| claim | evidence |
|---|---|
| decomposition identity holds within 5% | `test_decomposition_identity_holds` |
| var(degree 1) > var(degree 3) at n = 30 | `figures/p4_bias_variance.json` |
| synthetic: 0.62 → ~740 at p = n → 1.55; MNIST: 0.047 → 130 → 0.026 | `figures/p4_double_descent.json` |
| MLP memorizes random labels in ~35 epochs vs 11 for true labels; test acc 1.1% (below chance, and why) | `figures/p4_random_labels.json` |
