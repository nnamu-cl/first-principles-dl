# Article 2 (outline): Every loss is a likelihood, and your MSE model's error bars are wrong exactly where it matters

**Thesis (edit):** Picking a loss means picking a noise model. On data whose noise varies with the input, an MSE
model and a heteroscedastic-NLL model have the *same* accuracy. But the MSE model's 90% intervals cover ~100% of
easy cases and ~82% of hard ones, while the overall number looks perfect (91%).

**Hook:** "Same test MSE. Same overall calibration. Very different behavior on the cases that matter."

## Skeleton
1. Learning as ERM: FCV's four ingredients (data, hypothesis space, objective, optimizer).
2. The UDL recipe: pick p(y | θ), let the network output θ, minimize −log p. MSE, BCE, CE and Poisson all come out of it (tested against `torch.distributions`).
3. Closed form = gradient descent = MAP: ridge λ = σ²/τ², verified three ways.
4. Empirical vs true risk on known distributions: the gap vs n, and the Bayes floor.
5. The heteroscedastic experiment: the interval plot, aggregate vs conditional coverage table.
6. Why log-variance parameterization, and the failure modes (variance collapse; check it).
7. Where this shows up at work: forecasting, pricing, risk scoring. Always report *conditional* calibration.

## Figures
`p2_heteroscedastic.png`, `p2_erm_risk.png`, a coverage table (nominal vs observed at 50/80/90/95%).

## Claims → evidence
| claim | evidence |
|---|---|
| same test MSE (≈0.117) for both models | `figures/p2_heteroscedastic.json` |
| MSE model: 99.96% / 82% conditional coverage vs NLL ≈90 / 91 | same |
| ridge == MAP == GD fixed point | `test_map_equals_ridge`, `test_gd_converges_to_closed_form_ridge` |
