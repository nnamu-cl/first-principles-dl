# Article 5 (outline, flagship): Grokking on a laptop: weight decay, memorization and a Fourier progress measure

**Thesis (edit):** On modular addition, a small MLP memorizes the training set in ~100 steps and generalizes ~3,900
steps later. Remove weight decay and it never generalizes in 8,000 steps. Test loss, weight norm and a Fourier
measure on the embeddings all move during the plateau, before test accuracy does.

**Hook:** the train/test accuracy plot with the long flat test line, then the jump, next to the wd=0 control that never jumps.

## Skeleton
1. Regularization from scratch: dropout, L2 vs decoupled weight decay (matched to `torch.optim.Adam`/`AdamW` to 1e-6, then shown *not* equivalent), early stopping, label smoothing.
2. A fair regularizer comparison on 1,000 MNIST images: same budget, hyperparameters chosen on validation, seeds with CIs. Which ones are actually outside the noise?
3. Grokking setup: the task, the model, the optimizer. Every hyperparameter stated; CPU and wall-clock.
4. The result and the control. Weight-norm trajectory during the plateau.
5. Looking inside: DFT of the embedding matrix; the top-5-frequency energy fraction over training; which frequencies won.
6. Is it a progress measure? Compare when the Fourier measure moves with when test accuracy and test loss move.
7. Training-fraction sweep: how the delay scales with data.
8. Limits: one task, one architecture, one seed family. What would make this a real claim (more seeds, other operations, a transformer).

## Claims → evidence
| claim | evidence |
|---|---|
| memorized by ~100 steps, test > 95% at ~4k (wd = 1.0) | `figures/p5_grokking.json` (memorized_at, generalized_at) |
| wd = 0: test accuracy ≈ 0 through 8k steps | same |
| Fourier top-5 fraction 0.12 → 0.15 by step 2k (test acc 3%) → 0.44 at 8k; flat with wd = 0 | same (`fourier_frac`) |
| Adam-L2 ≠ AdamW | `test_l2_equals_wd_for_sgd_but_not_for_adam` |
| regularizer X beats none outside seed CIs | `figures/p5_regularizers.json` |
