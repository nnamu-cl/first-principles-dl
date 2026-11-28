# first-principles

**What neural networks can represent, how they learn, and why they generalize: every textbook claim reproduced,
tested, and stress-tested on a laptop CPU.**

A companion project to MITx *Deep Learning (1x): Foundations*, built against *Foundations of Computer Vision*
(Torralba, Isola, Freeman) and *Understanding Deep Learning* (Prince).

![tests](https://github.com/nnamu-cl/first-principles-dl/actions/workflows/tests.yml/badge.svg)

> No GPU needed. Every experiment runs on a laptop CPU in seconds to minutes.

## What's inside

| Phase | Lecture | You build | Headline result (fill in yours) |
|---|---|---|---|
| 1 | Building blocks | stable activations/softmax/LayerNorm, hand-written backward passes, perceptron + Novikoff test, XOR by hand, linear-region counter | width-2 nets stall at …% on circles; Novikoff bound …× loose |
| 2 | The problem of learning | losses as likelihoods (Gaussian, heteroscedastic, Bernoulli, categorical, Poisson), least squares / ridge / MAP, true-risk estimator | same MSE, conditional 90%-coverage …% vs …% |
| 3 | Approximation | constructive universal approximator, Telgarsky tent network, Fourier features | 31 hand-set params represent 32 pieces; GD with 193 finds … |
| 4 | Generalization | measured bias-variance, min-norm random features (double descent), label corruption | spike at p = n …; random labels memorized in … epochs |
| 5 | Regularization | dropout, Adam with L2 *and* decoupled WD (matched to torch), early stopping, label smoothing, grokking + Fourier progress measure | grokking after … steps; never with wd = 0 |

## Quickstart
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
make test-p1        # red until you implement Phase 1 (see ROADMAP.md)
make smoke          # every experiment script on tiny data, < 2 min
```
Start with **[ROADMAP.md](ROADMAP.md)**. It tells you what to read, predict, watch, build, run and write, in order.

## Repo map
```
src/principia/
  blocks/      layers.py (stable ops, LayerNorm, custom backward), perceptron.py, mlp.py, regions.py  <- Phase 1
  learning/    losses.py (NLLs), linear.py (LS / ridge / MAP), erm.py (Learner, true risk)          <- Phase 2
  approx/      construct.py (UAT construction, tent net), fourier.py (Fourier features)            <- Phase 3
  generalize/  bias_variance.py, random_features.py (double descent), labels.py (randomization)     <- Phase 4
  regularize/  explicit.py (dropout, Adam L2/WD, early stopping, smoothing), grokking.py           <- Phase 5
  data.py  train.py  utils.py                                                                       <- shared
scripts/       p1_*.py ... p5_*.py: one experiment per file, all support --smoke
tests/         the specification; CI enforces the phases listed in progress.txt
docs/articles  series plan + one outline per article
notes/         predictions.md, lab_journal.md
```
Functions marked `TODO(learner)` raise `NotImplementedError` until you implement them.

## Results
*(Fill this in at the end. Every number needs a CI, a ± over seeds or an MC standard error, and a link to its JSON.)*

## Reproduce
`make reproduce` regenerates every figure on a CPU (total ≈ 1-2 h; wall-clock on my machine: …).

## Credits
Course: MITx Deep Learning (1x). Books: FCV (visionbook.mit.edu), UDL (udlbook.github.io). Papers are cited where
used. Code: MIT license.
