# ROADMAP: the guided path through Deep Learning (1x): Foundations

This is the master guide. It interleaves the edX course (Units 1-3), the two course books, external material
and the code in this repo. Follow it top to bottom. **Everything in this project runs on a laptop CPU.**

**The two books**
- **FCV**: Torralba, Isola, Freeman, *Foundations of Computer Vision* (MIT Press 2024), free at <https://visionbook.mit.edu/>
- **UDL**: Simon J.D. Prince, *Understanding Deep Learning* (MIT Press 2023), free PDF and notebooks at <https://udlbook.github.io/udlbook/>

> **How the lecture content was mapped.** The 1x lecture slides weren't available when this plan was written.
> The mapping comes from the lecture titles on edX and from MIT 6.7960, the course 1x is drawn from: Session 1
> *Introduction to Deep Learning* (FCV ch. 12-13), Session 3 *Approximation Theory* and Session 6 *Generalization
> Theory* on OCW, plus FCV ch. 9 and 11, which match "The Problem of Learning" and "Generalization, Regularization".
> FCV and UDL section numbers were checked against the online FCV and the UDL PDF (v5.0.2). If a lecture covers
> something not listed here, add it to `notes/lab_journal.md`, and tell your agent so it can extend the phase.

---

## 0. How every phase works: the loop

| # | Step | Why this order |
|---|------|----------------|
| 1 | 📖 **Read** the book sections *before* the lecture | The lecture then works as revision with a second voice, not first contact. |
| 2 | 🔮 **Predict**: write answers in `notes/predictions.md` before running anything | A prediction you can get wrong is how you find out what you don't understand. |
| 3 | 🎥 **Watch** the edX lecture | Pause at every slide that disagrees with your predictions. |
| 4 | ✍️ **Lecture exercises** on edX | Graded checks of the lecture's own framing. |
| 5 | 🛠 **Build**: implement the `TODO(learner)` stubs in the listed order | Each stub has a test, so you know when it works. |
| 6 | 🧪 **Run** the experiment scripts; compare with your predictions | Log surprises in `notes/lab_journal.md`. |
| 7 | 🔗 **External** resources | Kept until after you've built the thing, so you can compare designs instead of copying one. |
| 8 | 📝 **Write** the article section | Draft right away, while the surprises are fresh. |
| 9 | ✅ **Exit check**: answer the questions without notes | If you can't, go back. |

**Tests.** `make test-p1` … `make test-p5`, or a single one: `pytest tests/test_p1_blocks.py -k sigmoid -q`.
When a phase is green, add `phaseN` to `progress.txt` and push. CI then enforces that phase.

**Lecture 3 is long (69 min) and covers three topics.** It's split into Phases 3, 4 and 5. Watch it all once at
the start of Phase 3, then rewatch the relevant segment at the start of Phases 4 and 5.

**Time budget (my estimate, excluding lectures).** P1 8-10 h · P2 8-10 h · P3 8-10 h · P4 10-12 h · P5 10-12 h ·
capstone and publishing 8-10 h. Total ≈ 52-64 h.

---

## Phase 0: Setup (30 min)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q          # ~70 red tests: every stub raises NotImplementedError. That's the starting state.
```
Create a **public** GitHub repo and push the untouched scaffold as the first commit.

---

## Phase 1: Lec. 1 "Building blocks of neural networks" (Unit 1)

**Goal.** Write the building blocks from scratch (stable activations and output layers, LayerNorm, two
hand-written backward passes), prove the perceptron's mistake bound with a test, build XOR by hand, count the
linear regions of ReLU nets, and *watch* networks move data around layer by layer.
**Industry relevance:** most loss-function bugs in production are overflow or underflow bugs, and a fused,
hand-derived softmax-CE backward is how every framework actually does it.

### 1. Read (≈3 h)
- **FCV ch. 12** *Neural Networks*, all of it: 12.2 the perceptron, 12.3 MLPs, 12.4 activations vs parameters,
  12.5 deep nets (12.5.1 nonlinear classification, 12.5.2 universal approximators, 12.5.3 depth vs width),
  12.6.1 tensors and batches, 12.7 catalog of layers, 12.8.
- **FCV ch. 13** *Neural Networks as Distribution Transformers* (short; 13.1-13.5).
- **UDL ch. 3** *Shallow neural networks* (3.1-3.5) and **ch. 4** *Deep neural networks* (4.1-4.5).
- Optional UDL notebooks: `3_1`-`3_4` (shallow networks, regions, activations), `4_1`-`4_3` (composing networks).

### 2. Predict
1. What is `log(1 + exp(1e4))` in float32 if computed naively? What should it be?
2. Can a network whose hidden layers all have **width 2** separate two concentric circles in 2-D? Why or why not?
3. Novikoff's bound with margin γ = 0.01: how loose will it be in practice? 2× or 50×?
4. A ReLU net 2→32→32→32→2: roughly how many linear regions does it have over [−1.2, 1.2]² at init? After training?

### 3. Watch: edX Lec. 1 (68 min). Alternative or second take: MIT OCW 6.7960 Fall 2024, *Lecture 1: Introduction to Deep Learning*.

### 4. Lecture exercises (edX, 3 questions)

### 5. Build
| order | implement | file | test filter |
|---|---|---|---|
| 1 | `sigmoid`, `softplus` (stable) | `blocks/layers.py` | `-k "sigmoid or softplus"` |
| 2 | `logsumexp`, `log_softmax` | layers | `-k "logsumexp or shift"` |
| 3 | `layer_norm` | layers | `-k layer_norm` |
| 4 | `LinearFn.backward`, `SoftmaxCrossEntropyFn.backward` | layers | `-k backward` |
| 5 | `perceptron_train`, `novikoff_bound` | `blocks/perceptron.py` | `-k "perceptron or novikoff"` |
| 6 | `xor_net` (weights by hand) | `blocks/mlp.py` | `-k xor` |
| 7 | `activation_pattern` | `blocks/regions.py` | `-k "pattern or region"` |

### 6. Run
```bash
python scripts/p1_distribution_transformer.py --data circles     # ~45 s
python scripts/p1_distribution_transformer.py --data spirals
python scripts/p1_perceptron.py
```
**Expected (measured while building this repo).** The width-2 tanh network stalls at ~66% on circles and ~73% on
spirals. With width 2, every layer is roughly a continuous deformation of the plane, and you can't pull a disc out
of a ring that way. Width 3 lets it lift the inner disc into a third dimension (Olah 2014). The wide ReLU net reaches
100%, and its region count goes from ~1,600 at init to ~1,800 (circles) or ~1,400 (spirals) after training.
Novikoff's bound holds but is 3× (γ = 0.4) to 30× (γ = 0.01) loose in the worst of 50 orderings.

**Drills.** (1) Rerun with `--width 3`. Does circles reach 100%? (2) Compute `log(1+exp(x))` naively in float32 for
x = 100 and show where it overflows. (3) Fit a power law to mistakes vs γ. Does it scale like γ⁻² as the bound
says, or slower?

### 7. External (after building)
- 3Blue1Brown, *But what is a neural network?* (<https://www.youtube.com/watch?v=aircAruvnKk>), for intuition you can show non-specialists.
- Chris Olah, *Neural Networks, Manifolds, and Topology* (2014): <https://colah.github.io/posts/2014-03-NN-Manifolds-Topology/>. This is the circles result explained.
- TensorFlow Playground (<https://playground.tensorflow.org>): reproduce your width-2 failure in the browser.

### 8. Write → `docs/articles/01-distribution-transformers.md`

### 9. Exit check
1. Derive the stable softplus identity and say which inputs break the naive formula.
2. Derive ∂CE/∂z = softmax(z) − onehot(y). Why do frameworks fuse softmax and CE?
3. State Novikoff's theorem and explain why folding the bias into an augmented input is exact.
4. Why can't a single perceptron compute XOR, and what does the hidden layer in your `xor_net` compute?
5. Why is a ReLU net piecewise linear, and what is a "linear region" in terms of activation patterns?

---

## Phase 2: Lec. 2 "The problem of learning" (Unit 1)

**Goal.** Make ERM concrete as four swappable ingredients, derive every common loss from a likelihood (with
tests against `torch.distributions`), confirm closed form = gradient descent = MAP, and measure the gap between
empirical and true risk on data whose true distribution you know. **Industry relevance:** choosing the
likelihood *is* choosing the loss. Getting uncertainty right (heteroscedastic noise, counts) matters in forecasting, pricing and risk.

### 1. Read (≈3 h)
- **FCV ch. 9** *Introduction to Learning*: 9.1-9.7. Focus on 9.4 key ingredients (and 9.4.1 parameterization),
  9.5 ERM, 9.6 learning as probabilistic inference, 9.7.1 least squares, 9.7.3 softmax regression.
- **UDL ch. 2** *Supervised learning*; **UDL ch. 5** *Loss functions*: 5.1-5.7, especially 5.2, the recipe.
- Preview **FCV 11.3.1** (regularizers as probabilistic priors).
- Optional UDL notebooks: `2_1_Supervised_Learning`, `5_1`-`5_3` (least squares, binary and multiclass CE).

### 2. Predict
1. With a 64-unit MLP and n = 10 noisy samples of a sinusoid, how far apart are training MSE and true MSE?
2. On data whose noise grows with |x|, an MSE model with one global σ, and an NLL model with a learned σ(x): what
   fraction of points lands inside each model's 90% interval **overall**? In the low-noise region? In the high-noise region?
3. What ridge λ corresponds to noise variance 0.25 and prior variance 1?

### 3. Watch: edX Lec. 2 (38 min).

### 4. Lecture exercises (edX, 6 questions)

### 5. Build
| order | implement | file | test filter |
|---|---|---|---|
| 1 | `gaussian_nll`, `heteroscedastic_gaussian_nll` | `learning/losses.py` | `-k "gaussian or heteroscedastic"` |
| 2 | `bernoulli_nll_from_logits`, `categorical_nll_from_logits`, `poisson_nll_from_log_rate` | losses | `-k "bernoulli or categorical or poisson"` |
| 3 | `least_squares`, `ridge`, `map_lambda` | `learning/linear.py` | `-k "least_squares or ridge or map"` |
| 4 | `monte_carlo_true_risk` | `learning/erm.py` | `-k true_risk` |

### 6. Run
```bash
python scripts/p2_losses_mle.py     # ~1 min
python scripts/p2_erm_risk.py       # ~3-5 min
```
**Expected (measured).** Both models reach the same test MSE (≈0.117). The MSE model's 90% interval looks fine
overall (91%) but covers **99.96%** of low-noise points and only **82%** of high-noise points. The NLL model gets
≈90% in both regions. Aggregate calibration hides conditional miscalibration, which is your article hook. The ERM
gap shrinks with n and true risk approaches the 0.09 Bayes floor.

**Drills.** (1) Swap one ingredient at a time in `Learner` (hypothesis, objective, optimizer) and record what
changes. (2) Replace Gaussian by Laplace NLL (= MAE) and add one outlier. Which fit moves? (3) Why can't any model beat 0.09?

**Then do Problem Set 1 on edX.**

### 7. External
- Andrej Karpathy, *A Recipe for Training Neural Networks* (<http://karpathy.github.io/2019/04/25/recipe/>), the practical side of ERM. It's a 6.7960 reading.

### 8. Write → `docs/articles/02-every-loss-is-a-likelihood.md`

### 9. Exit check
1. Derive MSE, BCE and CE from Gaussian, Bernoulli and categorical likelihoods (UDL 5.2 recipe).
2. Why parameterize the variance through log σ², and what goes wrong if the network outputs σ directly?
3. Show ridge = MAP with a Gaussian prior and give λ in terms of σ² and τ².
4. What is the difference between empirical risk, true risk and Bayes risk? Which can you compute on real data?
5. Name FCV's four ingredients of learning and give an example where changing only one of them fixes a model.

---

## Phase 3: Lec. 3 (part 1) "Approximation" (Unit 2)

**Goal.** Prove universal approximation in 1-D by *construction* (weights set by hand) and test the error bound.
Reproduce Telgarsky's depth separation (2^L pieces from O(L) parameters). Then show that **representable is not
learnable**: gradient descent fails to find what depth can express, and spectral bias decides what it finds first.
**Industry relevance:** Fourier features and positional encodings (NeRF, Transformers) exist because of spectral
bias, and "just make it bigger" ignores trainability.

### 1. Read (≈3 h)
- **FCV 12.5.2-12.5.3** (universal approximators, depth vs width).
- **UDL 3.2** (universal approximation theorem), **UDL 4.5** (shallow vs deep), **UDL 20.6** (do networks have to be deep?).
- Telgarsky, *Deep Learning Theory* lecture notes (<https://mjt.cs.illinois.edu/dlt/>), **§2** (classical
  approximation and universal approximation) and **§5** (benefits of depth: the Δ map, depth separation). This is
  the 6.7960 reading. Go for the intuition, not the proofs.

### 2. Predict
1. The K-unit interpolant of sin(2πx): if you double K, by what factor does the max error drop?
2. A depth-5 tent composition has 32 linear pieces. How many hidden units does a 1-hidden-layer ReLU net need to represent it exactly?
3. Train a 10-layer width-4 net and a shallow net with the same 193 parameters on tent⁵. Which gets closer? How many pieces does each find?
4. Fitting sin(2π·1x) + sin(2π·5x) + sin(2π·20x): in what order does an MLP learn the three frequencies?

### 3. Watch: edX Lec. 3 (69 min), all of it once. Alternative: MIT OCW 6.7960 Fall 2024, *Approximation Theory* (Session 3).

### 4. Lecture exercises (edX, 7 questions; do the approximation ones now)

### 5. Build
| order | implement | file | test filter |
|---|---|---|---|
| 1 | `shallow_relu_interpolant` | `approx/construct.py` | `-k "interpolant or h2 or quadratic"` |
| 2 | `tent_net` | construct | `-k "tent or exponential"` |
| 3 | `fourier_features` | `approx/fourier.py` | `-k fourier` |

### 6. Run
```bash
python scripts/p3_approximation.py      # several minutes on CPU
```
**Expected (measured).** (A) Error falls exactly 4× per doubling of K and sits under the h²/8 bound. (B) The
hand-built 31-parameter `tent_net` represents all 32 pieces. Trained by gradient descent with 193 parameters, the
deep net collapsed to **one** piece (MSE 0.083 = the target's variance, so it predicts the mean) and the shallow net
found 11 pieces. (C) The plain MLP's residual drops below 10% at f = 1 by step 200 and at f = 5 by step 600,
but is still **73%** at f = 20 after 8,000 steps. With Fourier features (scale 10), all three are below 1% by step 200.

**Drills.** (1) Why did the deep net collapse? Check the activation patterns: dead ReLUs? Retry with Kaiming init,
LeakyReLU, or initialize *near* the tent solution. (2) Sweep the Fourier scale (1, 10, 100). Where does it start to
overfit noise? (3) Count regions of trained deep vs wide nets at equal parameters with `count_regions_1d`.

### 7. External
- Telgarsky 2016, *Benefits of depth in neural networks* (arXiv:1602.04485). The short version is arXiv:1509.08101.
- Rahaman et al. 2019, *On the Spectral Bias of Neural Networks* (arXiv:1806.08734).
- Tancik et al. 2020, *Fourier Features Let Networks Learn High Frequency Functions* (arXiv:2006.10739) and its project page <https://bmild.github.io/fourfeat/>.
- Montúfar et al. 2014, *On the Number of Linear Regions of Deep Neural Networks* (arXiv:1402.1869).

### 8. Write → `docs/articles/03-representable-is-not-learnable.md`

### 9. Exit check
1. Write the constructive 1-hidden-layer interpolant and explain why c_i is the change of slope.
2. Why does piecewise-linear interpolation error scale as h², and what sets the constant?
3. Explain how composing the tent map doubles the number of pieces, and why a shallow net needs exponentially many units.
4. What does the universal approximation theorem *not* say (about learnability, about width needed, about generalization)?
5. What is spectral bias, and why do Fourier features change it?

---

## Phase 4: Lec. 3 (part 2) "Generalization" (Unit 2)

**Goal.** Measure bias and variance directly (they must add up to test error). Reproduce double descent in closed
form and on MNIST. Run the "rethinking generalization" randomization tests on a CPU. **Industry relevance:**
model-sizing decisions, label-noise tolerance and "more data hurts" regimes are real budget questions.

### 1. Read (≈4 h)
- **FCV ch. 11** *The Problem of Generalization*, all of it: 11.2 under/overfitting through polynomial regression,
  11.3 regularization, 11.4 rethinking generalization, 11.5 the three tools (data, priors, hypotheses) with their experiments.
- **UDL ch. 8** *Measuring performance*: 8.1-8.5, especially 8.2 sources of error and 8.4 double descent.
- **UDL 20.1-20.4** (the case against deep learning; what determines generalization).
- Papers: Zhang et al. 2017 *Understanding Deep Learning Requires Rethinking Generalization* (arXiv:1611.03530) ·
  Belkin et al. 2019 *Reconciling Modern ML Practice and the Bias-Variance Trade-off* (PNAS; arXiv:1812.11118).
- Optional UDL notebooks: `8_1`-`8_4`, `20_1_Random_Data`.

### 2. Predict
1. Polynomial regression of sin(πx), n = 30, σ = 0.3: does *variance* rise monotonically with degree? (Commit.)
2. Random-feature regression with n = 100: test MSE at p = 25, 100 and 1,000 features?
3. After the second descent, does the overparameterized model beat the best *underparameterized* one?
4. MLP on 2,000 MNIST images with 100% random labels: does it reach 100% training accuracy? How many epochs, compared with true labels?

### 3. Watch: rewatch the generalization segment of Lec. 3. Alternative: OCW 6.7960 Fall 2024, *Generalization Theory* (Session 6).

### 4. Lecture exercises (edX; the generalization questions)

### 5. Build
| order | implement | file | test filter |
|---|---|---|---|
| 1 | `bias_variance_decomposition` | `generalize/bias_variance.py` | `-k "decomposition or bias or noise_free"` |
| 2 | `min_norm_least_squares` | `generalize/random_features.py` | `-k "min_norm or double_descent"` |
| 3 | `corrupt_labels` | `generalize/labels.py` | `-k corrupt` |

### 6. Run
```bash
python scripts/p4_bias_variance.py
python scripts/p4_double_descent.py --mnist-n 1000       # ~2 min
python scripts/p4_random_labels.py --n 2000 --epochs 60  # ~5 min
```
**Expected (measured).** Bias² + variance + noise matches the measured test MSE within MC error. **Variance is not
monotone in degree**: degree 1 (0.021) has more variance than degree 3 (0.019), because with a random design a
straight line through a curve is sensitive to where the x's land. Double descent, synthetic (n = 100): test MSE ≈0.62 at p = 5, **≈740** at p = n = 100, then ≈1.55 at p = 3,000.
Here the second descent does **not** beat the classical optimum. MNIST (n = 1,000, one-hot targets): best classical
point 0.047 (p = 250), **spike 130** at p = n, then **0.026** at p = 8,000. Here the overparameterized model *does*
win. Whether the second descent beats the first minimum depends on the problem; that's your article's nuance.
Ridge 0.01 flattens the MNIST spike to 0.15.

Random labels (MLP 784-512-512-10, 2,000 MNIST images, Adam, measured):

| condition | epochs to 100% train | test acc (true labels) |
|---|---|---|
| true labels | 11 | 92.1% |
| 20% corrupted | 31 | 80.7% |
| 50% corrupted | 39 | 56.0% |
| 80% corrupted | 38 | 21.1% |
| 100% random | 35 | **1.1%** |
| shuffled pixels / random pixels | 11 / 11 | n/a |

The net memorizes everything, random labels included, in about 3× the epochs. Test accuracy with 100% random
labels lands *below* chance (1.1% < 10%). That's an artefact of this repo's convention that every corrupted label
differs from the true one, so the net learns to avoid the true class. Explain it in the article. It's exactly the
kind of detail that shows you understood the experiment.

**Drills.** (1) Add 20% label noise to the MNIST double-descent run (`--label-noise 0.2`). Does the peak grow?
(2) Plot the coefficient norm next to test error: the spike is a norm spike. (3) Is test accuracy linear in the label-corruption fraction?

### 7. External
- Nakkiran et al. 2019, *Deep Double Descent* (arXiv:1912.02292) and the OpenAI write-up <https://openai.com/index/deep-double-descent/>.
- Wilson 2025, *Deep Learning is Not So Mysterious or Different* (arXiv:2503.02113), the 2025 course reading. It argues that soft inductive biases explain these phenomena. Use it to stress-test your article.

### 8. Write → `docs/articles/04-double-descent-and-memorization.md`

### 9. Exit check
1. Derive the bias-variance decomposition for squared loss and say what each term depends on.
2. Why does test error spike at p = n for minimum-norm least squares? Give the conditioning or norm argument.
3. Why does gradient descent from zero converge to the minimum-norm interpolator in linear regression?
4. What did Zhang et al.'s randomization tests rule out as an explanation of generalization?
5. Argue the Wilson (2025) position in two sentences, then argue against it in two.

---

## Phase 5: Lec. 3 (part 3) "Regularization" + capstone: grokking (Unit 2) ⭐ flagship

**Goal.** Implement the main regularizers from scratch (dropout, L2 vs decoupled weight decay matched to
`torch.optim.Adam`/`AdamW`, early stopping, label smoothing), compare them **fairly** with error bars, then
reproduce **grokking** on a laptop with a mechanistic progress measure. **Industry relevance:** AdamW's decoupled
weight decay is the default in essentially every large-model training recipe, and grokking or progress measures
are a doorway into mechanistic interpretability.

### 1. Read (≈3-4 h)
- **UDL ch. 9** *Regularization*: 9.1 explicit (9.1.1 probabilistic view, 9.1.2 L2), 9.2 implicit regularization
  in GD and SGD, 9.3 heuristics (early stopping, ensembling, dropout, noise, Bayesian, transfer, SSL, augmentation).
- **FCV 11.3** (regularization, regularizers as priors).
- Papers: Loshchilov & Hutter 2019 *Decoupled Weight Decay Regularization* (arXiv:1711.05101) · Power et al. 2022
  *Grokking* (arXiv:2201.02177) · Nanda et al. 2023 *Progress Measures for Grokking via Mechanistic Interpretability* (arXiv:2301.05217).
- Optional UDL notebooks: `9_1`-`9_5`.

### 2. Predict
1. Under SGD, is L2 regularization identical to weight decay? Under Adam?
2. On 1,000 MNIST images, which regularizer gives the largest test gain over none, and is it outside the seed noise?
3. Modular addition mod 97, 40% of pairs for training, AdamW with weight decay 1.0: how many steps between 100% training accuracy and >95% test accuracy? With weight decay 0?
4. Does the embeddings' Fourier concentration rise *before* test accuracy jumps, or at the same time?

### 3. Watch: rewatch the regularization segment of Lec. 3.

### 4. Lecture exercises (edX; the regularization questions)

### 5. Build
| order | implement | file | test filter |
|---|---|---|---|
| 1 | `dropout` | `regularize/explicit.py` | `-k dropout` |
| 2 | `Adam.step` (with `l2` and `wd`) | explicit | `-k "adam or l2_equals"` |
| 3 | `EarlyStopping.step` | explicit | `-k early` |
| 4 | `smooth_cross_entropy` | explicit | `-k smoothing` |
| 5 | `fourier_energy_fraction` | `regularize/grokking.py` | `-k fourier` |

### 6. Run
```bash
python scripts/p5_grokking.py --steps 8000                # ~10 min for wd=1.0 and wd=0.0
python scripts/p5_grokking.py --fracs 0.3 0.4 0.5 --wds 1.0
python scripts/p5_regularizers.py --seeds 0 1 2           # ~15-30 min
```
**Expected (measured while building this repo, seed 0).**

| step | wd = 1.0: train / test acc | test loss | weight norm | Fourier top-5 | wd = 0.0: test acc | test loss | weight norm | Fourier top-5 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.01 / 0.01 | 4.6 | 113 | 0.117 | 0.01 | 4.6 | 113 | 0.117 |
| 100 | **1.00** / 0.00 | 9.6 | 114 | 0.117 | 0.00 | 10.5 | 125 | 0.117 |
| 1,000 | 1.00 / 0.00 | 12.4 | 98 | 0.128 | 0.00 | 21.8 | 144 | 0.118 |
| 2,000 | 1.00 / 0.03 | 6.8 | 90 | 0.153 | 0.00 | 22.8 | 149 | 0.118 |
| 3,000 | 1.00 / 0.48 | 2.0 | 84 | 0.191 | 0.00 | 28.1 | 162 | 0.119 |
| 4,000 | 1.00 / **0.96** | 0.2 | 79 | 0.234 | 0.00 | 36.4 | 182 | 0.120 |
| 8,000 | 1.00 / 1.00 | 0.0 | 67 | 0.436 | **0.00** | 49.0 | 223 | 0.123 |

So: memorization at ~100 steps, generalization ~3,900 steps later. Without weight decay the net never generalizes,
its weight norm doubles and its test loss keeps climbing. With weight decay, test **loss** turns around (step ~1,000)
and the Fourier measure starts rising (0.12 → 0.15 by step 2,000) while test **accuracy** is still ~0-3%. Hidden
progress comes before the visible jump, consistent with Nanda et al. Verify this on your own seeds before writing it up.

**Regularizer comparison (reduced run while building: n = 1,000, 20 epochs, 2 seeds; test accuracy):**
none 89.7% · L2 (Adam) 89.7% · weight decay (AdamW) 89.9% · dropout 90.0% · early stopping 89.9% ·
label smoothing 90.6% · ensemble ×5 90.0% · **augmentation 92.4%**. The data prior (shift augmentation) was the
only clear win. The rest sit within a few tenths of a point. Caveat: a bootstrap CI over **2 seeds** means
nothing. Rerun with `--seeds 0 1 2 3 4 --epochs 60` before you claim any ranking.

**Drills.** (1) Swap AdamW for Adam with L2 at the same coefficient. Does it still grok? (2) Plot test loss
alongside test accuracy: does loss move before accuracy? (3) Shrink the training fraction to 0.3. How does the
delay scale? (4) Look at the embedding's DFT: which frequencies won?

**Then do Problem Set 2 on edX.**

### 7. External
- Gromov 2023, *Grokking Modular Arithmetic* (arXiv:2301.02679), the same phenomenon with a 2-layer MLP plus an analytic solution.
- Srivastava et al. 2014, *Dropout* (JMLR): <https://jmlr.org/papers/v15/srivastava14a.html>.

### 8. Write → `docs/articles/05-grokking-on-a-laptop.md` (the flagship)

### 9. Exit check
1. Show that L2 and weight decay are equivalent for SGD with a rescaled coefficient, and why they aren't for Adam.
2. Why does inverted dropout scale by 1/(1−p) during training, and what does it do at test time?
3. Define a progress measure (Nanda et al.) and explain why it matters for studying emergence.
4. Give two explanations for why weight decay produces grokking here. Which experiment would separate them?
5. Your regularizer comparison: what makes it fair, and what would make it unfair?

---

## Phase 6: Lab 1 (Unit 3) + capstone + publishing

1. Do **edX Lab 1: Neural Network Foundations** (4 questions). Note where the course's setup differs from yours.
2. `make reproduce` from a clean clone. Fill the README **Results** table with your numbers and their uncertainty.
3. Publish the five articles (cadence in `docs/articles/00-series-plan.md`), one every 1-2 weeks.
4. Pin the repo. Put the grokking figure and two numbers in the first screen of the README.

---

## Appendix A: red-flag catalogue
- Comparing regularizers with different epoch budgets, or tuning one on the test set.
- One seed per configuration, then claiming a 0.3-point gain.
- Reading calibration from an aggregate number only (see Phase 2): check it conditionally.
- Concluding "deep nets can't represent X" from one failed training run (see Phase 3).
- Plotting double descent without the coefficient norm or the ridge curve, so the cause stays invisible.
- Calling something grokking without a no-weight-decay control, or without logging train and test on the same steps.

## Appendix B: course map
| edX unit | item | phase |
|---|---|---|
| Unit 1 | Lec. 1, Lec. 2, Problem Set 1 | P1, P2 |
| Unit 2 | Lec. 3 (approximation, generalization, regularization), Problem Set 2 | P3, P4, P5 |
| Unit 3 | Lab 1: Neural Network Foundations | P6 |
