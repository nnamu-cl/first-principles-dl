# first-principles-dl

What neural networks can represent, how they learn, and why they generalize, with every claim measured on a
CPU. This is the code behind my five-part "First Principles" series on [namusanga.com](https://namusanga.com),
written while working through MITx *Deep Learning (1x)* alongside *Foundations of Computer Vision* (Torralba,
Isola, Freeman) and *Understanding Deep Learning* (Prince).

No GPU needed. The longest experiment takes about 13 min on a 4-core AMD EPYC Rome box; most take under a minute.

## What is in here

| part | article | scripts | headline number (seed 0, this box) |
|---|---|---|---|
| 1 | [Width-2 networks cannot untangle circles](https://namusanga.com/blog/width-2-networks-cannot-untangle-circles/) | `p1_distribution_transformer.py`, `p1_perceptron.py` | width-2 tanh net 66.3% on circles, width 3 100%; Novikoff bound 2.8 to 47 times loose |
| 2 | [Every loss is a likelihood](https://namusanga.com/blog/every-loss-is-a-likelihood/) | `p2_losses_mle.py`, `p2_erm_risk.py` | same test MSE (0.117); 90% coverage on the noisy half 82.3% (MSE) vs 90.4% (NLL) |
| 3 | [Representable is not learnable](https://namusanga.com/blog/representable-is-not-learnable/) | `p3_approximation.py` | 31 hand-set params represent 32 pieces; GD with 193 params found 1 (deep) and 10 (shallow) |
| 4 | [Double descent and memorization on a laptop](https://namusanga.com/blog/double-descent-and-memorization-on-a-laptop/) | `p4_bias_variance.py`, `p4_double_descent.py`, `p4_random_labels.py` | test MSE 0.62 to 737 at p = n to 1.56 (synthetic); 0.047 to 130 to 0.026 (MNIST) |
| 5 | [Grokking on a laptop](https://namusanga.com/blog/grokking-on-a-laptop/) | `p5_grokking.py`, `p5_regularizers.py` | memorised at step 100, generalised at step 4000 with weight decay 1.0; with weight decay 0 test accuracy never left zero in 8000 steps |

Every number in the articles comes from a JSON file in `figures/`, written by the script next to it.

## Run it

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q                  # 77 tests, about 10 s
make smoke                 # every script on tiny data, a quick end-to-end check
make reproduce-p1          # or p2 .. p5, or `make reproduce` for everything
```

Each script writes `figures/<name>.png` and `figures/<name>.json`. Each has `--smoke` and a few flags
(`python scripts/p5_grokking.py --help`). Wall-clock on my box (4 cores, no GPU, two scripts running at a time):

| script | time |
|---|---|
| `p1_distribution_transformer.py` (circles, spirals) | 14 s each; width 3 another 23 s and 32 s |
| `p1_perceptron.py` | 14 s |
| `p2_losses_mle.py` | 21 s |
| `p2_erm_risk.py` | 65 s |
| `p3_approximation.py` | 107 s alone, 202 s with two others running |
| `p4_bias_variance.py` | 5 s |
| `p4_double_descent.py` | 52 s |
| `p4_random_labels.py` | 101 s |
| `p5_grokking.py` | 13 min |
| `p5_regularizers.py` | 273 s |

## Layout

```
src/principia/
  blocks/      layers.py (stable ops, LayerNorm, hand-written backward), perceptron.py, mlp.py, regions.py
  learning/    losses.py (every loss as a negative log-likelihood), linear.py (LS / ridge / MAP), erm.py
  approx/      construct.py (constructive UAT, Telgarsky tent net), fourier.py (Fourier features)
  generalize/  bias_variance.py, random_features.py (double descent), labels.py (label and pixel randomisation)
  regularize/  explicit.py (dropout, Adam with L2 and decoupled WD, early stopping, smoothing), grokking.py
  data.py  train.py  utils.py
scripts/       one experiment per file
tests/         77 tests; the checks the articles cite by name
figures/       the PNGs and JSONs the articles use
docs/          RESOURCES.md, the books and papers by topic
```

## Figures

![width-2 layers on circles](figures/p1_layers_circles_w2.png)
![heteroscedastic intervals](figures/p2_heteroscedastic.png)
![approximation](figures/p3_approximation.png)
![double descent](figures/p4_double_descent.png)
![grokking](figures/p5_grokking.png)

## Credits

Course: MITx Deep Learning (1x). Books: FCV (visionbook.mit.edu), UDL (udlbook.github.io). Papers are cited
in the docstrings where used and in `docs/RESOURCES.md`. MIT license.
