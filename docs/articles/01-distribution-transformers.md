# Article 1 (outline): Width-2 networks can't untangle circles: neural nets as distribution transformers

**Thesis (edit to your data):** A neural network is a sequence of maps that move the data distribution until
the classes are linearly separable. Width caps which moves are possible: a width-2 net stalls at ~66% on
concentric circles, while width 3 or more reaches 100%.

**Hook:** the six-panel figure of circles being pushed through width-2 layers and failing to separate.

## Skeleton
1. Building blocks in 10 lines: linear layer, pointwise nonlinearity, output layer (FCV 12.7). Why stability is part of the spec (the softplus overflow).
2. The perceptron and a theorem you can test: Novikoff's bound vs measured mistakes (loose by 3-30×).
3. XOR by hand: what one hidden layer buys.
4. Networks as distribution transformers (FCV ch. 13): the layer-by-layer figures for circles and spirals, width 2 vs width 3.
5. Why width 2 fails, topologically (Olah 2014): maps that are close to homeomorphisms can't pull a disc out of a ring.
6. Linear regions: activation patterns, region counts at init vs after training, and why regions are the "pieces" of a ReLU net.
7. The fused softmax-CE backward: (p − y)/B, gradchecked.

## Figures
`p1_layers_circles_w2.png`, `p1_layers_spirals_w2.png`, the width-3 rerun, `p1_regions_*.png`, `p1_perceptron.png`.

## Claims → evidence
| claim | evidence |
|---|---|
| width-2 tanh net: ~66% on circles; width 3: …% | `figures/p1_circles.json` (+ your rerun) |
| Novikoff bound 3-30× loose | `figures/p1_perceptron.json` |
| stable softplus matches torch, naive version overflows | `test_softplus_matches_and_is_stable` |
