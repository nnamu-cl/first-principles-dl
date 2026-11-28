# Article series plan: "First Principles"

**Series thesis:** *Deep learning's textbook claims (universal approximation, bias-variance, regularization) are
each true in a narrower way than they're usually stated. Here is each one measured on a laptop, with code and a
test, including the cases where the textbook picture breaks.*

The angle matters. "Neural networks explained" posts are everywhere. Posts that *reproduce a classic result,
report where it fails, and ship a tested repo* are rare, and they read as research-engineering ability.
Everything runs on a CPU, so readers can reproduce the claims. Say that in every post.

| # | Working title | Phase | Primary audience | Core evidence |
|---|---|---|---|---|
| 1 | Width-2 networks can't untangle circles: neural nets as distribution transformers | P1 | broad ML; good LinkedIn reach | layer-by-layer remapping figure; region counts; Novikoff tightness |
| 2 | Every loss is a likelihood, and your MSE model's error bars are wrong exactly where it matters | P2 | applied ML, forecasting, risk | conditional coverage 99.96% / 82% vs 90 / 91 (fill in your numbers) |
| 3 | Representable ≠ learnable: a 31-parameter network gradient descent can't find | P3 | ML engineers, theory-curious | Telgarsky construction vs trained nets; spectral bias and Fourier features |
| 4 | Double descent and memorization on a laptop: what the bias-variance curve leaves out | P4 | broad; classic-paper readers | non-monotone variance; norm spike; random labels |
| 5 ⭐ | Grokking on a laptop: weight decay, memorization and a Fourier progress measure | P5 | research engineers, interpretability | memorize→generalize gap; wd=0 control; Fourier measure timing; regularizer table with CIs |

## Rules for every article
1. **One falsifiable thesis** in the first 3 lines. If your data disagrees with it, change the thesis.
2. **A claims → evidence table** before drafting. Every number traces to `figures/*.json` or a test.
3. **Uncertainty**: seeds × CIs for training results; Monte Carlo standard errors for simulations.
4. **One surprise**: lead with the prediction you got wrong (`notes/predictions.md`).
5. **Reproduce line**: `git clone … && make reproduce-pN`, plus CPU model and wall-clock.
6. **Credit**: FCV and UDL sections, the papers, the course. Make your own figures; don't reuse slide images.
7. 1,500-3,000 words. Code snippets ≤ 25 lines. Link the repo for the rest.

## Where and when
- Canonical copy on your own site (GitHub Pages + Quarto or similar). Cross-post to Medium or Hashnode with the canonical link.
- One article every 1-2 weeks as phases finish. Article 5 can also be pitched as a short technical note or a
  community-forum post on interpretability, since grokking has an active audience there.
- For each: a LinkedIn post (hook = surprise + one figure) and a 5-7-post X/Bluesky thread.

## What hurts credibility
- Restating the textbook. Readers can get that from the books; the value is your measurement and where it disagrees.
- "Deep nets can't do X" from a single failed run (the Phase 3 trap), or gains without CIs.
- Overclaiming about grokking: you reproduced it in one setting. Say which setting.
