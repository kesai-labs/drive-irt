# Efficient Evaluation: Literature Research

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Overview

Large benchmarks are expensive to run at scale: MMLU 14k {cite}`Hendrycks2021ICLR`, HELM {cite}`Liang2022arXiv`, Open LLM Leaderboard {cite}`Beeching2023HF`.

**Efficient evaluation** asks whether we can recover accurate scores and rankings from a small fraction of items.

Current best: 80 to 99% cost reduction at 1 to 3% error, on interpolation only {cite}`Polo2024ICML,Kipnis2024arXiv,Xu2024arXiv,Rubinstein2026ICLR`.

## Representative Methods

Two archetypes illustrate how the field approaches anchor selection and score prediction.

**tinyBenchmarks** {cite}`Polo2024ICML` uses IRT features for both selection and prediction.

- *Anchor selection.* Fit a 2-PL IRT model on the calibration pool to obtain item parameters $(\alpha_i, \beta_i)$, then K-Means cluster items in this feature space and pick around 100 cluster medoids as anchors.
- *Prediction.* Given a new model, run it on the 100 anchors and solve a logistic regression for its ability $\theta$. For each remaining item, predict correctness via the IRT forward pass $P = \sigma(\alpha_i^\top \theta - \beta_i)$. A gp-IRT step blends the IRT estimate with the empirical anchor mean for the final score.

**DISCO** {cite}`Rubinstein2026ICLR` drops IRT entirely and selects anchors by model disagreement.

- *Anchor selection.* For each sample $x_i$ and class $c$, take the most confident source model $\max_m f_c^m(x_i)$, then average over classes to get a Pairwise Disagreement Score $\mathrm{PDS}(x_i) = \frac{1}{C} \sum_c \max_m f_c^m(x_i)$. High PDS items are those where different models confidently pick different answers. Select the top-$K$.
- *Prediction.* Keep the full probability vector a new model outputs on all anchors (roughly 3,100 numbers for typical $K$), reduce to 256 dimensions via PCA, and train a Random Forest to predict the full-benchmark score.

tinyBenchmarks requires a pool of prior model evaluations to fit IRT. DISCO only needs source-model logits on the candidate pool, which is cheaper but ties anchor quality to the diversity of the source pool.

## Open Problems

1. **Extrapolation frontier (fundamental).** All methods break when evaluating models stronger than the calibration pool {cite}`Zhang2025NeurIPS`. Random sampling with Ridge often matches the fancier methods. Subset quality decays as the frontier moves.
2. **Calibration pool dependence.** Most methods need hundreds to thousands of prior model evaluations {cite}`Polo2024ICML,Kipnis2024arXiv`. New benchmarks and new domains have no history. Only Scales++ {cite}`Bean2025arXiv` and SubLIME {cite}`Xu2024arXiv` dodge this.
3. **Contamination blind spot.** If the selected subset contains training-leaked items, the compressed benchmark amplifies the bias.
4. **Modality gap.** Almost all work is NLP. Driving, robotics, and embodied AI benchmarks are untouched.

## Conclusions

Efficient evaluation targets benchmarks of $10^3$ to $10^5$ items.

- NAVSIM has 225 routes {cite}`Cao2025CORL`.
- Alpasim will have around 900 routes.

**No ultra-compression.** tinyBenchmarks {cite}`Polo2024ICML`, metabench {cite}`Kipnis2024arXiv`, and DISCO-style methods {cite}`Rubinstein2026ICLR` target 80 to 99% savings. That regime does not apply at 900 items.

**Modest savings still possible.** A modest subset is plausible. Stratified sampling or IRT-weighted selection could recover full scores within a small error while still saving significant compute.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
