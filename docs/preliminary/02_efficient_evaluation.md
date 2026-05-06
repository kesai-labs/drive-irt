# Meta Analysis: Efficient Evaluation

```{include} ../_includes/abstracts/02_efficient_evaluation.md
:parser: myst_parser.sphinx_
```

## Overview

Large benchmarks are expensive at scale. MMLU has around 14,000 items {cite}`Hendrycks2021ICLR`, HELM spans hundreds of scenarios {cite}`Liang2022arXiv`, and the Open LLM Leaderboard runs every submission across a comparable volume {cite}`Beeching2023HF`, resulting into a huge amount of CO2 footprint. Efficient evaluation asks whether the same score or rank can be recovered from a small fraction of items. Current methods report 80 to 99 percent cost reduction at 1 to 3 percent error, however on interpolation only {cite}`Polo2024ICML,Kipnis2024arXiv,Xu2024arXiv,Rubinstein2026ICLR`.

## Representative Methods

Two archetypes illustrate how the field approaches anchor selection and score prediction. Throughout, let $i = 1, \ldots, N$ index items in the benchmark pool, $m = 1, \ldots, M$ index source models used for calibration, and $j$ denote a new model to be evaluated.

**tinyBenchmarks.** tinyBenchmarks {cite}`Polo2024ICML` uses IRT features for both selection and prediction. A 2-PL IRT model is fit on a calibration pool of prior model evaluations to obtain per-item parameters $(\alpha_i, \beta_i)$, where $\alpha_i$ is the discrimination vector and $\beta_i$ the difficulty. K-Means clusters the items in this feature space, and around 100 cluster medoids are retained as anchors. For a new model $j$, its correctness on the anchors is used to solve a logistic regression for the ability vector $\theta_j$. Each remaining item $i$ is then predicted by an IRT forward pass,

$$
P_{ij} = \sigma\!\left(\alpha_i^\top (\theta_j - \beta_i)\right),
$$

the probability that model $j$ passes item $i$. A gp-IRT step blends this IRT estimate with the empirical anchor mean for the final score.

**DISCO.** DISCO {cite}`Rubinstein2026ICLR` drops IRT and selects anchors by model disagreement. Let $f^m_c(x_i)$ denote the probability that source model $m$ assigns class $c$ to item $x_i$, with $c = 1, \ldots, C$. The Pairwise Disagreement Score takes the most confident source-model prediction per class and averages over classes,

$$
\mathrm{PDS}(x_i) = \frac{1}{C} \sum_{c=1}^{C} \max_{m} f^m_c(x_i).
$$

High PDS items are those where different source models confidently disagree. The top-$K$ items form the anchor set. For a new model $j$, its full probability vector $f^j(x_i)$ over the anchors (around 3,100 numbers for typical $K$) is reduced to 256 dimensions by PCA and passed through a Random Forest trained to predict the full-benchmark score.

## Open Problems and Conclusions

The headline savings are real and the underlying methods are sound, but two caveats temper how far they generalize: a fundamental extrapolation gap, and a structural risk that small subsets amplify rather than average out.

**Extrapolation Frontier.** All current methods break when evaluating models stronger than the calibration pool {cite}`Zhang2025NeurIPS`. A very simple linear model often matches the fancier estimators, and subset quality decays as the frontier moves. This is the central open question of the subfield.

**Contamination Blind Spot.** If the selected subset contains training-leaked items, the compressed benchmark amplifies the bias rather than averaging it out.

Overall, efficient evaluation targets benchmarks of $10^3$ to $10^5$ items and aim to compress them with a few percentage of items. Driving leaderboards in our scope sit well below that range. At this scale, the ultra-compression regime does not apply, especially since extrapolation properly stays a fundamentally unsolved problem. However, modest savings are still plausible.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
