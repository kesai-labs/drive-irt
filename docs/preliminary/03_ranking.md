# Joint Ranking: Literature Research

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Overview

Joint ranking targets two linked problems. Given many subjects (planners) evaluated on many items (routes), we want to reliably order the subjects by ability and the items by difficulty. Averaging fails in both directions: averaging per-item scores conflates subject ability with item mix, and averaging per-subject scores gives no item-level signal at all. The latent-variable literature, from psychometrics to modern LLM evaluation, has spent nearly a century building better machinery.

## Relevant Lineage

Our regime is specific. We expect $S \approx 20$ to $200$ planners, $N \approx 225$ to $900$ scenes, continuous per-item scores, joint subject and item ranking, and no head-to-head match stream. This filter discards most of the classical ranking literature.

| Milestone | Method | Short abstract |
|---|---|---|
| 1927. Thurstone, *Law of Comparative Judgment* {cite}`Thurstone1927PsychRev` | Comparative Judgment | Models pairwise choice as a comparison of latent Gaussian percepts. Common ancestor of Bradley-Terry and IRT. |
| 1952. Bradley and Terry {cite}`Bradley1952Biometrika` | Bradley-Terry | Logistic pairwise model, $P(i \succ j) = \sigma(\theta_i - \theta_j)$. Backbone of Arena-style ratings. |
| 1960. Rasch {cite}`Rasch1960Book` | 1PL | Joint subject/item latent logistic model with one parameter per item (difficulty $b_n$). Ability and difficulty live on the same scale. |
| 1968. Birnbaum {cite}`Birnbaum1968Book` | 2PL, 3PL | 2PL adds per-item discrimination $\alpha_n$ (slope of the item curve). 3PL adds a lower asymptote for guessing on multiple-choice items. |
| 1971. Mokken {cite}`Mokken1971Book` | Mokken Scale Analysis | Non-parametric IRT. The $H$ coefficient diagnoses unidimensionality without assuming a logistic form. |
| 1981. Barton and Lord {cite}`Barton1981TechReport` | 4PL | Adds an upper asymptote on top of 3PL to model slipping (strong subjects failing easy items due to carelessness). |
| 2019. Chen et al. {cite}`Chen2019AISTATS` | $\beta^3$-IRT | Beta likelihood for continuous responses in $(0, 1)$. Item difficulty and discrimination shape a Beta response curve. |
| 2019-26. IRT and Arena for ML/LLM evaluation {cite}`MartinezPlumed2019AI,Lalor2019EMNLP,Rodriguez2021ACL,Polo2024ICML,Kipnis2024arXiv,Chiang2024ICML` | IRT, Bradley-Terry | Ports IRT to ML classifier evaluation and Bradley-Terry to LLM Arena leaderboards. Introduces amortised and variational IRT at benchmark scale. |

The through-line: observed scores arise from latent traits plus noise. Four dimensions shift across decades.

**Noise model.** The response distribution moves from Gaussian in the Law of Comparative Judgment, to logistic for binary items in Bradley-Terry and 1PL through 4PL, to Beta in $\beta^3$-IRT for bounded continuous responses. Each shift matches the response type.

**Per-item parameters.** Each rung up the IRT ladder adds one parameter and demands more subjects to estimate it stably {cite}`Hambleton1991Book,Embretson2000Book`. 1PL carries difficulty only. 2PL adds discrimination, the slope at which an item separates abilities. 3PL adds a lower asymptote for guessing on multiple-choice items. 4PL adds an upper asymptote for slipping, a strong subject failing an easy item due to carelessness.

**Posterior estimation.** Each generation trades stronger assumptions for tractability at larger scale.

- Joint MLE {cite}`Birnbaum1968Book` estimates subject and item parameters together, biased and inconsistent as the number of subjects grows.
- Marginal MLE with EM {cite}`Bock1981Psychometrika` integrates ability out under a population prior and recovers item parameters by expectation-maximisation. The standard fix.
- Bayesian MCMC {cite}`Natesan2016FP` samples the full joint posterior. Flexible with priors, slow to mix at modern scale.
- Variational and amortised IRT {cite}`Lalor2022arXiv,Polo2024ICML` replaces sampling with a learned encoder, scaling IRT to LLM benchmarks with thousands of items. py-irt {cite}`Lalor2022arXiv` packages Pyro-based SVI with GPU training as a drop-in library.

**Application domain.** IRT moved out of education as new fields hit the same ranking problem. Educational testing from the 1960s to the 2000s {cite}`Hambleton1991Book,Embretson2000Book` is the original setting, with binary correct/incorrect items and large student cohorts. ML classifier evaluation {cite}`MartinezPlumed2019AI,Lalor2019EMNLP` treats models as subjects and benchmark instances as items, recovering instance difficulty and discrimination. LLM benchmarks and Arena-style leaderboards {cite}`Rodriguez2021ACL,Polo2024ICML,Chiang2024ICML` scale IRT to massive benchmarks and run Bradley-Terry over pairwise human preferences.

The 1PL to 4PL ladder is the core IRT progression. The parameter-versus-subjects tradeoff drives the choice for our regime.

## Conclusions

$\beta^3$-IRT {cite}`Chen2019AISTATS` is the natural primary candidate for Alpasim, since it models continuous scores in $[0, 1]$ directly. 1PL serves as the sanity anchor: simple, stable at our subject count, and the baseline that a richer model must beat. 2PL, 3PL, and 4PL require more subjects than we have, and 3PL and 4PL further lack a response-process interpretation outside binary items. Mokken $H$ enters as a diagnostic on unidimensionality rather than a ranker.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
