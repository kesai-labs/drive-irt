# Joint Ranking: Literature Research

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Overview

Joint ranking asks two linked questions. Given many **subjects** (planners, submissions) evaluated on many **items** (scenes, routes), how do we reliably order:

- the **subjects** by ability, and
- the **items** by difficulty (which items discriminate, which are trivial or noisy).

Averaging per-item scores answers neither question well. It conflates ability with item mix and gives no item-level signal at all. The latent-variable literature, from psychometrics to modern LLM evaluation, has spent nearly a century building better machinery.

## Scope filter

Our regime is specific: $S \approx 20$ to $200$ planners, $N \approx 225$ to $900$ scenes, continuous EPDMS scores in $[0, 1]$, joint subject and item ranking wanted, no head-to-head stream. This filter discards most of the classical ranking literature.

## Relevant lineage

| Milestone | Method | Short abstract |
|---|---|---|
| 1927. Thurstone, *Law of Comparative Judgment* {cite}`Thurstone1927PsychRev` | Comparative Judgment | Models pairwise choice as a comparison of latent Gaussian percepts. Common ancestor of Bradley-Terry and IRT. |
| 1952. Bradley and Terry {cite}`Bradley1952Biometrika` | Bradley-Terry | Logistic pairwise model, $P(i \succ j) = \sigma(\theta_i - \theta_j)$. Backbone of Arena-style ratings. |
| 1960. Rasch {cite}`Rasch1960Book` | 1PL | Joint subject/item latent logistic model with one parameter per item (difficulty $b_n$). Ability and difficulty live on the same scale. |
| 1968. Birnbaum {cite}`Birnbaum1968Book` | 2PL, 3PL | 2PL adds per-item discrimination $\alpha_n$ (slope of the item curve). 3PL adds a lower asymptote for guessing on multiple-choice items. |
| 1971. Mokken {cite}`Mokken1971Book` | Mokken Scale Analysis | Non-parametric IRT. The $H$ coefficient diagnoses unidimensionality without assuming a logistic form. |
| 1981. Barton and Lord {cite}`Barton1981TechReport` | 4PL | Adds an upper asymptote on top of 3PL to model slipping (strong subjects failing easy items due to carelessness). |
| 2019. Chen et al. {cite}`Chen2019AISTATS` | $\beta^3$-IRT | Beta likelihood for continuous responses in $(0, 1)$. Item difficulty and discrimination shape a Beta response curve. Matches our regime. |
| 2019-26. IRT and Arena for ML/LLM evaluation {cite}`MartinezPlumed2019AI,Lalor2019EMNLP,Rodriguez2021ACL,Polo2024ICML,Kipnis2024arXiv,Chiang2024ICML` | IRT, Bradley-Terry | Ports IRT to ML classifier evaluation and Bradley-Terry to LLM Arena leaderboards. Introduces amortised and variational IRT at benchmark scale. |

The through-line: observed scores arise from latent traits plus noise. What changes across decades:

**Noise model.** Gaussian $\to$ logistic $\to$ beta. Each shift matches the response type.

- Gaussian: Law of Comparative Judgment (continuous).
- Logistic: Bradley-Terry, 1PL to 4PL (binary).
- Beta: $\beta^3$-IRT (bounded continuous).

**Per-item parameters.** Each step adds one parameter and demands more subjects {cite}`Hambleton1991Book,Embretson2000Book`.

- 1PL: difficulty.
- 2PL: adds discrimination (how sharply an item separates abilities).
- 3PL: adds lower asymptote (guessing).
- 4PL: adds upper asymptote (slipping, a strong subject failing an easy item).

**Inference.** Each step trades stronger assumptions for tractability at larger scale.

- Joint MLE {cite}`Birnbaum1968Book`: estimate subject and item parameters together. Biased and inconsistent as the number of subjects grows.
- Marginal MLE with EM {cite}`Bock1981Psychometrika`: integrate ability out under a population prior, recover item parameters via expectation-maximisation. The standard fix.
- Bayesian MCMC {cite}`Natesan2016FP`: sample the joint posterior over abilities and item parameters. Flexible priors, slow to mix at modern scale.
- Variational and amortised IRT {cite}`Polo2024ICML`: replace sampling with a learned encoder. Scales IRT to LLM benchmarks with thousands of items.

**Application domain.** IRT moved out of education as new fields hit the same ranking problem.

- Educational testing, 1960s to 2000s {cite}`Hambleton1991Book,Embretson2000Book`: the original setting, with binary correct/incorrect items and large student cohorts.
- ML classifier evaluation {cite}`MartinezPlumed2019AI,Lalor2019EMNLP`: treat models as subjects and benchmark instances as items, recovering instance difficulty and discrimination.
- LLM benchmarks and Arena-style leaderboards {cite}`Rodriguez2021ACL,Polo2024ICML,Chiang2024ICML`: scale IRT to massive benchmarks and run Bradley-Terry over pairwise human preferences.

The 1PL to 4PL ladder is the core IRT progression. The parameter-vs-subjects tradeoff drives the choice for our regime.

## Irrelevant methods

These are well-studied but do not fit the regime.

- **Rank-order models** (Plackett-Luce) {cite}`Luce1959Book,Plackett1975AppStat`: require ranked lists. We have continuous scores.
- **Online rating** (Elo, Glicko, TrueSkill) {cite}`Elo1978Book,Glickman1999AppStat,Herbrich2007NeurIPS`: require a sequential match stream. Planners are refit as a batch.
- **3PL and 4PL IRT** {cite}`Birnbaum1968Book,Barton1981TechReport,Hambleton1991Book`: add guessing (3PL) and slipping (4PL) asymptotes for binary correct/incorrect items. Neither has a response-process interpretation on continuous $[0, 1]$ scores, and both need more subjects than we have.
- **Many-facet Rasch, multidimensional IRT, cognitive-diagnostic models** {cite}`Linacre1989Book,Reckase2009Book,DeLaTorre2011Psychometrika,Junker2001APM`: add rater facets, ability vectors, or discrete skills. We assume a single ability dimension (checked by Mokken $H$). No raters, no discrete skills.
- **Rank-aggregation, graph, and tournament methods** (Kemeny-Young, Rank Centrality, HodgeRank, Massey, Colley) {cite}`Kemeny1959Daedalus,Dwork2001WWW,Negahban2017OR,Jiang2011MP,Massey1997Thesis,Colley2002TechReport`: designed for ordinal or head-to-head data without a parametric latent-trait model. Superseded by IRT when a full scoring matrix is available, as it is here.
- **Learning-to-rank** (RankNet, ListNet, GP preference) {cite}`Burges2005ICML,Cao2007ICML,Chu2005ICML`: learn a scoring function from human preference labels. A different problem.

## Choosing a method for our regime

Two axes drive the choice.

**Response type.**

- Continuous in $[0, 1]$ $\to$ $\beta^3$-IRT.
- Binary $\to$ 1PL or 2PL.

**Subject-to-item ratio.**

- At $S \approx 20$ to $200$, per-item discrimination (2PL, $\beta^3$'s $\alpha_n$) is unstable without strong priors {cite}`Schroeders2025AMPPS,Natesan2016FP`.
- 1PL is the safer sanity anchor.

## Conclusions

- **$\beta^3$-IRT** {cite}`Chen2019AISTATS` is native for continuous $[0, 1]$ scores. **1PL** is the sanity anchor.
- **2PL, 3PL, 4PL** need more subjects than we have. 3PL and 4PL also lack a response-process meaning outside binary items.
- **Mokken $H$** is a diagnostic, not a ranker.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
