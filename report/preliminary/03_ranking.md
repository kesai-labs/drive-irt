# 3. Joint Ranking: Literature Research

## Overview

**Joint ranking** asks two linked questions. Given many **subjects** (planners, submissions) evaluated on many **items** (scenes, routes), how do we reliably order

- the **subjects** by ability, and
- the **items** by difficulty (which items discriminate? which are trivial or noisy?).

Averaging per-item scores answers *neither* question well: it conflates ability with item mix and gives no item-level signal at all. The latent-variable literature, from psychometrics to modern LLM evaluation, has spent nearly a century building better machinery.

## Scope filter

Our regime is specific: $S \approx 20$--$200$ planners, $N \approx 225$--$900$ scenes, continuous EPDMS scores in $[0, 1]$, joint subject + item ranking wanted, no head-to-head stream. This filter discards most of the classical ranking literature.

## Relevant lineage

| Year     | Milestone                                                                                                                                      | Contribution                                                                   |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| 1927     | Thurstone, *Law of Comparative Judgment* {cite}`Thurstone1927PsychRev`                                                                         | Latent-variable pairwise comparison; common ancestor of Bradley--Terry and IRT |
| 1952     | Bradley & Terry {cite}`Bradley1952Biometrika`                                                                                                  | Logistic pairwise model; backbone of Arena-style ratings                       |
| 1960     | Rasch, 1PL {cite}`Rasch1960Book`                                                                                                               | Joint subject/item latent logistic model, one parameter per item (difficulty)  |
| 1968     | Birnbaum, 2PL and 3PL {cite}`Birnbaum1968Book`                                                                                                 | Adds per-item discrimination (2PL); adds lower-asymptote guessing (3PL)        |
| 1971     | Mokken {cite}`Mokken1971Book`                                                                                                                  | Non-parametric IRT; $H$ coefficient for unidimensionality                      |
| 1981     | Barton & Lord, 4PL {cite}`Barton1981TechReport`                                                                                                | Adds upper-asymptote slipping parameter on top of 3PL                          |
| 2019     | Chen et al., $\beta^3$-IRT {cite}`Chen2019AISTATS`                                                                                             | Beta likelihood for continuous responses in $(0, 1)$; our regime               |
| 2019--26 | IRT / Arena for ML and LLM evaluation {cite}`MartinezPlumed2019AI,Lalor2019EMNLP,Rodriguez2021ACL,Polo2024ICML,Kipnis2024arXiv,Chiang2024ICML` | IRT and Bradley--Terry applied to model benchmarking                           |

The through-line: observed scores arise from *latent traits plus noise*. What changes across decades:

- **Noise model.** Gaussian (Law of Comparative Judgment) → logistic (Bradley--Terry, 1PL, 2PL, 3PL, 4PL) → beta ($\beta^3$-IRT). Each shift matches the response type better: continuous-Gaussian, binary-logistic, bounded-continuous-beta.
- **Per-item parameters.** 1PL has difficulty only. 2PL adds discrimination (how sharply an item separates abilities). 3PL adds a lower asymptote for guessing. 4PL adds an upper asymptote for slipping (a strong subject fails an easy item due to carelessness) {cite}`Hambleton1991Book,Embretson2000Book`.
- **Inference.** Joint MLE → marginal MLE with EM {cite}`Bock1981Psychometrika` → Bayesian MCMC → variational inference and amortised IRT at LLM scale {cite}`Polo2024ICML`.
- **Application domain.** Educational testing (1960s--2000s) → ML classifier evaluation {cite}`MartinezPlumed2019AI` → LLM benchmarks and Arena-style leaderboards {cite}`Rodriguez2021ACL,Chiang2024ICML`.

The 1PL--4PL ladder is the core IRT progression. Each step costs one more parameter per item and demands more subjects to estimate stably; this tradeoff drives the choice for our regime.

## Methods set aside

These are well-studied but do not fit the regime:

- **Rank-order models** (Plackett--Luce) {cite}`Luce1959Book,Plackett1975AppStat`: require ranked lists; we have continuous scores.
- **Online rating** (Elo, Glicko, TrueSkill) {cite}`Elo1978Book,Glickman1999AppStat,Herbrich2007NeurIPS`: require a sequential match stream; planners are refit as a batch.
- **3PL / 4PL IRT** {cite}`Birnbaum1968Book,Barton1981TechReport,Hambleton1991Book`: add guessing (3PL) and slipping (4PL) asymptotes for binary correct/incorrect items; neither has a response-process interpretation on continuous $[0, 1]$ scores, and both need more subjects than we have.
- **Many-facet Rasch, multidimensional IRT, cognitive-diagnostic models** {cite}`Linacre1989Book,Reckase2009Book,DeLaTorre2011Psychometrika,Junker2001APM`: add rater facets, ability vectors, or discrete skills. We assume a single ability dimension (checked by Mokken $H$); no raters, no discrete skills.
- **Rank-aggregation / graph / tournament methods** (Kemeny--Young, Rank Centrality, HodgeRank, Massey, Colley) {cite}`Kemeny1959Daedalus,Dwork2001WWW,Negahban2017OR,Jiang2011MP,Massey1997Thesis,Colley2002TechReport`: designed for ordinal or head-to-head data without a parametric latent-trait model. Superseded by IRT when a full scoring matrix is available, as it is here.
- **Learning-to-rank** (RankNet, ListNet, GP preference) {cite}`Burges2005ICML,Cao2007ICML,Chu2005ICML`: learn a scoring function from human preference labels; a different problem.

## Choosing a method for our regime

Two axes drive the choice:

- **Response type.** Continuous in $[0, 1]$ → $\beta^3$-IRT. Binary → 1PL / 2PL.
- **Subject-to-item ratio.** At $S \approx 20$--$200$, per-item discrimination (2PL, $\beta^3$'s $\alpha_n$) is unstable without strong priors {cite}`Schroeders2025AMPPS,Natesan2016FP`. 1PL is the safer sanity anchor.

## Conclusions

- **$\beta^3$-IRT** {cite}`Chen2019AISTATS` is native for continuous $[0, 1]$ scores; **1PL** is the sanity anchor.
- **2PL, 3PL, 4PL** need more subjects than we have; 3PL/4PL also lack a response-process meaning outside binary items.
- Mokken $H$ is a diagnostic, not a ranker.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
