# 3. Joint Ranking: Literature Research

## Overview

**Joint ranking** asks two linked questions. Given many **subjects** (planners, submissions) evaluated on many **items** (scenes, routes), how do we reliably order

- the **subjects** by ability, and
- the **items** by difficulty (which items discriminate? which are trivial or noisy?).

Averaging per-item scores answers *neither* question well: it conflates ability with item mix and gives no item-level signal at all. The latent-variable literature, from psychometrics to modern LLM evaluation, has spent nearly a century building better machinery.

## Scope filter

Our regime is specific: $S \approx 20$--$50$ planners, $N \approx 225$--$900$ scenes, continuous EPDMS scores in $[0, 1]$, joint subject + item ranking wanted, no head-to-head stream. This filter discards most of the classical ranking literature.

## Relevant lineage

| Year | Milestone | Contribution |
|---|---|---|
| 1927 | Thurstone, *Law of Comparative Judgment* {cite}`Thurstone1927PsychRev` | Latent-variable pairwise comparison; common ancestor of Bradley--Terry and IRT |
| 1952 | Bradley & Terry {cite}`Bradley1952Biometrika` | Logistic pairwise model; backbone of Arena-style ratings |
| 1960 | Rasch {cite}`Rasch1960Book` | 1PL IRT: joint subject/item latent logistic model |
| 1968 | Birnbaum {cite}`Birnbaum1968Book` | 2PL IRT: adds per-item discrimination |
| 1971 | Mokken {cite}`Mokken1971Book` | Non-parametric IRT; $H$ coefficient for unidimensionality |
| 2019 | Chen et al., $\beta^3$-IRT {cite}`Chen2019AISTATS` | Beta likelihood for continuous responses in $(0, 1)$ — our regime |
| 2019--26 | IRT / Arena for ML and LLM evaluation {cite}`MartinezPlumed2019AI,Lalor2019EMNLP,Rodriguez2021ACL,Polo2024ICML,Kipnis2024arXiv,Chiang2024ICML` | IRT and Bradley--Terry applied to model benchmarking |

The through-line: observed scores arise from *latent traits plus noise*. What changes across decades is the noise model (Gaussian → logistic → beta), the parameterisation, and the inference machinery (MLE → MCMC → VI).

## Methods that survive the scope filter

| Family | Principle (one line) | Representative work |
|---|---|---|
| **Classical IRT (1PL / 2PL)** | Joint logistic model of ability and difficulty; 2PL adds per-item discrimination | Rasch {cite}`Rasch1960Book`, Birnbaum {cite}`Birnbaum1968Book` |
| **Continuous-response IRT** | Beta likelihood directly on scores in $(0, 1)$; native fit for EPDMS | $\beta^3$-IRT {cite}`Chen2019AISTATS` |
| **Non-parametric IRT (diagnostic)** | Monotone item response; Mokken $H$ tests unidimensionality | Mokken {cite}`Mokken1971Book`, Sijtsma & Molenaar {cite}`Sijtsma2002Book` |
| **IRT for ML / LLM benchmarks** | IRT applied to classifier and LLM evaluation; subset selection | Martínez-Plumed et al. {cite}`MartinezPlumed2019AI`, Lalor et al. {cite}`Lalor2019EMNLP`, Rodriguez et al. {cite}`Rodriguez2021ACL`, Polo et al. {cite}`Polo2024ICML`, Kipnis et al. {cite}`Kipnis2024arXiv` |
| **Pairwise / Arena-style** | Bradley--Terry on pairwise wins with non-parametric bootstrap CIs | Bradley--Terry {cite}`Bradley1952Biometrika`, Chatbot Arena {cite}`Chiang2024ICML` |

## Methods set aside

These are well-studied but do not fit the regime:

- **Rank-order models** (Plackett--Luce): require ranked lists; we have continuous scores.
- **Online rating** (Elo, Glicko, TrueSkill): require a sequential match stream; planners are refit as a batch.
- **Many-facet Rasch, multidimensional IRT, cognitive-diagnostic models**: add rater facets, ability vectors, or discrete skills. We assume a single ability dimension (checked by Mokken $H$); no raters, no discrete skills.
- **Rank-aggregation / graph / tournament methods** (Kemeny--Young, Rank Centrality, HodgeRank, Massey, Colley): designed for ordinal or head-to-head data without a parametric latent-trait model. Superseded by IRT when a full scoring matrix is available, as it is here.
- **Learning-to-rank** (RankNet, ListNet, GP preference): learn a scoring function from human preference labels; a different problem.

## Choosing a method for our regime

```{mermaid}
graph TD
    A["Response matrix: 20-50 planners x 225-900 scenes,<br/>continuous EPDMS in [0,1]"] --> B["Primary: beta3-IRT on native scores"]
    A --> C["Sanity anchor: 1PL on binarised scores,<br/>fit with NUTS (not mean-field)"]
    A --> D["Diagnostic: Mokken H for unidimensionality"]
    B --> E["Intervals: NUTS posterior HDIs;<br/>item-bootstrap as model-agnostic cross-check"]
```

Two axes drive the choice: **response type** (continuous in $[0, 1]$ → $\beta^3$-IRT; binary → 1PL/2PL) and **subject-to-item ratio**. At $S \approx 20$--$50$, per-item discrimination (2PL, $\beta^3$'s $\alpha_n$) is unstable without strong priors {cite}`Schroeders2025AMPPS,Natesan2016FP`; 1PL is the safer sanity anchor. Mean-field VI underestimates posterior variance and loses the $\theta$--$\beta$ correlation ridge characteristic of IRT {cite}`Blei2017JASA`; NUTS {cite}`Hoffman2014JMLR` is the default fitter at our scale. Chatbot Arena's non-parametric item-bootstrap {cite}`Chiang2024ICML` is the model-agnostic cross-check on intervals.

## Implications

Our regime — small subject pool, hundreds of items, continuous scores — is the *opposite diagonal* from the 2024--2026 LLM-evaluation wave, which operates at $S \gg N$ with binary correctness. That wave has pushed amortised and coreset IRT {cite}`Polo2024ICML,Kipnis2024arXiv`; those methods do not apply here. Classical IRT in the item-rich, subject-poor, continuous-response corner, made honestly robust, is the open opportunity and the directly relevant prior art is thin.

## Conclusions

:::{important}
- Averaging fails structurally at both subject- and item-ranking; not a tuning issue.
- Latent-variable models have been the right frame since Thurstone (1927). For our regime, $\beta^3$-IRT {cite}`Chen2019AISTATS` is the native model on continuous $[0, 1]$ scores.
- 1PL is the safer sanity anchor given the small subject pool; 2PL and $\beta^3$-IRT's discrimination parameter need more subjects to stabilise.
- Mokken $H$ is kept as the unidimensionality diagnostic, not as the ranking method.
- Mean-field VI is biased at this scale; NUTS + posterior HDIs is the reporting default; bootstrap over items is the model-agnostic cross-check.
:::

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
