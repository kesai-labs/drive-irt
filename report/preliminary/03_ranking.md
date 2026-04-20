# 3. Ranking: Literature Research

## Overview

**Ranking** asks two linked questions: given many **subjects** (models, planners, submissions) evaluated on many **items** (routes, scenes, test instances), how do we reliably order

- the **subjects** by ability, and
- the **items** by difficulty (which items discriminate? which are trivial or noisy?).

A leaderboard that averages per-item scores answers *neither* question well: it conflates ability with item mix, and produces no item-level signal at all. The literature has spent nearly a century building better machinery.

## Problems with average-score leaderboards

1. **Items are treated as equally informative.** Averaging assigns equal weight to every item regardless of difficulty or discrimination. Psychometrics has known since Thorndike that test scores should be weighted by information content; this is the entire motivation for IRT-based test scoring {cite}`Embretson2000Book,Hambleton1991Book`.
2. **Ranking is sensitive to item-set composition.** Because the mean is a linear operator over items, adding easy items shifts all subjects up and hard items shifts all down without changing *relative* information meaningfully: leaderboards become a function of curation choices rather than ability {cite}`MartinezPlumed2019AI`.
3. **Saturation collapses discrimination.** As top subjects approach the ceiling, the ranking is decided by a handful of near-ceiling items, making the order fragile and high-variance. This is documented across LLM benchmarks {cite}`Liang2022arXiv,Srivastava2023TMLR` and is precisely the Fisher-information argument IRT operationalises.
4. **Variance / reliability is invisible.** Two subjects with the same mean can have very different per-item profiles; averaging discards the consistency information that a deployment decision actually cares about {cite}`Embretson2000Book`.
5. **Outliers dominate.** A single catastrophic or anomalous item contributes linearly to the mean, which is a well-known robustness failure of the arithmetic mean versus rank-based or trimmed statistics {cite}`Huber2009Book`.
6. **Gameability.** When item weights are uniform and known, any subject can optimise the cheapest-to-improve items: a standard Goodhart effect on aggregate metrics {cite}`Manheim2019arXiv`, and a documented failure mode for public benchmarks.

Every one of these failures is a direct consequence of *treating items as independent and equally weighted*. IRT and paired-comparison both relax that assumption, in different ways.

## A short history

| Year | Milestone | Contribution |
|---|---|---|
| 1927 | Thurstone, *Law of Comparative Judgment* {cite}`Thurstone1927PsychRev` | Latent-variable paired comparison, ancestor of BT *and* IRT |
| 1952 | Bradley & Terry {cite}`Bradley1952Biometrika` | Logistic paired-comparison, closed-form MLE |
| 1959–75 | Luce / Plackett {cite}`Luce1959Book,Plackett1975AppStat` | Rank-order (top-k) extensions |
| 1960 | Rasch {cite}`Rasch1960Book` | 1PL IRT: first joint subject/item latent model |
| 1968 | Birnbaum {cite}`Birnbaum1968Book` | 2PL/3PL: discrimination + guessing parameters |
| 1971 | Mokken {cite}`Mokken1971Book` | Non-parametric IRT (ordinal, no logistic assumption) |
| 1978 | Elo {cite}`Elo1978Book` | Online paired update, backbone of chess/sports |
| 1989 | Linacre, MFRM {cite}`Linacre1989Book` | Many-Facet Rasch (raters, tasks, conditions) |
| 1999 | Glickman, Glicko {cite}`Glickman1999AppStat` | Bayesian Elo with rating deviation |
| 2007 | Herbrich et al., TrueSkill {cite}`Herbrich2007NeurIPS` | Gaussian factor-graph ranking, teams + uncertainty |
| 2019–26 | LLM-wave revival {cite}`Lalor2019EMNLP,Rodriguez2021ACL,Polo2024ICML,Kipnis2024arXiv` | IRT re-discovered for benchmark compression |

The through-line: every major ranking framework descends from Thurstone's insight that *observed comparisons* arise from *latent traits plus noise*. What changes is the noise model (Gaussian → logistic → beta), the parameterisation (fixed → random-effects → neural), and the inference machinery (MLE → EM → MCMC → VI → amortised).

## Methods landscape

| Family | Principle (one line) | Representative work |
|---|---|---|
| **Thurstonian / paired comparison** | Latent ability difference + Gaussian/logistic noise → win probability | Thurstone {cite}`Thurstone1927PsychRev`, Bradley–Terry {cite}`Bradley1952Biometrika` |
| **Online rating** | Sequential update of ability from match outcomes | Elo {cite}`Elo1978Book`, Glicko {cite}`Glickman1999AppStat`, TrueSkill {cite}`Herbrich2007NeurIPS` |
| **Rank-order** | Top-k choice probability from latent scores | Plackett–Luce {cite}`Luce1959Book,Plackett1975AppStat` |
| **Classical IRT (1/2/3/4PL)** | Joint logistic model of ability × difficulty (± discrimination, guessing) | Rasch {cite}`Rasch1960Book`, Birnbaum {cite}`Birnbaum1968Book`, Embretson & Reise {cite}`Embretson2000Book` |
| **Many-Facet Rasch** | Add rater/condition facets to IRT | Linacre {cite}`Linacre1989Book` |
| **Multidimensional IRT (MIRT)** | Ability is a vector; items load on subsets | Reckase {cite}`Reckase2009Book` |
| **Cognitive Diagnostic Models** | Discrete latent skills instead of continuous ability | DINA {cite}`Junker2001APM`, G-DINA {cite}`DeLaTorre2011Psychometrika` |
| **Non-parametric IRT** | Monotone item response without logistic form | Mokken {cite}`Mokken1971Book` |
| **Continuous-response IRT** | Beta / Gaussian likelihood for scores in (0, 1) | $\beta^3$-IRT {cite}`Chen2019AISTATS` |
| **Explanatory IRT / GLMM** | IRT as a generalised linear mixed model | De Boeck & Wilson {cite}`DeBoeck2004Book` |
| **Rank aggregation / social choice** | Combine orderings without a latent model | Kemeny–Young {cite}`Kemeny1959Daedalus`, Dwork et al. {cite}`Dwork2001WWW` |
| **Spectral / graph ranking** | Stationary distribution of pairwise-win Markov chain; or Hodge decomposition | Rank Centrality {cite}`Negahban2017OR`, HodgeRank {cite}`Jiang2011MP` |
| **Tournament / sports ratings** | Solve linear system from win/loss matrix | Massey {cite}`Massey1997Thesis`, Colley {cite}`Colley2002TechReport` |
| **Preference learning (ML)** | Learn a scoring function from pairwise/listwise labels | RankNet {cite}`Burges2005ICML`, ListNet {cite}`Cao2007ICML`, GP preference {cite}`Chu2005ICML` |
| **Crowd paired comparison** | BT augmented with worker reliability | Crowd-BT {cite}`Chen2013WWW` |
| **Adaptive testing (CAT)** | IRT-driven item selection to minimise posterior variance | Weiss & Kingsbury {cite}`Weiss1984JEM` |
| **LLM benchmark curation** | IRT-based subset selection or arena-style BT | tinyBenchmarks {cite}`Polo2024ICML`, metabench {cite}`Kipnis2024arXiv`, Chatbot Arena {cite}`Chiang2024ICML` |

The three paradigms that matter in practice are (i) **IRT-family** when you want both subject *and* item ranks, (ii) **paired-comparison / online rating** when you only want subjects and have head-to-head data, and (iii) **rank aggregation / graph methods** when you have orderings but no parametric model.

## Choosing a method

```{mermaid}
graph TD
    A["Response matrix: N subjects x M items"] --> B{"Data type?"}
    B -->|binary correct/incorrect| C["Standard IRT: 1PL / 2PL / 3PL"]
    B -->|pairwise outcomes| D["Bradley-Terry / Elo / TrueSkill"]
    B -->|ranked lists| E["Plackett-Luce"]
    B -->|continuous scores in 0-1| F["beta3-IRT"]
    C --> G{"Subject count?"}
    G -->|"small (N < ~200)"| H["Rasch/1PL + Bayesian priors;<br>or reformulate as pairwise + BT"]
    G -->|"medium (~200-1000)"| I["2PL with hierarchical priors,<br>NUTS for stability; or classical MMLE via mirt"]
    G -->|"large (N > ~1000)"| J["Amortised / coreset IRT<br>(tinyBenchmarks, metabench, PSN-IRT)"]
    D --> K["Bootstrap CIs<br>(Chatbot Arena style)"]
    E --> L["Stan / NumPyro Plackett-Luce"]
    F --> M["Custom Pyro / NumPyro beta3 model"]
```

Two axes dominate the choice: **response type** (binary / pairwise / ranked / continuous) and **subject-to-item ratio**. Sample-size thresholds above follow Schroeders & Gnambs {cite}`Schroeders2025AMPPS` and classical psychometrics guidance {cite}`Hambleton1991Book`. Rank-aggregation and graph methods (Kemeny–Young, Rank Centrality, HodgeRank) are orthogonal fallbacks when the data is ordinal/partial and no parametric model is wanted.

## Implications

Regime: small subject pool, many items, continuous scores in $[0, 1]$; the left branch of the decision tree, opposite diagonal from the 2024–2026 LLM-eval wave. Paradigm (IRT) right; the off-the-shelf default (`py-irt` 2PL + mean-field SVI) is wrong for this regime {cite}`Schroeders2025AMPPS,Blei2017JASA`.

Opening: classical IRT made honestly robust in the *item-rich, subject-poor, continuous-response* corner, untouched by the LLM-eval wave, directly relevant to driving benchmarks.

## Possible problems specific to IRT

Having settled on IRT as the paradigm, the landscape-level failure modes that the next chapter has to address:

1. **Low subject count is hostile to 2PL.** Simulation-based guidance puts stable 2PL estimation in the hundreds of subjects; 1PL/Rasch with Bayesian priors is the usable fallback at $S \sim 100$ {cite}`Schroeders2025AMPPS,Hambleton1991Book`.
2. **Mean-field VI is known-biased for IRT.** Factorised posteriors underestimate variance and cannot represent the ability–difficulty correlation ridge {cite}`Blei2017JASA,Turner2011Book`; different seeds can land on valid-but-incomparable modes.
3. **Scale indeterminacy.** IRT likelihoods are invariant to joint shifts/rescalings of $(\theta, \beta)$; without prior anchoring or reference items, every fit picks its own origin and scale {cite}`Bock1981Psychometrika,Embretson2000Book`.
4. **Binarising continuous responses is a known statistical error** {cite}`Liddell2018JESP`. $\beta^3$-IRT {cite}`Chen2019AISTATS` handles $(0, 1)$ natively but is thinly adopted (no maintained Python package at the level of `mirt` / `py-irt`).
5. **Uncertainty is under- *and* mis-reported.** Most IRT-for-ML papers publish point estimates with seed spread, not posterior or bootstrap intervals {cite}`Rodriguez2021ACL`. Recent critique {cite}`Madaan2025arXiv` shows compressed IRT benchmarks actively overstate reliability.
6. **The 2024–2026 amortised / neural IRT wave assumes large, diverse subject pools** (often 100+ subjects) to train the item-parameter encoder {cite}`Polo2024ICML,Kipnis2024arXiv`. Small-$S$ regimes fall outside its operating range.

## Conclusions

:::{important}
- Averaging fails structurally at both subject- and item-ranking; not a tuning issue.
- Latent-variable models (IRT, BT, graph/rank-aggregation) have been the right frame since Thurstone (1927).
- The live question is *which* latent model + *which* inference method fit a given regime.
- Three axes pick the method: response type (binary/pairwise/ranked/continuous), subject/item ratio, paired vs per-item evaluation.
:::
