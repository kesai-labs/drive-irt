# 2. Ranking: Literature Research

## Overview

**Ranking** asks two linked questions: given many **subjects** (models, planners, submissions) evaluated on many **items** (routes, scenes, test instances), how do we reliably order

- the **subjects** by ability, and
- the **items** by difficulty (which items discriminate? which are trivial or noisy?).

A leaderboard that averages per-item scores answers *neither* question well: it conflates ability with item mix, and produces no item-level signal at all. The literature has spent nearly a century building better machinery.

## Problems with average-score leaderboards

1. **Items are treated as equally informative.** Averaging assigns equal weight to every item regardless of difficulty or discrimination. Psychometrics has known since Thorndike that test scores should be weighted by information content; this is the entire motivation for IRT-based test scoring {cite}`embretson2000,hambleton1991`.
2. **Ranking is sensitive to item-set composition.** Because the mean is a linear operator over items, adding easy items shifts all subjects up and hard items shifts all down without changing *relative* information meaningfully: leaderboards become a function of curation choices rather than ability {cite}`martinezplumed2019`.
3. **Saturation collapses discrimination.** As top subjects approach the ceiling, the ranking is decided by a handful of near-ceiling items, making the order fragile and high-variance. This is documented across LLM benchmarks {cite}`helm2022,bigbench2023` and is precisely the Fisher-information argument IRT operationalises.
4. **Variance / reliability is invisible.** Two subjects with the same mean can have very different per-item profiles; averaging discards the consistency information that a deployment decision actually cares about {cite}`embretson2000`.
5. **Outliers dominate.** A single catastrophic or anomalous item contributes linearly to the mean, which is a well-known robustness failure of the arithmetic mean versus rank-based or trimmed statistics {cite}`huber2009`.
6. **Gameability.** When item weights are uniform and known, any subject can optimise the cheapest-to-improve items: a standard Goodhart effect on aggregate metrics {cite}`manheim2019`, and a documented failure mode for public benchmarks.

Every one of these failures is a direct consequence of *treating items as independent and equally weighted*. IRT and paired-comparison both relax that assumption, in different ways.

## A short history

| Year | Milestone | Contribution |
|---|---|---|
| 1927 | Thurstone, *Law of Comparative Judgment* {cite}`thurstone1927` | Latent-variable paired comparison, ancestor of BT *and* IRT |
| 1952 | Bradley & Terry {cite}`bt1952` | Logistic paired-comparison, closed-form MLE |
| 1959–75 | Luce / Plackett {cite}`luce1959,plackett1975` | Rank-order (top-k) extensions |
| 1960 | Rasch {cite}`rasch1960` | 1PL IRT: first joint subject/item latent model |
| 1968 | Birnbaum {cite}`birnbaum1968` | 2PL/3PL: discrimination + guessing parameters |
| 1971 | Mokken {cite}`mokken1971` | Non-parametric IRT (ordinal, no logistic assumption) |
| 1978 | Elo {cite}`elo1978` | Online paired update, backbone of chess/sports |
| 1989 | Linacre, MFRM {cite}`linacre1989` | Many-Facet Rasch (raters, tasks, conditions) |
| 1999 | Glickman, Glicko {cite}`glicko1999` | Bayesian Elo with rating deviation |
| 2007 | Herbrich et al., TrueSkill {cite}`trueskill2007` | Gaussian factor-graph ranking, teams + uncertainty |
| 2019–26 | LLM-wave revival {cite}`pyirt2019,rodriguez2021,polo2024,kipnis2024` | IRT re-discovered for benchmark compression |

The through-line: every major ranking framework descends from Thurstone's insight that *observed comparisons* arise from *latent traits plus noise*. What changes is the noise model (Gaussian → logistic → beta), the parameterisation (fixed → random-effects → neural), and the inference machinery (MLE → EM → MCMC → VI → amortised).

## Methods landscape

| Family | Principle (one line) | Representative work |
|---|---|---|
| **Thurstonian / paired comparison** | Latent ability difference + Gaussian/logistic noise → win probability | Thurstone {cite}`thurstone1927`, Bradley–Terry {cite}`bt1952` |
| **Online rating** | Sequential update of ability from match outcomes | Elo {cite}`elo1978`, Glicko {cite}`glicko1999`, TrueSkill {cite}`trueskill2007` |
| **Rank-order** | Top-k choice probability from latent scores | Plackett–Luce {cite}`luce1959,plackett1975` |
| **Classical IRT (1/2/3/4PL)** | Joint logistic model of ability × difficulty (± discrimination, guessing) | Rasch {cite}`rasch1960`, Birnbaum {cite}`birnbaum1968`, Embretson & Reise {cite}`embretson2000` |
| **Many-Facet Rasch** | Add rater/condition facets to IRT | Linacre {cite}`linacre1989` |
| **Multidimensional IRT (MIRT)** | Ability is a vector; items load on subsets | Reckase {cite}`reckase2009` |
| **Cognitive Diagnostic Models** | Discrete latent skills instead of continuous ability | DINA {cite}`dina2001`, G-DINA {cite}`gdina2011` |
| **Non-parametric IRT** | Monotone item response without logistic form | Mokken {cite}`mokken1971` |
| **Continuous-response IRT** | Beta / Gaussian likelihood for scores in (0, 1) | $\beta^3$-IRT {cite}`b3irt2019` |
| **Explanatory IRT / GLMM** | IRT as a generalised linear mixed model | De Boeck & Wilson {cite}`deboeck2004` |
| **Rank aggregation / social choice** | Combine orderings without a latent model | Kemeny–Young {cite}`kemeny1959`, Dwork et al. {cite}`dwork2001` |
| **Spectral / graph ranking** | Stationary distribution of pairwise-win Markov chain; or Hodge decomposition | Rank Centrality {cite}`rankcentrality2017`, HodgeRank {cite}`hodgerank2011` |
| **Tournament / sports ratings** | Solve linear system from win/loss matrix | Massey {cite}`massey1997`, Colley {cite}`colley2002` |
| **Preference learning (ML)** | Learn a scoring function from pairwise/listwise labels | RankNet {cite}`ranknet2005`, ListNet {cite}`listnet2007`, GP preference {cite}`gppref2005` |
| **Crowd paired comparison** | BT augmented with worker reliability | Crowd-BT {cite}`crowdbt2013` |
| **Adaptive testing (CAT)** | IRT-driven item selection to minimise posterior variance | Weiss & Kingsbury {cite}`cat1984` |
| **LLM benchmark curation** | IRT-based subset selection or arena-style BT | tinyBenchmarks {cite}`polo2024`, metabench {cite}`kipnis2024`, Chatbot Arena {cite}`arena2024` |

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

Two axes dominate the choice: **response type** (binary / pairwise / ranked / continuous) and **subject-to-item ratio**. Sample-size thresholds above follow Schroeders & Gnambs {cite}`schroeders2025` and classical psychometrics guidance {cite}`hambleton1991`. Rank-aggregation and graph methods (Kemeny–Young, Rank Centrality, HodgeRank) are orthogonal fallbacks when the data is ordinal/partial and no parametric model is wanted.

## Implications

Regime: small subject pool, many items, continuous scores in $[0, 1]$; the left branch of the decision tree, opposite diagonal from the 2024–2026 LLM-eval wave. Paradigm (IRT) right; the off-the-shelf default (`py-irt` 2PL + mean-field SVI) is wrong for this regime {cite}`schroeders2025,blei2017`.

Opening: classical IRT made honestly robust in the *item-rich, subject-poor, continuous-response* corner, untouched by the LLM-eval wave, directly relevant to driving benchmarks.

## Possible problems specific to IRT

Having settled on IRT as the paradigm, the landscape-level failure modes that the next chapter has to address:

1. **Low subject count is hostile to 2PL.** Simulation-based guidance puts stable 2PL estimation in the hundreds of subjects; 1PL/Rasch with Bayesian priors is the usable fallback at $S \sim 100$ {cite}`schroeders2025,hambleton1991`.
2. **Mean-field VI is known-biased for IRT.** Factorised posteriors underestimate variance and cannot represent the ability–difficulty correlation ridge {cite}`blei2017,turner2011`; different seeds can land on valid-but-incomparable modes.
3. **Scale indeterminacy.** IRT likelihoods are invariant to joint shifts/rescalings of $(\theta, \beta)$; without prior anchoring or reference items, every fit picks its own origin and scale {cite}`bock1981,embretson2000`.
4. **Binarising continuous responses is a known statistical error** {cite}`liddell2018`. $\beta^3$-IRT {cite}`b3irt2019` handles $(0, 1)$ natively but is thinly adopted (no maintained Python package at the level of `mirt` / `py-irt`).
5. **Uncertainty is under- *and* mis-reported.** Most IRT-for-ML papers publish point estimates with seed spread, not posterior or bootstrap intervals {cite}`rodriguez2021`. Recent critique {cite}`microbench2025` shows compressed IRT benchmarks actively overstate reliability.
6. **The 2024–2026 amortised / neural IRT wave assumes large, diverse subject pools** (often 100+ subjects) to train the item-parameter encoder {cite}`polo2024,kipnis2024`. Small-$S$ regimes fall outside its operating range.

## Conclusions

:::{important}
- Averaging fails structurally at both subject- and item-ranking; not a tuning issue.
- Latent-variable models (IRT, BT, graph/rank-aggregation) have been the right frame since Thurstone (1927).
- The live question is *which* latent model + *which* inference method fit a given regime.
- Three axes pick the method: response type (binary/pairwise/ranked/continuous), subject/item ratio, paired vs per-item evaluation.
:::

## References

```{bibliography}
:filter: docname in docnames
```
