# 2. Ranking: Literature Research

## Overview

**Ranking** asks two linked questions: given many **subjects** (models, planners, submissions) evaluated on many **items** (routes, scenes, test instances), how do we reliably order

- the **subjects** by ability, and
- the **items** by difficulty (which items discriminate? which are trivial or noisy?).

A leaderboard that averages per-item scores answers *neither* question well: it conflates ability with item mix, and produces no item-level signal at all. The literature has spent nearly a century building better machinery.

## Problems with average-score leaderboards

1. **Items are treated as equally informative.** Averaging assigns equal weight to every item regardless of difficulty or discrimination. Psychometrics has known since Thorndike that test scores should be weighted by information content; this is the entire motivation for IRT-based test scoring [^embretson2000][^hambleton1991].
2. **Ranking is sensitive to item-set composition.** Because the mean is a linear operator over items, adding easy items shifts all subjects up and hard items shifts all down without changing *relative* information meaningfully: leaderboards become a function of curation choices rather than ability [^martinezplumed2019].
3. **Saturation collapses discrimination.** As top subjects approach the ceiling, the ranking is decided by a handful of near-ceiling items, making the order fragile and high-variance. This is documented across LLM benchmarks [^helm2022][^bigbench2023] and is precisely the Fisher-information argument IRT operationalises.
4. **Variance / reliability is invisible.** Two subjects with the same mean can have very different per-item profiles; averaging discards the consistency information that a deployment decision actually cares about [^embretson2000].
5. **Outliers dominate.** A single catastrophic or anomalous item contributes linearly to the mean, which is a well-known robustness failure of the arithmetic mean versus rank-based or trimmed statistics [^huber2009].
6. **Gameability.** When item weights are uniform and known, any subject can optimise the cheapest-to-improve items: a standard Goodhart effect on aggregate metrics [^manheim2019], and a documented failure mode for public benchmarks.

Every one of these failures is a direct consequence of *treating items as independent and equally weighted*. IRT and paired-comparison both relax that assumption, in different ways.

## A short history

| Year | Milestone | Contribution |
|---|---|---|
| 1927 | Thurstone, *Law of Comparative Judgment* [^thurstone1927] | Latent-variable paired comparison, ancestor of BT *and* IRT |
| 1952 | Bradley & Terry [^bt1952] | Logistic paired-comparison, closed-form MLE |
| 1959–75 | Luce / Plackett [^luce1959][^plackett1975] | Rank-order (top-k) extensions |
| 1960 | Rasch [^rasch1960] | 1PL IRT: first joint subject/item latent model |
| 1968 | Birnbaum [^birnbaum1968] | 2PL/3PL: discrimination + guessing parameters |
| 1971 | Mokken [^mokken1971] | Non-parametric IRT (ordinal, no logistic assumption) |
| 1978 | Elo [^elo1978] | Online paired update, backbone of chess/sports |
| 1989 | Linacre, MFRM [^linacre1989] | Many-Facet Rasch (raters, tasks, conditions) |
| 1999 | Glickman, Glicko [^glicko1999] | Bayesian Elo with rating deviation |
| 2007 | Herbrich et al., TrueSkill [^trueskill2007] | Gaussian factor-graph ranking, teams + uncertainty |
| 2019–26 | LLM-wave revival [^pyirt2019][^rodriguez2021][^polo2024][^kipnis2024] | IRT re-discovered for benchmark compression |

The through-line: every major ranking framework descends from Thurstone's insight that *observed comparisons* arise from *latent traits plus noise*. What changes is the noise model (Gaussian → logistic → beta), the parameterisation (fixed → random-effects → neural), and the inference machinery (MLE → EM → MCMC → VI → amortised).

## Methods landscape

| Family | Principle (one line) | Representative work |
|---|---|---|
| **Thurstonian / paired comparison** | Latent ability difference + Gaussian/logistic noise → win probability | Thurstone [^thurstone1927], Bradley–Terry [^bt1952] |
| **Online rating** | Sequential update of ability from match outcomes | Elo [^elo1978], Glicko [^glicko1999], TrueSkill [^trueskill2007] |
| **Rank-order** | Top-k choice probability from latent scores | Plackett–Luce [^luce1959][^plackett1975] |
| **Classical IRT (1/2/3/4PL)** | Joint logistic model of ability × difficulty (± discrimination, guessing) | Rasch [^rasch1960], Birnbaum [^birnbaum1968], Embretson & Reise [^embretson2000] |
| **Many-Facet Rasch** | Add rater/condition facets to IRT | Linacre [^linacre1989] |
| **Multidimensional IRT (MIRT)** | Ability is a vector; items load on subsets | Reckase [^reckase2009] |
| **Cognitive Diagnostic Models** | Discrete latent skills instead of continuous ability | DINA [^dina2001], G-DINA [^gdina2011] |
| **Non-parametric IRT** | Monotone item response without logistic form | Mokken [^mokken1971] |
| **Continuous-response IRT** | Beta / Gaussian likelihood for scores in (0, 1) | $\beta^3$-IRT [^b3irt2019] |
| **Explanatory IRT / GLMM** | IRT as a generalised linear mixed model | De Boeck & Wilson [^deboeck2004] |
| **Rank aggregation / social choice** | Combine orderings without a latent model | Kemeny–Young [^kemeny1959], Dwork et al. [^dwork2001] |
| **Spectral / graph ranking** | Stationary distribution of pairwise-win Markov chain; or Hodge decomposition | Rank Centrality [^rankcentrality2017], HodgeRank [^hodgerank2011] |
| **Tournament / sports ratings** | Solve linear system from win/loss matrix | Massey [^massey1997], Colley [^colley2002] |
| **Preference learning (ML)** | Learn a scoring function from pairwise/listwise labels | RankNet [^ranknet2005], ListNet [^listnet2007], GP preference [^gppref2005] |
| **Crowd paired comparison** | BT augmented with worker reliability | Crowd-BT [^crowdbt2013] |
| **Adaptive testing (CAT)** | IRT-driven item selection to minimise posterior variance | Weiss & Kingsbury [^cat1984] |
| **LLM benchmark curation** | IRT-based subset selection or arena-style BT | tinyBenchmarks [^polo2024], metabench [^kipnis2024], Chatbot Arena [^arena2024] |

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

Two axes dominate the choice: **response type** (binary / pairwise / ranked / continuous) and **subject-to-item ratio**. Sample-size thresholds above follow Schroeders & Gnambs [^schroeders2025] and classical psychometrics guidance [^hambleton1991]. Rank-aggregation and graph methods (Kemeny–Young, Rank Centrality, HodgeRank) are orthogonal fallbacks when the data is ordinal/partial and no parametric model is wanted.

## Futures

Active directions in 2024–2026:

- **Amortised / neural IRT.** Replace per-item MCMC with inference networks (PSN-IRT, ATLAS-style); scales to huge item banks but still assumes many subjects.
- **Continuous-response IRT.** $\beta^3$-IRT [^b3irt2019] and successors operationalise graded responses natively; well-suited to continuous-score benchmarks.
- **Active benchmark curation.** Coresets and IRT-guided item selection [^frick2024] shrink benchmarks while preserving ranking fidelity.
- **Pairwise/arena evaluation for LLMs.** Chatbot Arena [^arena2024], MT-Bench [^mtbench2023], AlpacaEval length-controlled [^alpaca2024]: BT-style, rapidly-scaling, with ongoing work on intransitivity and judge reliability.
- **Uncertainty-first IRT.** Full-Bayesian NUTS replacing VI, bootstrap subject/item CIs, posterior-predictive checks.
- **Small-subject psychometrics.** Recent simulation work [^schroeders2025] and Bayesian-prior hierarchical IRT are the natural fit for item-rich, subject-poor regimes.

## Implications

Regime: small subject pool, many items, continuous scores in $[0, 1]$; the left branch of the decision tree, opposite diagonal from the 2024–2026 LLM-eval wave. Paradigm (IRT) right; the off-the-shelf default (`py-irt` 2PL + mean-field SVI) is wrong for this regime [^schroeders2025][^blei2017].

Opening: classical IRT made honestly robust in the *item-rich, subject-poor, continuous-response* corner, untouched by the LLM-eval wave, directly relevant to driving benchmarks.

## Possible problems specific to IRT

Having settled on IRT as the paradigm, the landscape-level failure modes that the next chapter has to address:

1. **Low subject count is hostile to 2PL.** Simulation-based guidance puts stable 2PL estimation in the hundreds of subjects; 1PL/Rasch with Bayesian priors is the usable fallback at $S \sim 100$ [^schroeders2025][^hambleton1991].
2. **Mean-field VI is known-biased for IRT.** Factorised posteriors underestimate variance and cannot represent the ability–difficulty correlation ridge [^blei2017][^turner2011]; different seeds can land on valid-but-incomparable modes.
3. **Scale indeterminacy.** IRT likelihoods are invariant to joint shifts/rescalings of $(\theta, \beta)$; without prior anchoring or reference items, every fit picks its own origin and scale [^bock1981][^embretson2000].
4. **Binarising continuous responses is a known statistical error** [^liddell2018]. $\beta^3$-IRT [^b3irt2019] handles $(0, 1)$ natively but is thinly adopted (no maintained Python package at the level of `mirt` / `py-irt`).
5. **Uncertainty is under- *and* mis-reported.** Most IRT-for-ML papers publish point estimates with seed spread, not posterior or bootstrap intervals [^rodriguez2021]. Recent critique [^microbench2025] shows compressed IRT benchmarks actively overstate reliability.
6. **The 2024–2026 amortised / neural IRT wave assumes large, diverse subject pools** (often 100+ subjects) to train the item-parameter encoder [^polo2024][^kipnis2024]. Small-$S$ regimes fall outside its operating range.

## Conclusions

:::{important}
- Averaging fails structurally at both subject- and item-ranking; not a tuning issue.
- Latent-variable models (IRT, BT, graph/rank-aggregation) have been the right frame since Thurstone (1927).
- The live question is *which* latent model + *which* inference method fit a given regime.
- Three axes pick the method: response type (binary/pairwise/ranked/continuous), subject/item ratio, paired vs per-item evaluation.
:::

## References

[^thurstone1927]: Thurstone, L. L. (1927). A law of comparative judgment. *Psychological Review*, 34(4).
[^bt1952]: Bradley, R. A. & Terry, M. E. (1952). Rank analysis of incomplete block designs. *Biometrika*, 39(3/4).
[^luce1959]: Luce, R. D. (1959). *Individual Choice Behavior*. Wiley.
[^plackett1975]: Plackett, R. L. (1975). The analysis of permutations. *Applied Statistics*, 24(2).
[^rasch1960]: Rasch, G. (1960). *Probabilistic Models for Some Intelligence and Attainment Tests*. Danish Institute for Educational Research.
[^birnbaum1968]: Birnbaum, A. (1968). Some latent trait models. In Lord & Novick, *Statistical Theories of Mental Test Scores*. Addison-Wesley.
[^mokken1971]: Mokken, R. J. (1971). *A Theory and Procedure of Scale Analysis*. Mouton.
[^elo1978]: Elo, A. (1978). *The Rating of Chessplayers, Past and Present*. Arco.
[^linacre1989]: Linacre, J. M. (1989). *Many-Facet Rasch Measurement*. MESA Press.
[^glicko1999]: Glickman, M. E. (1999). Parameter estimation in large dynamic paired comparison experiments. *Applied Statistics*, 48(3).
[^trueskill2007]: Herbrich, R., Minka, T. & Graepel, T. (2007). TrueSkill: A Bayesian skill rating system. *NeurIPS*.
[^reckase2009]: Reckase, M. D. (2009). *Multidimensional Item Response Theory*. Springer.
[^dina2001]: Junker, B. W. & Sijtsma, K. (2001). Cognitive assessment models with few assumptions. *Applied Psychological Measurement*, 25.
[^gdina2011]: de la Torre, J. (2011). The generalized DINA model framework. *Psychometrika*, 76.
[^deboeck2004]: De Boeck, P. & Wilson, M. (2004). *Explanatory Item Response Models*. Springer.
[^embretson2000]: Embretson, S. E. & Reise, S. P. (2000). *Item Response Theory for Psychologists*. Erlbaum.
[^hambleton1991]: Hambleton, R. K., Swaminathan, H. & Rogers, H. J. (1991). *Fundamentals of Item Response Theory*. Sage.
[^bock1981]: Bock, R. D. & Aitkin, M. (1981). Marginal maximum likelihood estimation of item parameters. *Psychometrika*, 46.
[^kemeny1959]: Kemeny, J. G. (1959). Mathematics without numbers. *Daedalus*, 88.
[^dwork2001]: Dwork, C., Kumar, R., Naor, M. & Sivakumar, D. (2001). Rank aggregation methods for the Web. *WWW*.
[^rankcentrality2017]: Negahban, S., Oh, S. & Shah, D. (2017). Rank centrality: Ranking from pairwise comparisons. *Operations Research*, 65(1).
[^hodgerank2011]: Jiang, X., Lim, L.-H., Yao, Y. & Ye, Y. (2011). Statistical ranking and combinatorial Hodge theory. *Mathematical Programming*, 127.
[^massey1997]: Massey, K. (1997). Statistical models applied to the rating of sports teams. MS thesis, Bluefield College.
[^colley2002]: Colley, W. N. (2002). Colley's bias-free college football ranking method. Tech report.
[^ranknet2005]: Burges, C. et al. (2005). Learning to rank using gradient descent. *ICML*.
[^listnet2007]: Cao, Z. et al. (2007). Learning to rank: from pairwise approach to listwise approach. *ICML*.
[^gppref2005]: Chu, W. & Ghahramani, Z. (2005). Preference learning with Gaussian processes. *ICML*.
[^crowdbt2013]: Chen, X., Bennett, P. N., Collins-Thompson, K. & Horvitz, E. (2013). Pairwise ranking aggregated from crowd annotations. *WWW*.
[^cat1984]: Weiss, D. J. & Kingsbury, G. G. (1984). Application of computerized adaptive testing to educational problems. *Journal of Educational Measurement*, 21.
[^b3irt2019]: Chen, Y. et al. (2019). $\beta^3$-IRT: A new item response model and its applications. *AISTATS*.
[^pyirt2019]: Lalor, J. P., Wu, H. & Yu, H. (2019). Learning latent parameters without human response patterns. *EMNLP*.
[^rodriguez2021]: Rodriguez, P. et al. (2021). Evaluation examples are not equally informative. *ACL*.
[^martinezplumed2019]: Martínez-Plumed, F. et al. (2019). Item Response Theory in AI: Analysing machine learning classifiers at the instance level. *Artificial Intelligence*, 271.
[^polo2024]: Polo, F. M. et al. (2024). tinyBenchmarks: Evaluating LLMs with fewer examples. *ICML*.
[^kipnis2024]: Kipnis, A., Voudouris, K., Buchholz, L. & Biderman, S. (2024). metabench: A sparse benchmark of reasoning and knowledge in LLMs. *arXiv:2407.12844*.
[^arena2024]: Chiang, W.-L. et al. (2024). Chatbot Arena: An open platform for evaluating LLMs by human preference. *ICML*.
[^mtbench2023]: Zheng, L. et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS*.
[^alpaca2024]: Dubois, Y. et al. (2024). Length-controlled AlpacaEval. *arXiv:2404.04475*.
[^frick2024]: Frick, E. et al. (2024). Benchmark coresets via item response theory. *AISTATS*.
[^blei2017]: Blei, D. M., Kucukelbir, A. & McAuliffe, J. D. (2017). Variational inference: A review for statisticians. *JASA*, 112.
[^turner2011]: Turner, R. E. & Sahani, M. (2011). Two problems with variational expectation-maximisation for time-series models. In *Bayesian Time Series Models*. CUP.
[^liddell2018]: Liddell, T. M. & Kruschke, J. K. (2018). Analyzing ordinal data with metric models: What could possibly go wrong? *JESP*, 79.
[^huber2009]: Huber, P. J. & Ronchetti, E. M. (2009). *Robust Statistics* (2nd ed.). Wiley.
[^manheim2019]: Manheim, D. & Garrabrant, S. (2019). Categorizing variants of Goodhart's law. *arXiv:1803.04585*.
[^helm2022]: Liang, P. et al. (2022). Holistic evaluation of language models (HELM). *arXiv:2211.09110*.
[^bigbench2023]: Srivastava, A. et al. (2023). Beyond the imitation game (BIG-bench). *TMLR*.
[^schroeders2025]: Schroeders, U. & Gnambs, T. (2025). Sample size requirements for unidimensional IRT models. *AMPPS*.
[^microbench2025]: Madaan, L. et al. (2025). How Reliable is Language Model Micro-Benchmarking? *arXiv:2510.08730*.
