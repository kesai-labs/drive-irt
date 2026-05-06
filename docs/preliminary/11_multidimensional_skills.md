# Extension: Multi-Dimensional Skills

```{include} ../_includes/abstracts/11_multidimensional_skills.md
:parser: myst_parser.sphinx_
```

## Overview

Every model up to this point compresses planner ability into a single scalar $\theta_s \in \mathbb{R}$. Driving is multi-skill in the obvious way: lane-keeping, intersection negotiation, cut-in handling, low-speed maneuvering, and lane-change live on largely independent axes, and a planner can be strong on one and weak on another. The Bench2Drive closed-loop benchmark already runs on this premise, scoring planners separately across 44 interactive scenario categories instead of collapsing them into a single number {cite}`Jia2024Bench2Drive`. Crișan, Tendeiro, and Meijer {cite}`Crisan2017APM` document the practical consequence of forcing such data through a unidimensional model: point estimates of $\theta_s$ stay roughly unbiased, but their precision quietly collapses, and the standard remedy of dropping misfitting items often makes things worse rather than better. The "everything looks fine" symptom is not evidence that the unidimensionality assumption holds.

Multidimensional IRT (MIRT) {cite}`Reckase2009Book` addresses this by lifting the ability and discrimination to vectors. Two questions follow: how to model $D > 1$ skills, and given vector abilities, how to produce a leaderboard at all. There is no canonical total order on $\mathbb{R}^D$, so the second question is not just a presentation choice.

## Compensatory MIRT

The smallest change is to let $\theta_s$ become $\vec\theta_s \in \mathbb{R}^D$ and the per-item discrimination $\alpha_n$ become a non-negative vector $\vec\alpha_n \in \mathbb{R}^D_+$. The 2PL link generalises to

$$P(X_{s,n} = 1 \mid \vec\theta_s, \beta_n, \vec\alpha_n) = \sigma\!\bigl(\vec\alpha_n^\top \vec\theta_s - \beta_n\bigr).$$

Strength on one skill compensates for weakness on another. A planner with high lane-keeping ability and low intersection ability still gets credit on an intersection route through whatever lane-keeping component the route exercises. The Beta-IRT and $\beta^3$-IRT generalisations follow the same pattern: replace the scalar inner product $\theta_s - \beta_n$ with $\vec\alpha_n^\top \vec\theta_s - \beta_n$ inside the same likelihood shell.

This is what tinyBenchmarks {cite}`Polo2024ICML` already runs at LLM scale: the per-item discrimination $\vec\alpha_i$ and per-model ability $\vec\theta_j$ are fit as multidim vectors before any anchor selection step. The fitting machinery is the same SVI used for the scalar case, with $D$ times more parameters per row and per column.

## Non-Compensatory MIRT

```{margin}
**Names.** "Non-compensatory", "partially compensatory", and "conjunctive" MIRT all refer to the multiplicative form below. Reckase favours "partially compensatory"; Bolt and Lall {cite}`Bolt2003APM` and the cognitive-diagnosis literature use "non-compensatory". They are the same model.
```

Compensatory MIRT lets a high score on one axis make up for a low score on another. For safety-critical driving that does not match reality: a planner that is perfect at lane-keeping but cannot navigate intersections will still crash at every intersection no matter how good the lane-keeping is. The relevant logical operation between skills is closer to AND than to a weighted sum.

Non-compensatory MIRT enforces the AND geometry by multiplying per-skill pass probabilities {cite}`Bolt2003APM,Reckase2009Book`:

$$P(X_{s,n} = 1 \mid \vec\theta_s, \vec\beta_n, \vec\alpha_n) = \prod_{d=1}^D \sigma\!\bigl(\alpha_{n,d}(\theta_{s,d} - \beta_{n,d})\bigr).$$

Each route now carries a per-skill difficulty $\beta_{n,d}$, and the route is passed only when every required skill clears its own threshold. The cost is a per-route, per-skill difficulty vector instead of a single $\beta_n$, which is harder to identify when the per-route subject count is small.

| Variant | Link | Geometry | Use when |
| --- | --- | --- | --- |
| Compensatory | $\sigma(\vec\alpha_n^\top \vec\theta_s - \beta_n)$ | Weighted sum across skills | Skills trade off and average performance is the right summary of a route |
| Non-compensatory | $\prod_d \sigma(\alpha_{n,d}(\theta_{s,d} - \beta_{n,d}))$ | AND across skills | A weakest-link skill determines the outcome (safety-critical) |

## Q-Matrix and Identifiability

```{margin}
**Why a rotation matters.** Without constraints, $\vec\theta_s$ and $\vec\alpha_n$ can be replaced by $R \vec\theta_s$ and $R^{-\top}\vec\alpha_n$ for any invertible $D \times D$ matrix $R$ and the likelihood is unchanged. The likelihood has no preferred basis, so the loadings are only as named as the constraints make them.
```

MIRT loadings are identified only up to an invertible $D \times D$ rotation. Two standard fixes:

**Confirmatory MIRT.** A binary $Q \in \{0, 1\}^{N \times D}$ matrix encodes which skills each route exercises, set by domain knowledge: $Q_{n,d} = 1$ if route $n$ requires skill $d$. The corresponding $\alpha_{n,d}$ is forced to zero whenever $Q_{n,d} = 0$. The construction goes back to Tatsuoka's rule-space framework {cite}`Tatsuoka1983JEM`. Sufficient sparsity in $Q$ pins the rotation, and the surviving axes mean what they say.

**Exploratory MIRT.** Free loadings, then resolve the rotation post-hoc (varimax, promax) or impose a sparsity prior on $\vec\alpha_n$. The resulting axes are statistical artefacts until a labeling step assigns interpretation.

Confirmatory MIRT is the more useful default for a driving leaderboard. NavHard route metadata already labels intersection / highway / parking / cut-in / lane-change scenarios, so $Q$ is essentially a one-hot or few-hot encoding of scenario type, and "the intersection axis" is genuinely the intersection axis.

## How Many Skills?

Picking $D$ matters because both too-small and too-large $D$ degrade the fit (an under-specified $D$ collapses the precision of $\hat\theta_s$, an over-specified $D$ adds rotation symmetries that are hard to break with a sparse $Q$). Three diagnostics:

| Method | Reads as |
| --- | --- |
| Eigenvalues of the residual correlation matrix after a unidimensional fit | A second eigenvalue noticeably above the noise floor signals a missed second skill |
| Parallel analysis on $X$ {cite}`Horn1965Psychometrika` | Keep $D$ such that the empirical eigenvalues exceed those of permuted-column data |
| Cross-validated log-likelihood across $D = 1, 2, \ldots$ | Predictive criterion when interpretability of axes is secondary |

## Ranking Vector Abilities

With $\vec\theta_s \in \mathbb{R}^D$, no total order is canonical. The leaderboard has to declare what it means by "better", and that declaration is part of the metric. Five options the leaderboard can pick from:

**Per-skill leaderboards.** Publish $D$ separate rankings, one per axis. Most transparent: a planner that wins on intersections but loses on highways shows up where it should on each list. The cost is no headline number.

**Pareto dominance.** $\vec\theta_s$ Pareto-dominates $\vec\theta_{s'}$ iff $\theta_{s,d} \geq \theta_{s',d}$ for all $d$ and strictly for at least one. The undominated set is the Pareto front. This is the honest summary when no scalarisation is available, but it leaves many planners pairwise incomparable. NSGA-II-style non-dominated sorting {cite}`Deb2002NSGA` recovers a total preorder by peeling Pareto fronts in succession: front 1 is the global undominated set, front 2 is the undominated set after removing front 1, and so on.

**Linear scalarisation.** Pick weights $\vec w \in \Delta^{D-1}$ and rank by $\vec w^\top \vec\theta_s$. Reduces vectors to scalars, but the choice of $\vec w$ is editorial and not data-driven. Different stakeholders justify different $\vec w$ (a city pilot weighs intersections more than a highway autopilot does), so any single linearly-scalarised leaderboard is one of many. Publishing $\vec w$ alongside the ranking is essential. Hiding it inside a black-box aggregator imports the loss-dependence ambiguity flagged by Lin, Louis, Paddock, and Ridgeway {cite}`LinLouis2006BA` into a setting where it is harder to spot.

**Lexicographic order.** Rank by $\theta_{s,1}$, break ties by $\theta_{s,2}$, and so on. Useful when one skill is a hard prerequisite (a planner that fails safety is not a valid candidate regardless of comfort). Equivalent to a near-degenerate $\vec w$ with mass concentrated on the top axis and infinitesimal mass on the rest.

**Posterior probabilistic dominance.** Use the joint posterior $p(\vec\theta_s, \vec\theta_{s'} \mid X)$ and report $\Pr(\vec\theta_s \succeq \vec\theta_{s'})$ over Pareto draws, computed as the fraction of joint posterior samples in which $s$ dominates $s'$ {cite}`RojasGonzalez2021TELO`. The leaderboard declares a tie when no candidate dominates with high posterior mass, which is the same disjoint-interval logic that produces ties under a scalar ability, applied to a partial order.

## Conclusions

- Reach for MIRT when residual correlation eigenvalues, parallel analysis, or domain knowledge points to multiple skills. Crișan, Tendeiro, and Meijer {cite}`Crisan2017APM` show that the unidimensional fit looks fine on point estimates while precision quietly collapses, so "the diagnostics passed" is not evidence that one skill is enough.
- Compensatory MIRT (vector $\vec\alpha_n$, vector $\vec\theta_s$) is the smallest change to 2PL and reuses the existing SVI machinery. Non-compensatory MIRT matches the AND geometry of safety-critical driving better but multiplies the per-route parameter count and is harder to identify at NavHard scale. Default to compensatory and only switch to non-compensatory when residual analysis on the compensatory fit shows the AND structure leaking through.
- Use a confirmatory $Q$-matrix built from route metadata (one-hot or few-hot scenario tags). It pins the rotation symmetry, keeps axes interpretable, and lets domain experts read the per-skill leaderboards directly.
- Per-skill leaderboards are the default presentation. They cost a single headline number but report the underlying structure honestly.
- For a single ranked list, publish the scalarisation weights $\vec w$ alongside it. Hidden weights are not neutral: they encode editorial choices that the loss-dependence result of Lin, Louis, Paddock, and Ridgeway already names as ambiguous.
- Pareto-front summaries fed by the joint posterior extend the disjoint-interval tie rule from a total order to a partial one. The front collapses to a single planner only when the posterior strongly identifies a dominant point.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
