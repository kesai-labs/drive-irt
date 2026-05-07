# Extension: Multi-Dimensional Skills

```{include} ../_includes/abstracts/11_multidimensional_skills.md
:parser: myst_parser.sphinx_
```

## Overview

Every model up to this point compresses driving policy ability into a single scalar $\theta_s \in \mathbb{R}$. Driving is multi-skill in the obvious way: lane-keeping, intersection negotiation, cut-in handling, low-speed maneuvering, and lane-change live on largely independent axes, and a driving policy can be strong on one and weak on another. The Bench2Drive closed-loop benchmark already runs on this premise, scoring driving policies separately across 44 interactive scenario categories and compress the numbers into 5 different driving skills {cite}`Jia2024Bench2Drive`, though the categorization requires manual annotation.

Multidimensional IRT (MIRT) {cite}`Reckase2009Book` addresses this by lifting the latents from scalars to vectors. Two questions follow: how to model $D > 1$ skills, and given vector abilities, how to produce a leaderboard at all. There is no canonical total order on $\mathbb{R}^D$, so the second question is not just a presentation choice.

## Compensatory MIRT

```{margin}
**Two parameterisations.** Compensatory MIRT is written either with a vector difficulty as above, or with a scalar intercept: $\sigma(\vec\alpha_n^\top \vec\theta_s - b_n)$, equivalent to Reckase's $\sigma(\vec\alpha_n^\top \vec\theta_s + d_n)$ {cite}`Reckase2009Book`. The two are equivalent up to $b_n = \vec\alpha_n^\top \vec\beta_n$: only this scalar projection enters the likelihood, so a free $\vec\beta_n$ has $D-1$ unidentified directions per item. We keep the vector form for notational symmetry with $\vec\theta_s$ and more ease in development; the scalar-intercept form is the identified version and is more common.
```

The smallest change is to let $\theta_s$ become $\vec\theta_s \in \mathbb{R}^D$, the per-item discrimination $\alpha_n$ become a non-negative vector $\vec\alpha_n \in \mathbb{R}^D_+$, and the per-item difficulty $\beta_n$ become a vector $\vec\beta_n \in \mathbb{R}^D$. The 2PL link generalises to

$$P(X_{s,n} = 1 \mid \vec\theta_s, \vec\beta_n, \vec\alpha_n) = \sigma\!\bigl(\vec\alpha_n^\top (\vec\theta_s - \vec\beta_n)\bigr).$$

Strength on one skill compensates for weakness on another. A driving policy with high lane-keeping ability and low intersection ability still gets credit on an intersection route through whatever lane-keeping component the route exercises. The Beta-IRT and $\beta^3$-IRT generalisations follow the same pattern.

## Non-Compensatory MIRT

Compensatory MIRT lets a high score on one axis make up for a low score on another. For safety-critical driving that does not match reality: a driving policy that is perfect at lane-keeping but cannot navigate intersections will still crash at every intersection no matter how good the lane-keeping is. The relevant logical operation between skills is closer to AND than to a weighted sum.

Non-compensatory MIRT enforces the AND geometry by multiplying per-skill pass probabilities {cite}`Bolt2003APM,Reckase2009Book`:

$$P(X_{s,n} = 1 \mid \vec\theta_s, \vec\beta_n, \vec\alpha_n) = \prod_{d=1}^D \sigma\!\bigl(\alpha_{n,d}(\theta_{s,d} - \beta_{n,d})\bigr).$$

Each route now carries a per-skill difficulty $\beta_{n,d}$, and the route is passed only when every required skill clears its own threshold. Unlike the compensatory form, every component of $\vec\beta_n$ enters the likelihood independently and is identified separately, so all $D$ thresholds per route must be estimated, which is harder when the per-route subject count is small.

## How Many Skills?

Both compensatory and non-compensatory MIRT need a choice of $D$ before anything else, and both ends of the range hurt: an under-specified $D$ collapses the precision of $\hat\theta_s$, an over-specified $D$ adds rotation symmetries that no naming convention can easily resolve. Three diagnostics:

| Method | Reads as |
| --- | --- |
| Eigenvalues of the residual correlation matrix after a unidimensional fit | A second eigenvalue noticeably above the noise floor signals a missed second skill |
| Parallel analysis on $X$ {cite}`Horn1965Psychometrika` | Keep $D$ such that the empirical eigenvalues exceed those of permuted-column data |
| Cross-validated log-likelihood across $D = 1, 2, \ldots$ | Predictive criterion when interpretability of axes is secondary |

## Ranking Vector Abilities

With $\vec\theta_s \in \mathbb{R}^D$, no total order is canonical. The leaderboard has to declare what it means by "better", and that declaration is part of the metric. Five options the leaderboard can pick from:

**Per-skill leaderboards.** Publish $D$ separate rankings, one per axis. Most transparent: a driving policy that wins on intersections but loses on highways shows up where it should on each list. The cost is no headline number.

**Pareto dominance.** $\vec\theta_s$ Pareto-dominates $\vec\theta_{s'}$ iff $\theta_{s,d} \geq \theta_{s',d}$ for all $d$ and strictly for at least one. The undominated set is the Pareto front. This is the honest summary when no scalarisation is available, but it leaves many driving policies pairwise incomparable. NSGA-II-style non-dominated sorting {cite}`Deb2002NSGA` recovers a total preorder by peeling Pareto fronts in succession: front 1 is the global undominated set, front 2 is the undominated set after removing front 1, and so on.

**Linear scalarisation.** Pick weights $\vec w \in \Delta^{D-1}$ and rank by $\vec w^\top \vec\theta_s$. Reduces vectors to scalars, but the choice of $\vec w$ is editorial and not data-driven. Different stakeholders justify different $\vec w$ (a city pilot weighs intersections more than a highway autopilot does), so any single linearly-scalarised leaderboard is one of many. Publishing $\vec w$ alongside the ranking is essential. Hiding it inside a black-box aggregator imports the loss-dependence ambiguity flagged by Lin, Louis, Paddock, and Ridgeway {cite}`LinLouis2006BA` into a setting where it is harder to spot.

**Lexicographic order.** Rank by $\theta_{s,1}$, break ties by $\theta_{s,2}$, and so on. Useful when one skill is a hard prerequisite (a driving policy that fails safety is not a valid candidate regardless of comfort). Equivalent to a near-degenerate $\vec w$ with mass concentrated on the top axis and infinitesimal mass on the rest.

**Posterior probabilistic dominance.** Use the joint posterior $p(\vec\theta_s, \vec\theta_{s'} \mid X)$ and report $\Pr(\vec\theta_s \succeq \vec\theta_{s'})$ over Pareto draws, computed as the fraction of joint posterior samples in which $s$ dominates $s'$ {cite}`RojasGonzalez2021TELO`. The leaderboard declares a tie when no candidate dominates with high posterior mass, which is the same disjoint-interval logic that produces ties under a scalar ability, applied to a partial order.

## Interpretability and the Q-Matrix

```{margin}
**Why a rotation matters.** Without constraints, $\vec\theta_s$ and $\vec\alpha_n$ can be replaced by $R \vec\theta_s$ and $R^{-\top}\vec\alpha_n$ for any invertible $D \times D$ matrix $R$ and the likelihood is unchanged. The model is rotation-invariant, only the constraints make the axes named.
```

Three of the five strategies above (per-skill leaderboards, linear scalarisation, lexicographic order) presume that "axis 1 is intersection skill, axis 2 is highway skill" is a meaningful statement. By default it is not: stacking the per-item discrimination vectors $\vec\alpha_n$ across all $N$ items gives an $N \times D$ matrix (the *loading matrix* in factor-analysis language) that fits the data equally well under any invertible rotation, so the unconstrained axes are statistical artefacts until something pins them. Two standard fixes:

**Confirmatory MIRT.** A binary $Q \in \{0, 1\}^{N \times D}$ matrix encodes which skills each route exercises, set by domain knowledge: $Q_{n,d} = 1$ if route $n$ requires skill $d$. The corresponding $\alpha_{n,d}$ is forced to zero whenever $Q_{n,d} = 0$. The construction goes back to Tatsuoka's rule-space framework {cite}`Tatsuoka1983JEM`. Sufficient sparsity in $Q$ pins the rotation, and each surviving axis means what its column of $Q$ says it means.

**Exploratory MIRT.** Leave the discriminations free, then resolve the rotation post-hoc (varimax, promax) or impose a sparsity prior on $\vec\alpha_n$. The labels come from a separate inspection step, with no guarantee that an "intersection" cluster of items will appear.

Confirmatory MIRT is the more useful default for a driving leaderboard. NavHard route metadata already labels intersection / highway / parking / cut-in / lane-change scenarios, so $Q$ is essentially a one-hot or few-hot encoding of scenario type, and "the intersection axis" is genuinely the intersection axis. Pareto dominance and posterior probabilistic dominance never name an axis, so they survive without $Q$; every leaderboard that does name a skill needs it.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
