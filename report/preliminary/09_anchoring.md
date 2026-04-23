# Anchoring

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Overview

The IRT scale has no absolute meaning. A 1PL model identifies $\theta$ and $\beta$ only up to a shared additive constant: $(\theta_s + c,\; \beta_n + c)$ achieves the same likelihood as $(\theta_s, \beta_n)$ for every $c \in \mathbb{R}$. The prior pins a location, but that location is fit-specific. Two seeds under the same prior can converge to different mean levels, depending on how the data interacts with the prior's soft pull.

**Anchoring** (also called *linking* or *equating*) is the process of placing estimates from separate fits onto a common reference scale so that they can be compared or aggregated. Without it, a cross-seed mean is a mixture of parameters on different scales, and a temporal comparison conflates planner improvement with scale drift.

Three situations require anchoring in this pipeline:

| Situation | What varies across fits | Required before |
| --- | --- | --- |
| Seed ensembling | Training seed (init, SGD trajectory) | Cross-seed mean or spread report |
| Temporal updates | New planners join or routes change | Comparing old vs. new ability scores |
| Cross-pool comparisons | Different planner subsets on different route subsets | Any head-to-head claim across groups |

## The identification problem in detail

The 1PL log-likelihood $\sum_{s,n} \log \sigma(\theta_s - \beta_n)$ is unchanged when every $\theta_s \to \theta_s + c$ and every $\beta_n \to \beta_n + c$. The prior breaks this invariance softly: a $\mathcal{N}(0, 1)$ prior on $\theta$ penalises large mean deviations from zero but does not pin the mean exactly. With a hierarchical prior the mean hyperparameter $\mu_\theta$ is inferred from the data, which tethers the scale to the planner pool at the time of fitting. Two fits on pools of different quality will have different $\hat\mu_\theta$ even with the same prior: their scales are not aligned.

## Linking methods

### Mean-mean (MM)

Given a reference fit $A$ and a fit $B$ to be linked, with a common set of $K$ items or persons:

$$\Delta = \bar\theta^A_{\text{common}} - \bar\theta^B_{\text{common}}.$$

Shift every parameter in $B$ by $\Delta$:

$$\theta^{\text{linked}}_s = \hat\theta^B_s + \Delta, \qquad \beta^{\text{linked}}_n = \hat\beta^B_n + \Delta.$$

Assumes the within-fit spread of the common-set parameters is the same across fits, a safe assumption when the common set is large and the fitter is the same. The standard linking recipe for seed ensembling on 1PL, where all persons are common and the prior constrains the spread.

| Piece | MM |
| --- | --- |
| Inputs | Mean of common items or persons under each fit |
| Degrees of freedom | 1 (location only) |
| Breaks when | Spread differs substantially across fits |
| Cost | One mean per fit |

### Mean-sigma (MS)

Equate both location and scale. Compute the mean $\mu$ and standard deviation $\sigma$ of the common-set parameters under each fit, then apply the affine transform

$$A = \frac{\sigma^A_{\text{common}}}{\sigma^B_{\text{common}}}, \qquad B = \mu^A_{\text{common}} - A \cdot \mu^B_{\text{common}},$$

$$\theta^{\text{linked}}_s = A \cdot \hat\theta^B_s + B.$$

Apply the same $A, B$ to item parameters $\hat\beta^B_n$. Use MS over MM when the spread of the common-set parameters noticeably differs between fits, for example when comparing fits on planner pools of very different quality, or when the number of items differs between forms.

| Piece | MS |
| --- | --- |
| Inputs | Mean and SD of common items or persons under each fit |
| Degrees of freedom | 2 (location and scale) |
| Breaks when | Item discriminations $\alpha$ vary substantially across fits |
| Cost | One mean and one SD per fit |

### Concurrent calibration

Fit all groups or time points simultaneously in one model. Common items are constrained to have identical parameters across groups; the group-specific parameters are identified relative to those shared anchors. The shared item parameters pin the scale, so separate anchoring transforms are unnecessary.

This is the gold standard for accuracy. The cost is a joint model over more data, which scales with the total number of subjects and items across all groups. It is the natural choice when time-series snapshots are small enough to fit jointly and the number of common items is well above ten {cite}`KolenBrennan2014Book`.

| Piece | Concurrent calibration |
| --- | --- |
| Inputs | Full data across all groups; common-item indicator |
| Degrees of freedom | None (shared params are equality-constrained) |
| Breaks when | Common items exhibit DIF (difficulty changes across groups or time) |
| Cost | One joint fit over all data |

## Linking procedure for seed ensembling

When linking across seeds on the same full dataset, every person and item is common. For 1PL, MM is the natural choice: compute the per-seed mean-ability shift and subtract it.

**Algorithm (1PL seed linking).** Let $b = 1, \dots, N_{\text{seed}}$.

1. Choose a reference seed $r$ (or use the global mean $\bar\theta_s = \frac{1}{N_{\text{seed}}} \sum_b \hat\theta^{(b)}_s$ as a floating reference).
2. For each seed $b$: $\Delta^{(b)} = \bar\theta^{(r)} - \bar\theta^{(b)}$, where $\bar\theta^{(b)} = \frac{1}{S}\sum_s \hat\theta^{(b)}_s$.
3. Apply: $\hat\theta^{(b),\text{linked}}_s = \hat\theta^{(b)}_s + \Delta^{(b)}$, $\hat\beta^{(b),\text{linked}}_n = \hat\beta^{(b)}_n + \Delta^{(b)}$.

## Linking designs for temporal comparisons

When a new wave of planners is added or routes are replaced, old and new fits must be put on the same scale before comparing scores. Two standard designs {cite}`KolenBrennan2014Book,LoydHoover1980JEM`:

**Common-item design.** A subset of routes is held fixed across waves. Their fitted $\hat\beta_n$ values serve as the common set for MS or MM linking. Requires that item parameters are stable over time, a substantive assumption if the simulator or scenario generator changes between waves.

**Common-person design.** A reference set of planners is re-evaluated in every wave. Their fitted $\hat\theta_s$ values serve as the common set. Appropriate when routes change but the reference planners are stable (deterministic, fully re-runnable).

The two designs are dual. Common-item linking is natural for leaderboards where routes are fixed and planners rotate; common-person linking is natural for benchmarks where a reference pool of well-characterised planners anchors the scale and routes are rotated freely.

## Common mistakes

**1. Comparing raw estimates across fits without linking.**

Two seeds that agree strongly in rank correlation can still show spurious mean-level differences when their location anchors differ. The cross-seed mean and spread are meaningless as calibrated numbers without a linking step: they describe an arbitrary mixture of shifted scales.

**2. Anchoring on too few common items or persons.**

Linking transforms estimated from a small common set are noisy; the noise propagates into every linked estimate. A common set of fewer than ten items gives unreliable MS or MM transforms. Concurrent calibration is preferable whenever the common set is small, because it pools all data to estimate the shared parameters {cite}`KolenBrennan2014Book`.

**3. Using MM when spreads differ across fits.**

If one fit has a more concentrated parameter distribution than another (for example, because one planner pool has narrower ability variance), MM will under-compress the linked scale, biasing pairwise comparisons near the extremes. Use MS or concurrent calibration in that case.

**4. Treating the linked scale as absolute.**

After linking, $\hat\theta_s = 1$ means "one unit above the reference group's mean item difficulty", not "84th-percentile planner in any pool". A planner's linked score shifts when a stronger reference group is used. Communicating scores as "ability relative to [pool, date]" rather than as raw numbers reduces the risk of misinterpretation when the leaderboard grows.

**5. Ignoring item drift in temporal linking.**

Common-item linking assumes item parameters are stable across waves. If the simulator, traffic model, or scenario generator changes, item difficulties change even for nominally identical routes. Anchoring in that case conflates planner-ability change with route-difficulty change. A diagnostic: fit the common items separately in each wave and test whether $\hat\beta_n^{\text{wave-1}} \approx \hat\beta_n^{\text{wave-2}}$ (equivalently, check for DIF using the methods in [unsupervised verification](08_unsupervised_verification.md)). If item parameters move, do not use those items as anchors.

## Summary

| Step | When needed | Method |
| --- | --- | --- |
| Seed linking | Seed ensembling | MM on all persons (all common); use MS if spread differs |
| Temporal linking | New planners or routes between waves | Common-item (MS or concurrent) or common-person (MS) design |
| Cross-pool linking | Different planner groups on different route subsets | Common-item design; prefer concurrent calibration |

The most common failure is skipping anchoring entirely when aggregating across seeds or waves, producing estimates that look plausible but are systematically wrong.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
