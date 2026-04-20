# 1. Motivation

## Table of contents

- [Background](#background)
- [Advantages of the new scheme](#advantages-of-the-new-scheme)
- [Disadvantages of the new scheme](#disadvantages-of-the-new-scheme)
- [Conclusion](#conclusion)

## Background

Most AV leaderboards rank drivers by **average Driving Score**. Each model runs every route, the per-route scores are averaged, and the mean defines the ranking. The computation is simple, but it reduces the evaluation to a single number.

Evaluation is also expensive. A single Bench2Drive {cite}`Jia2024NeurIPS` run budgets around 96 GPUs for two hours per submission (not every GPU is held for the full duration). Schemes that extract more signal from fewer routes reduce compute cost.

We propose to rank **drivers and scenarios jointly**. Route difficulty and driver ability are inferred from the same outcomes. Hard routes carry more evidence about ability than easy routes, and routes that do not separate drivers contribute little.

## Advantages of the new scheme

A joint fit changes what the ranking measures and what it reveals. The sections below list the gains over average DS, from core scoring behaviour to byproducts like per-route difficulty.

### Weights routes by information

Completing a route that 95% of submissions fail is stronger evidence of ability than completing one 95% succeed on. The average weights both equally.

### Robust to route-set composition

Under equal weighting, the average depends on the mix. Ten easy routes raise every score; ten hard routes compress them. A joint fit reweights by difficulty.

### Behaviour under model saturation

As top models approach 1.0, a small number of differentiating routes determine the order. A single route can decide the ranking.

### Surfaces consistency

A model scoring 0.8 on every route and a model alternating between 1.5 and 0.1 have the same mean but different reliability. The average does not distinguish them.

### Resists outliers

One failed route (e.g. a construction zone that no model handles) can dominate the average. One successful run on a hard route can raise a mediocre model. Adding routes reduces this effect, but simulation is expensive.

### Harder to overfit

If the route set is known, teams can tune on the easy routes, which weigh equally with the hard ones. A joint fit downweights the easy routes in the ranking.

### Reports uncertainty

The average carries no confidence interval. Two models separated by 0.01 DS may be within run-to-run noise.

### Stable across route-set revisions

When the benchmark is extended or pruned, the average DS changes scale. Prior scores no longer sit on the same axis, so longitudinal comparison requires re-running every baseline.

### Surfaces the hard scenarios

The joint fit produces a per-route difficulty ranking as a byproduct. The ranking supports scenario mining, data distillation, and training curricula. A high-information subset also enables cheaper evaluation: a new model can be ranked against a reference pool without running every route.

## Disadvantages of the new scheme

The gains come with costs. Joint inference introduces new gaming strategies and makes published numbers depend on the contemporaneous driver pool.

### New attack surfaces

A joint fit shifts the attack surface rather than removing it. Two examples:

- **Overfit to high-information routes.** Identify the scenarios the fit treats as most discriminative and concentrate engineering there.
- **Decoy submissions.** Difficulty is inferred from the driver pool, so a team can submit weak sibling models to drive up the estimated difficulty of a target route and inflate the ability of a model that passes it. A sybil defence (per-team submission limits, one entry per model) is required.

### Published numbers are a moving target

Average DS is a per-model quantity: it depends only on the model and the route set. A joint-fit ability is a relative quantity: difficulty is inferred from the driver pool, so each new submission shifts the difficulty estimates used for everyone else.

Consequences:

- A model's reported ability, and its rank, can change over time even if the model and the route set do not.
- A paper that cites "ability = 0.72, rank 3" is citing a snapshot. A reviewer re-running the benchmark later will not recover the same number unless they reconstruct the original pool and fit.

The scheme therefore needs a reporting protocol. Options: refit on a fixed cadence (e.g. once a day) rather than on every submission, version the route set, freeze a calibration pool that every submission is fit against, or report quantiles against the contemporaneous leaderboard instead of raw ability.

## Conclusion

A joint fit weights routes by evidence, surfaces hard scenarios, and attaches uncertainty to ranks. The cost is a relative scale and new attack surfaces, which require a reporting protocol and sybil defences.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
