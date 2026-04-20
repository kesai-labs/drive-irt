# 1. Movation

## Table of contents

- [Background](#background)
- [Advantages of the new scheme](#advantages-of-the-new-scheme)
- [Disadvantages of the new scheme](#disadvantages-of-the-new-scheme)

## Background

Most AV leaderboards rank drivers by **average Driving Score**. Each model runs every route, the per-route scores are averaged, and that single mean defines the ranking. Simple to compute, easy to communicate, but it discards most of what the evaluation observed.

Evaluation is also expensive. A single Bench2Drive run budgets around 96 GPUs for two hours per submission (not every GPU is held for the full duration), so any scheme that extracts more signal from fewer routes saves real compute.

We propose instead to rank **drivers and scenarios jointly**. Route difficulty and driver ability are inferred from the same outcomes, so the two rankings fall out of one shared fit: hard routes carry more evidence about ability, easy routes carry less, and routes that fail to separate any driver contribute nothing.

## Advantages of the new scheme

### All routes are not equal

Completing a route that 95% of submissions fail is stronger evidence than completing one 95% succeed on. Averaging throws this signal away.

### Sensitivity to route-set composition

Equal weighting makes the ranking hostage to the mix. Ten trivial routes inflate everyone; ten near-impossible ones flatten everyone.

### The discrimination problem

As top models saturate near 1.0, a handful of differentiating routes decide the order. A single route essentially picks the winner, and the leaderboard becomes fragile.

### Variance blindness

A model scoring 0.8 on every route and a model alternating between 1.5 and 0.1 share the same mean but have very different reliability profiles. Consistency is invisible to the average.

### Outlier domination

One catastrophic route (e.g. a construction zone nobody handles) can dominate the average; one lucky run on a hard route can inflate a mediocre model. More routes dilute this, but simulation is expensive.

### Gameable by route-specific overfitting

If the route set is known, teams can tune the easy routes, which weigh equally, and ignore the hard ones. A ranking should reward breadth, not cherry-picking.

### No uncertainty quantification

A scalar average carries no confidence interval. Two models separated by 0.01 DS may be tied within run-to-run noise, yet the leaderboard prints precision it does not have.

### Non-comparability across route-set revisions

Whenever the benchmark grows or prunes, average DS changes scale. Last year's scores no longer sit on the same axis, breaking longitudinal tracking and forcing every paper to re-run every baseline.

### Route difficulty is useful on its own

The joint fit produces a per-route difficulty ranking as a byproduct. That ranking enables scenario mining, data distillation, and training curricula, all downstream uses that average DS does not support. A small, high-information subset also enables efficient evaluation: a new model can be ranked against a trusted reference pool without running every route, which directly cuts the compute cost raised in the background.

## Disadvantages of the new scheme

The new scheme is not free.

### Gaming does not disappear

A joint fit shifts the attack surface rather than removing it. Two concrete attacks:

- **Overfit to high-information routes.** Identify the scenarios the fit treats as most discriminative and concentrate engineering there. Harder than padding the easy tail, but still reachable, and less visible when it happens.
- **Decoy submissions.** A team can submit many weak sibling models alongside its main one. Difficulty is inferred from the driver pool, so enough low-ability submissions failing on a target route drive its estimated difficulty up, which inflates the ability of any model that passes it. A sybil defence (per-team submission limits, one entry per model) has to be part of the ranking protocol.

### Reporting across time becomes harder

Under average DS, one number stays stable as long as the route set does. Under a joint fit, the reported ability depends on the route set, the driver pool in the fit, and the model specification. A reviewer re-running the benchmark a year later, with a revised route set, will not recover the same number. The scheme therefore needs an explicit reporting protocol (versioned route sets, anchored calibration pools, or quantiles on the contemporaneous leaderboard) for claims to remain verifiable.

### Ability scores are rank-only

IRT ability is identified up to an affine transformation. "Ability = 0.7" has no absolute meaning; only the ordering and relative gaps carry information. Papers that want an absolute metric cannot report one under this scheme without an external anchor.

### Every new submission refits the leaderboard

Under average DS, a new team computes its own number and plugs in. Under a joint fit, a new submission changes the difficulty estimates used for everyone else, however slightly. The scheme therefore needs a policy: snapshot the fit periodically, or refit on every submission and accept that prior ranks drift.
