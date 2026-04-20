# 1. Movation

## Table of contents

- [Background](#background)
- [Why do we need a new ranking scheme?](#why-do-we-need-a-new-ranking-scheme)
- [Disadvantages of the new scheme](#disadvantages-of-the-new-scheme)

## Background

Most AV leaderboards rank drivers by **average Driving Score**. Each model runs every route, the per-route scores are averaged, and that single mean defines the ranking. Simple to compute, easy to communicate, but it discards most of what the evaluation observed.

We propose instead to rank **drivers and scenarios jointly**. Route difficulty and driver ability are inferred from the same outcomes, so the two rankings fall out of one shared fit: hard routes carry more evidence about ability, easy routes carry less, and routes that fail to separate any driver contribute nothing.

## Why do we need a new ranking scheme?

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

## Disadvantages of the new scheme

The new scheme is not free.

### Gaming does not disappear

A joint fit can still be exploited: identify the scenarios the model treats as most informative and concentrate engineering effort there. The attack surface narrows from "pad the easy tail" to "overfit to high-information routes". It is harder to pull off, but still reachable, and less visible when it happens.

### Reporting across time becomes harder

Under average DS, one number stays stable as long as the route set does. Under a joint fit, the reported ability depends on the route set, the driver pool in the fit, and the model specification. A reviewer re-running the benchmark a year later, with a revised route set, will not recover the same number. The scheme therefore needs an explicit reporting protocol (versioned route sets, anchored calibration pools, or quantiles on the contemporaneous leaderboard) for claims to remain verifiable.
