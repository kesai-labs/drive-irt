# 1. Movation

## Table of contents

- [Background](#background)
- [Why do we need a new ranking scheme?](#why-do-we-need-a-new-ranking-scheme)
- [Advantages and disadvantages of the new scheme](#advantages-and-disadvantages-of-the-new-scheme)

## Background

Most AV Leaderboards rank drivers by **average Driving Score**: each model runs every route, per-route scores are averaged, and that single mean defines the ranking. It is simple to compute and easy to communicate, but as the rest of this section argues, it discards most of what the evaluation actually observed.

The scheme we propose instead ranks **drivers and scenarios jointly**. Rather than treating routes as fixed, uniformly weighted containers, we infer a difficulty for each route and an ability for each driver from the same set of outcomes, so the ranking of models and the ranking of scenarios fall out of one shared fit. Hard routes then carry more evidence about ability than easy ones, and routes that fail to separate any driver contribute nothing to the ordering.

## Why do we need a new ranking scheme?

### All routes are not equal.

Driving Score treats every route as equally important. But a model that is good at a route where 95% of submissions fail is demonstrably stronger than one that completes a route where 95% succeed. Simple averaging throws away this signal entirely.

### Sensitivity to route set composition.

Because averaging weights all routes equally, the ranking is highly sensitive to how many easy vs. hard routes you include. Add 10 trivial routes and suddenly all models look good; add 10 near-impossible routes and all models look bad.

### The discrimination problem.

As models improve, top models will all complete most routes and cluster near 1.0. At that point, the ranking becomes dominated by one or two routes that happen to differentiate, which makes the leaderboard fragile — a single route essentially decides the ranking.

### Variance blindness.

A model scoring 0.8 km/infraction on every route and a model alternating between 1.5 and 0.1 can have the same average. But their reliability profiles are completely different — you'd trust the first one far more in deployment. Average DS discards consistency information entirely.

### Outlier domination.

Related to your discrimination point but distinct: a single catastrophic route (say, a construction zone that no model handles) can dominate the average and mask genuine differences on the other 95% of routes. Conversely, one lucky run on a hard route can inflate a mediocre model's ranking disproportionately.

This issue however can be encountered with increasing number of testing routes, which however is costly for simulation.

### Gameable by route-specific overfitting.

If teams know the route set, they can overfit to the easy routes (which contribute equally to the average) while ignoring hard cases. A good metric should reward breadth of capability, not just cherry-picked performance.

### No uncertainty quantification.

A single scalar average carries no confidence interval. Two models separated by 0.01 DS are treated as distinctly ranked, but the gap may be well within run-to-run noise from stochastic traffic, weather sampling, or seed variation. Without error bars, the leaderboard reports precision it does not actually have.

### Non-comparability across route set revisions.

Whenever the benchmark grows (new towns, new scenarios, retired buggy routes), the average DS changes scale. Scores from last year's leaderboard cannot be placed on the same axis as this year's, which makes longitudinal progress tracking almost impossible and forces every paper to re-run every baseline.


## Disadvantages of the new scheme

Of course the new scheme does not only bring advantages...

### Gaming does not disappear

A joint model can still be exploited if a team identifies which scenarios the fit treats as most informative and concentrates engineering effort there. The attack surface shifts from "pad the easy tail" to "overfit to high-information routes" — harder to execute, but still a possible strategy, and one that is less visible when it happens.

### Reporting across time becomes harder

Under average DS, a paper reports one number that remains stable as long as the route set is. Under a joint fit, the reported ability estimate is conditional on the route set, the pool of drivers included in the fit, and the model specification used to produce it. A reviewer re-running the benchmark a year later — with a revised route set or a different driver pool — will not recover the same number, which raises a reproducibility question the current scheme does not have. The scheme therefore has to come with an explicit reporting protocol (e.g. a versioned route set, an anchored calibration pool, or quantiles on the contemporaneous leaderboard) so that authors' claims remain verifiable over time.
