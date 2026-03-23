# Mission Overview

My task is the development of new metrics for the **AlpaSim leaderboard** to rank driving models in the Alpasim simulator, a closed-loop simulator in a 3DGS environment.

Some points to note of the competition:
- There will be two infraction types in the competition: collision and off-road. The performance aka. Driving Score of a model on a route will
be km/infraction where higher km/infraction indicates better performance.
- Since the model drives in a reconstructed environment, the further the model is away from from ground truth trajectory,
the worse the rendering quality will be.

# Why do we need another metric than average Driving Score?

## All routes are not equal.

Driving Score treats every route as equally important. But a model that is good at a route where 95% of submissions fail is demonstrably stronger than one that completes a route where 95% succeed. Simple averaging throws away this signal entirely.

## Sensitivity to route set composition.

Because averaging weights all routes equally, the ranking is highly sensitive to how many easy vs. hard routes you include. Add 10 trivial routes and suddenly all models look good; add 10 near-impossible routes and all models look bad.

## The discrimination problem.

As models improve, top models will all complete most routes and cluster near 1.0. At that point, the ranking becomes dominated by one or two routes that happen to differentiate, which makes the leaderboard fragile — a single route essentially decides the ranking.

## Variance blindness.

A model scoring 0.8 km/infraction on every route and a model alternating between 1.5 and 0.1 can have the same average. But their reliability profiles are completely different — you'd trust the first one far more in deployment. Average DS discards consistency information entirely.

## Outlier domination.

Related to your discrimination point but distinct: a single catastrophic route (say, a construction zone that no model handles) can dominate the average and mask genuine differences on the other 95% of routes. Conversely, one lucky run on a hard route can inflate a mediocre model's ranking disproportionately.

This issue however can be encountered with increasing number of testing routes, which however is costly for simulation.

## Gameable by route-specific overfitting.

If teams know the route set, they can overfit to the easy routes (which contribute equally to the average) while ignoring hard cases. A good metric should reward breadth of capability, not just cherry-picked performance.

# Methodology

To develop  metric, we use two other benchmarks as proxy for tuning and validation:

1. NavHard: NAVSIMv2 challenge dataset - Pseudo-closed-loop benchmark. See [documentation of NAVSIMv2](.claude/agent_docs/navsim.md).
2. Bench2Drive: CARLA-based benchmark - Closed-loop benchmark. See [documentation of Bench2Drive](.claude/agent_docs/bench2drive.md).

# Open questions

1. Which properties should such a metric have?
2. How do we demonstrate the properties of the metric
3. How many routes should the competition have?
4. Are the two mentioned benchmarks enough? Do we need synthetic benchmarks?
5. How to generate diverse set of models/driving styles with Bench2Drive with ground truth ranking?
6. Which literature are there?
   1. Response item theory.
   2. ?
