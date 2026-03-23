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

# Methodology

 To develop  metric, we use metrics of two other benchmarks for tuning and validation.

### NavHard: NAVSIMv2 challenge dataset - Pseudo-closed-loop benchmark.

TODO

### **Bench2Drive**: CARLA-based benchmark - Closed-loop benchmark.

TODO
