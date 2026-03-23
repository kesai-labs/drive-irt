# Mission Overview

My task is the development of new metrics for the **AlpaSim leaderboard** to rank driving models in the Alpasim simulator, a closed-loop simulator in a 3DGS environment.

Some points to note of the competition:
- There will be only only infraction type in the competition: collision. As soon as there is a collision, the route/scene is evaluated with score `0`.
- Since the model drives in a reconstructed environment, the further the model is away from from ground truth trajectory,
the worse the rendering quality will be.

## Why Do We Need Another Metric Than Average Success Rate?

### All routes are not equal.

Success rate treats every route as equally important. But a model that completes a route where 95% of submissions fail is demonstrably stronger than one that completes a route where 95% succeed. Simple averaging throws away this signal entirely.

### Sensitivity to route set composition.

Because success rate weights all routes equally, the ranking is highly sensitive to how many easy vs. hard routes you include. Add 10 trivial routes and suddenly all models look good; add 10 near-impossible routes and all models look bad.

### The discrimination problem.

With binary scoring (collision → 0, else → 1) and a fixed route set, success rate is just the fraction of routes completed. As models improve, top models will all complete most routes and cluster near 1.0. At that point, the ranking becomes dominated by one or two routes that happen to differentiate, which makes the leaderboard fragile — a single route essentially decides the ranking.

## Methodology

 To develop  metric, we use metrics of two other benchmarks for tuning and validation.

### NavHard: NAVSIMv2 challenge dataset - Pseudo-closed-loop benchmark.

TODO

### **Bench2Drive**: CARLA-based benchmark - Closed-loop benchmark.

TODO
