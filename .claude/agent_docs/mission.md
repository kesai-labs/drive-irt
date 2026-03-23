# Mission Overview

My task is the development of new metrics for the **AlpaSim leaderboard** to rank driving models in the Alpasim simulator, a closed-loop simulator in a 3DGS environment. Some points to note of the competition:
- There will be only only infraction type in the competition: collision. As soon as there is a collision, the route/scene is evaluated with score 0.
- Since the model drives in a reconstructed environment, the further the model is away from from ground truth trajectory,
the worse the quality will be.

## Methodology

 To develop the metric, we use metrics of two other benchmarks for tuning and validation.

### NavHard: NAVSIMv2 challenge dataset - Pseudo-closed-loop benchmark.

### **Bench2Drive**: CARLA-based benchmark - Closed-loop benchmark.

## Why?

We, a team of researcher, is developing a E2E driving competition, using Alpasim Simulator. My task is to develop
the metric to rank models.

In order to rank the models well, we aim to develop the Alpasim metric, which follow the ELO principle where:
- Each model is evaluated against each route.
- Score of each model on one route depends on how well other models score on that route, aka. difficulty of that route.
- Final leaderboard is an aggregation of that score.

The baseline metric would be the average binary score of each model.
