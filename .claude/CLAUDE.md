# AlpaSim Metric Development

## What?
Development of new metrics for the **AlpaSim leaderboard** using data two benchmarks for tuning and validation:
- **NavHard**: NAVSIMv2 challenge dataset. Pseudo-closed-loop benchmark.
- **Bench2Drive**: CARLA-based benchmark. Closed-loop benchmark.

## Why?

We, a team of researcher, is developing a E2E driving competition, AlpaCom, using Alpasim Simulator. My task is to develop 
the metric to rank models.

The environment is closed-loop in a 3DGS environment. There will be only only infraction type in AlpaComp: collision.
In order to rank the models well, we aim to develop the Alpasim metric, which follow the ELO principle where:
- Each model is evaluated against each route.
- Score of each model on one route depends on how well other models score on that route.
- Final leaderboard is an aggregation of that model.

## Agent Docs

Detailed reference documents in [.claude/agent_docs/](.claude/agent_docs/):

| File                                                              | Description                                                                                                                                                                                           |
| ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [metrics.md](.claude/agent_docs/metrics.md)                       | NAVSIMv2 two-stage evaluation, EPDMS subscores, and Bench2Drive metrics. Read this when work with files of those benchmarks.                                                                          |
| [structure.md](.claude/agent_docs/structure.md)                   | Full repository directory layout with annotations.                                                                                                                                                    |
| [common_data_format.md](.claude/agent_docs/common_data_format.md) | Unified per-route JSON schema used by both benchmarks. We will convert results files of NavHard and Bench2Drive into this format. Read this when developing the ELO algorithm for the Alpasim Metric. |
| [navsim_pickle.md](.claude/agent_docs/navsim_pickle.md)           | NavHard submission pickle structure. Read this when evaluate navhard submissions, obtain csv and converse them to the common metrics.                                                                 |

## Tasks

Each task with be stored in `.claude/tasks` individually. Solve it when prompted to, use the markdown file as memory if needed. Each task should be solved in 3 steps

1. Observe: see which files there are, look at repo structure, look which tools we have.
2. Plan: plan step for step what is needed
3. Execute: execute the plan