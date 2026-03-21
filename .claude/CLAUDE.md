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
- Final leaderboard is an aggregation of that score.

## Agent Docs

Detailed reference documents in [.claude/agent_docs/](.claude/agent_docs/):

| File                                                                    | Description                                                                                                                                                                                           |
| ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [metrics.md](.claude/agent_docs/metrics.md)                             | NAVSIMv2 two-stage evaluation, EPDMS subscores, and Bench2Drive metrics. Read this when work with files produced directly from those benchmarks, assuming they are not in common format.              |
| [structure.md](.claude/agent_docs/structure.md)                         | Full repository directory layout with annotations.                                                                                                                                                    |
| [common_data_format.md](.claude/agent_docs/common_data_format.md)       | Unified per-team JSON schema used by both benchmarks. We will convert results files of NavHard and Bench2Drive into this format. Read this when developing the ELO algorithm for the Alpasim Metric. |
| [navsim_pickle.md](.claude/agent_docs/navsim_pickle.md)                 | NavHard submission pickle structure. Read this when evaluating navhard submissions, obtaining the CSV and converting to common format.                                                                |
| [navhard_csv_structure.md](.claude/agent_docs/navhard_csv_structure.md) | Column-by-column reference for the per-route EPDMS evaluation CSV produced by the NavSim evaluator. Read this when parsing or interpreting NavHard evaluation outputs.                                |

## Data Pipeline

**Bench2Drive** agents run directly inside the CARLA simulator and their results are written straight to the common JSON format — no conversion step needed.

**NavHard** goes through two conversion steps: the NavSim evaluator first scores a submission pickle and writes per-route CSVs, which are then converted to the common JSON format by a conversion script.

```
NavHard
───────
  submission.pkl
       │
       │  NavSim EPDMS evaluator
       ▼
  outputs/navhard_evaluations/{team_id}-{hash}__{route_id}/result.csv
       │
       │  scripts/conversion/navhard_to_common.py
       ▼
  data/alpasim_metric_navhard/{agent}.json   ◄─── common format


Bench2Drive
───────────
  agent runs in CARLA
       │
       │  (direct output — no conversion needed)
       ▼
  data/alpasim_metric_b2d/{agent}.json       ◄─── common format


ELO metric (separate leaderboards — scores are not comparable across benchmarks)
──────────
  data/alpasim_metric_navhard/*.json  ──► Alpasim ELO scorer ──► NavHard leaderboard

  data/alpasim_metric_b2d/*.json      ──► Alpasim ELO scorer ──► Bench2Drive leaderboard
```

## Tasks

Each task with be stored in `.claude/tasks` individually. Solve it when prompted to, use the markdown file as memory if needed. Each task should be solved in 3 steps

1. Observe: see which files there are, look at repo structure, look which tools we have.
2. Plan: plan step for step what is needed
3. Execute: execute the plan

## Coding rules

1. Simple, pipeline-style coding. Assume data is always complete and minimize exceptions handling.
2. Assume running script from $ALPASIM_METRIC_PROJECT_ROOT, so just access files accordingly, no complicated path handling.
3. Notebook's root is also set to $ALPASIM_METRIC_PROJECT_ROOT, so just access file accordingly, no complicated path handling.