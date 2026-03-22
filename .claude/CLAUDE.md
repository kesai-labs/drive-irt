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
| [data_pipeline.md](.claude/agent_docs/data_pipeline.md) | Explain where the data aka. the json files come from                            |

## Tasks

Each task with be stored in `.claude/tasks` individually. Solve it when prompted to, use the markdown file as memory if needed. Each task should be solved in 3 steps

1. Observe: see which files there are, look at repo structure, look which tools we have.
2. Plan: plan step for step what is needed
3. Execute: execute the plan

## Rules

- Avoid over-engineering. Only make changes that are directly requested or clearly necessary.
- Do not add features, refactor code, or make "improvements" beyond what was asked.
- Do not create helpers, utilities, or abstractions for one-time operations.
- Do not add error handling or validation for scenarios that can't happen.
- Read existing code before suggesting modifications. Do not propose changes to code you haven't read.
- Prefer editing existing files over creating new ones.
- Do not commit or push unless explicitly asked.

## General Python rules

- When use `zip`, always set `strict=True`.

## Python scripting rules

This applies for Python scripts outside of the `alpasim_metric` package:
- Simple, pipeline-style coding. Assume data is always complete and minimize exceptions handling.
- Assume running script from project root, so just access files accordingly, no complicated path handling.
