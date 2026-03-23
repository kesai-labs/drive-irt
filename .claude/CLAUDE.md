# AlpaSim Metric Development

Reference documents in [.claude/agent_docs/](.claude/agent_docs/):

- [mission.md](.claude/agent_docs/mission.md) — Mission overview. Read this to understand what we are doing, the design of Alpasim and what we need to take note of.
- [navsim_bench2drive.md](.claude/agent_docs/navsim_bench2drive.md) — NAVSIMv2 and Bench2Drive metric definitions. Read this to understand the two benchmarks. Also here we will discuss their weaknesses and strength and how they can be used for our experiment design.
- [methodology.md](.claude/agent_docs/methodology.md) - Read this if we discuss metric and experiments design.
- [common_data_format.md](.claude/agent_docs/common_data_format.md) — JSON schema of driving data of NAVSIM and Bench2Drive
- [structure.md](.claude/agent_docs/structure.md) — Repository layout

## Tasks

Each task with be stored in `.claude/tasks` individually. Solve it when prompted to, use the markdown file as memory if needed. Each task should be solved in 3 steps

1. Observe: see which files there are, look at repo structure, look which tools we have.
2. Plan: plan step for step what is needed
3. Execute: execute the plan

## Rules for Scientific Discussion

For experiment design:

## Rules for Coding

### General Rules
- Avoid over-engineering. Only make changes that are directly requested or clearly necessary.
- Do not add features, refactor code, or make "improvements" beyond what was asked.
- Do not create helpers, utilities, or abstractions for one-time operations.
- Do not add error handling or validation for scenarios that can't happen.
- Read existing code before suggesting modifications. Do not propose changes to code you haven't read.
- Prefer editing existing files over creating new ones.
- Do not commit or push unless explicitly asked.

### General python rules

- When use `zip`, always set `strict=True`.

### Python scripting rules

This applies for Python scripts / Jupyter notebook outside of the `alpasim_metric` package:
- Simple, pipeline-style coding. Assume data is always complete and minimize exceptions handling.
- Assume running script from project root, so just access files accordingly, no complicated path handling.
