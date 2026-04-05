# AlpaSim Metric Development

Reference documents in [.claude/agent_docs/](.claude/agent_docs/):

- [mission.md](.claude/agent_docs/mission.md) — Mission overview. Read this to understand what we are doing, the design of Alpasim and what we need to take note of.

## Relevant documentations for scientific design
- [navsim.md](.claude/agent_docs/navsim.md) — NAVSIMv2 discussion. Read this to understand the benchmark and its data. Also here we will discuss its weaknesses and strengths and how the data of this benchmark can be used for our experiment design. More relevant for scientific design.
- [methodology.md](.claude/agent_docs/methodology.md) - Read this if we discuss metric and experiments design.

## Relevant for coding
- [common_data_format.md](.claude/agent_docs/common_data_format.md) — JSON schema of driving data of NAVSIM
- [structure.md](.claude/agent_docs/structure.md) — Repository layout
- [data_ids.md](.claude/agent_docs/data_ids.md) — Submission/evaluation ID conventions and team lookup

# Instructions for Solving Tasks

Each task with be stored in `.claude/tasks` individually. Solve it when prompted to, use the markdown file as memory if needed. Each task should be solved in 3 steps

1. Observe: see which files there are, look at repo structure, look which tools we have.
2. Plan: plan step for step what is needed
3. Execute: execute the plan

A task can be either a scientific task (discussion, reading, design experiments) or coding task.

# Rules for Scientific Discussion

For experiment design:

# Rules for Coding

## General Rules
- Avoid over-engineering. Only make changes that are directly requested or clearly necessary.
- Do not add features, refactor code, or make "improvements" beyond what was asked.
- Do not create helpers, utilities, or abstractions for one-time operations.
- Do not add error handling or validation for scenarios that can't happen.
- Read existing code before suggesting modifications. Do not propose changes to code you haven't read.
- Prefer editing existing files over creating new ones.
- Do not commit or push unless explicitly asked.

## General python rules

- Do not add `strict=True` to `zip` calls.
- Always use f-strings for string formatting. Never use `%s`/`%d` printf-style or `str.format()` — including in `log.*()` calls.

## Python scripting rules

This applies for Python scripts / Jupyter notebook outside of the `alpasim_metric` package:
- Simple, pipeline-style coding. Assume data is always complete and minimize exceptions handling.
- Assume running script from project root, so just access files accordingly, no complicated path handling.

## Typing

- Annotate every parameter and return type, including `-> None`
- Modern union syntax: `str | None`, `list | None`
- Never use bare `list`, `dict`, `tuple` — always parameterise: `list[int]`, `dict[str, float]`, `tuple[float, carla.VehicleControl, list[str] | None]`. Try to maximize precision.
- Domain types: `carla.Actor`, `carla.Transform`, `np.ndarray`, `numbers.Real`
- `jaxtyping` and `numpy.typing` aka. `npt` for shaped arrays: `jt.Float[npt.NDArray, "N 3"]`, `jt.UInt8[npt.NDArray, "H W"]`
- `@beartype` on public/important private methods, matching existing usage in the file

## Docstrings

Google style, no types in docstrings (types go in the signature). Keep descriptions concise. The `Returns` section should describe the return value(s) without types.

Add docstrings or type annotations to code you changed and leave other code parts untouched.
