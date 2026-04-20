# Alpasim Metric Development

## Documentations

Reference documents in [docs/](docs/):

- [mission.md](docs/mission.md) — Mission overview. Read this to understand what we are doing, the design of Alpasim and what we need to take note of.
- [navsim.md](docs/navsim.md) — NAVSIMv2 discussion. Read this only when working directly with NAVSIM data, most of the case, just use the data loader and its default configuration.
- [project_structure.md](docs/project_structure.md) — Repository layout.
- [python_rules.md](docs/python_rules.md) — Read this when you are asked to write Python or Jupyter Notebook.
- [jupyter_notebook_rules.md](docs/jupyter_notebook_rules.md) — Read this when you are asked to write code in Jupyter Notebook.
- [plotting.md](docs/plotting.md) — Read this when you are asked to create or edit plots (matplotlib / seaborn).
- [writing_style.md](docs/writing_style.md) — Read this when writing prose: reports, docs, commit messages, PR descriptions.

Also see [README.md](README.md) for step-by-step workflow and setup instructions when asked for.

## Skills

- [create_report](.claude/skills/create_report/SKILL.md) — Use this skill when asked to work with reports in the [report/](report/) directory.



# Rules for Coding

## General Rules
- Avoid over-engineering. Only make changes that are directly requested or clearly necessary.
- Do not add features, refactor code, or make "improvements" beyond what was asked.
- Do not create helpers, utilities, or abstractions for one-time operations.
- Do not add error handling or validation for scenarios that can't happen.
- Read existing code before suggesting modifications. Do not propose changes to code you haven't read.
- Prefer editing existing files over creating new ones.
- Do not commit or push unless explicitly asked.
