# Alpasim Metric Development

Reference documents in [docs/](docs/):

- [mission.md](docs/mission.md) — Mission overview. Read this to understand what we are doing, the design of Alpasim and what we need to take note of.
- [navsim.md](docs/navsim.md) — NAVSIMv2 discussion. Read this to understand the benchmark and its data. Also here we will discuss its weaknesses and strengths and how the data of this benchmark can be used for our experiment design.
- [project_structure.md](docs/project_structure.md) — Repository layout

Also see [README.md](README.md) for step-by-step workflow and setup instructions.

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

- Always use f-strings for string formatting. Never use `%s`/`%d` printf-style or `str.format()` — including in `log.*()` calls.
- Fail quick, fail hard. Let errors surface immediately — silent defaults hide bugs. Examples of what NOT to do:
  - `dict.get("key", None)` — use `dict["key"]`
  - `getattr(obj, "attr", None)` — use `obj.attr`
  - `if x is not None: x.foo()` when `x` should never be `None`
  - `try: ... except Exception: pass`
  - Wrapping internal calls in `try/except` just to return a fallback

## Python scripting rules

This applies for Python scripts outside of the `alpasim_metric` package:
- Simple, pipeline-style coding. Assume data is always complete and minimize exceptions handling.
- Assume running script from project root, so just access files accordingly, no complicated path handling.

## Jupyter notebook rules

- Always start with a markdown cell explaining the experiment design: what question the notebook answers, what data it uses, and what the approach is.
- Simple, pipeline-style coding. Assume data is always complete and minimize exceptions handling.
- Before writing data loading/processing code, check `alpasim_metric` for existing utilities (I/O, parsing, transforms). Use them instead of reimplementing.

## Typing

Very important: Maximize and
- Annotate every parameter and return type, including `-> None`
- Modern union syntax: `str | None`, `list | None`
- Never use bare `list`, `dict`, `tuple` — always parameterise: `list[int]`, `dict[str, float]`, `numbers.Real`. Try to maximize precision.
- `jaxtyping` and `numpy.typing` aka. `npt` for shaped arrays. Example: `jt.Float[npt.NDArray, "N 3"]`, `jt.UInt8[npt.NDArray, "H W"]`. Never use bare `np.array` or `torch.Tensor`, always wrap with `jaxtyping` and `shape`.
- `@beartype` on public/important private methods, matching existing usage in the file.

## Docstrings

Google style, no types in docstrings (types go in the signature). Keep descriptions concise. The `Returns` section should describe the return value(s) without types.

Add docstrings or type annotations to code you changed and leave other code parts untouched.
