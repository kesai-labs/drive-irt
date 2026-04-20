# General python rules

- Always use f-strings for string formatting. Never use `%s`/`%d` printf-style or `str.format()` — including in `log.*()` calls.
- Fail quick, fail hard. Let errors surface immediately — silent defaults hide bugs. Examples of what NOT to do:
  - `dict.get("key", None)` — use `dict["key"]`
  - `getattr(obj, "attr", None)` — use `obj.attr`
  - `if x is not None: x.foo()` when `x` should never be `None`
  - `try: ... except Exception: pass`
  - Wrapping internal calls in `try/except` just to return a fallback
- Display DataFrame, tensor, array without scientific format.

## Python scripting rules

This applies for Python scripts outside of the `alpasim_metric` package:
- Simple, pipeline-style coding. Assume data is always complete and minimize exceptions handling.
- Assume running script from project root, so just access files accordingly, no complicated path handling.

## Typing

Very important:
- Maximize and annotate every parameter and return type, including `-> None`
- Modern union syntax: `str | None`, `list | None`
- Never use bare `list`, `dict`, `tuple` — always parameterise: `list[int]`, `dict[str, float]`, `numbers.Real`. Try to maximize precision.
- `jaxtyping` and `numpy.typing` aka. `npt` for shaped arrays. Example: `jt.Float[npt.NDArray, "N 3"]`, `jt.UInt8[npt.NDArray, "H W"]`. Never use bare `np.array` or `torch.Tensor`, always wrap with `jaxtyping` and `shape`.
- `@beartype` on public/important private methods, matching existing usage in the file.

## Docstrings

- Google style, no types in docstrings (types go in the signature).
- Keep descriptions concise.
- The `Returns` section should describe the return value(s) without types.
- Add docstrings or type annotations to code you changed and leave other code parts untouched.
- Do not use class doc. Document the constructor instead.
