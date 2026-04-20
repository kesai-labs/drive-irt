# Plotting rules

Conventions for any matplotlib / seaborn figure in this repo. Use seaborn whenever it gives a cleaner result than raw matplotlib (themes, `histplot`, `kdeplot`, palettes). Drop to matplotlib only when seaborn does not have the primitive.

## Setup

Call the project helper once in the imports cell. It configures seaborn (light grid, no top/right spines, gentle labels) and matplotlib (figure DPI, savefig defaults, TrueType embedding, font fallback chain) in one place. Import the semantic color constants from `colors.py`.

```python
from alpasim_metric.common import colors
from alpasim_metric.common.help import setup_plot_style

setup_plot_style()
```

See [help.py](../../alpasim_metric/common/help.py) for the exact rcParams and font fallback chain, and [colors.py](../../alpasim_metric/common/colors.py) for the palette. Edit there, not in the notebook.

## Colors

Strong, saturated colors. Reference the semantic constants as `colors.SUBJECT_COLOR` (deep blue, subject / model / skill side) and `colors.TASK_COLOR` (deep red, task / route / difficulty side).

- One color per series. Never rely on the default matplotlib cycle for a publication figure.
- Use `alpha=1.0` for bars and histograms. Drop to `alpha=0.75` only for scatter overlays.
- For density strips behind point estimates, use the same hue at `alpha=0.2`.

## Borders

Every drawn element gets a thin black border so it reads cleanly against the light grid:

- Histograms / bars: `edgecolor="black", linewidth=0.9`
- Scatter markers: `edgecolor="black", linewidth=0.4`
- Errorbar markers: `markeredgecolor="black", markeredgewidth=0.5`
- Annotation boxes: `edgecolor="#dddddd", linewidth=0.6`

## Titles

- If a figure has only one sub-figure, exclude the title.
- Include only titles of the sub-figures.
- Titles describe **what** the plot shows, never the **size** of the run.
- Make the titles elegant, short, concise. Do not use em-dashes.
- - Capitalization is very important!!!! "A Good Title"
- Do **not** hard-code counts, seeds, or dataset sizes into titles. No `"(20 seeds)"`, no `"(51 models)"`, no `"n=225"`.
- Sample sizes belong in the in-axes stats box (see below), not the title.
- Title case is sentence case. Use `loc="center"` and the theme's `medium` weight.

```python
ax.set_title("Model rank spread — skill ranking", loc="center")
fig.suptitle("1PL-IRT ranking stability", fontsize=13, fontweight="medium", y=1.00)
```

## Axes

- Short, concises.
- Capitalization is very important!!!! "A Good Axis Label"

## Always display `n`

Every plot reports the sample size in an in-axes annotation. Use a monospace stats block in the upper-left:

```python
stats_text = (
    f"mean   {values.mean():.3f}\n"
    f"median {values.median():.3f}\n"
    f"max    {values.max():.3f}\n"
    f"n      {len(values)}"
)
ax.text(
    0.015, 0.95, stats_text,
    transform=ax.transAxes, ha="left", va="top",
    family="monospace", fontsize=9, color="#333333",
    bbox=dict(boxstyle="round,pad=0.4",
              facecolor="white", edgecolor="#dddddd", linewidth=0.6),
)
```

For scatter plots, replace the summary stats with correlation coefficients but keep the `n` row:

```python
f"pearson  {pr:+.3f}\nspearman {sr:+.3f}\nn        {len(x)}"
```

## Axis hygiene

- `ax.set_axisbelow(True)` so grid sits behind data.
- Always set both `xlabel` and `ylabel`. Lowercase, no units in the title.
- For ranked lists, `ax.invert_yaxis()` so rank 1 is on top.
- Call `fig.tight_layout()` before `plt.show()`.

## Reusable helpers

When the same plot type appears more than once in a notebook, write a small `_hist(ax, ...)` / `_scatter(ax, ...)` helper that bakes in the conventions above.
