---
myst:
  html_meta:
    description: "Research report for AlpaSim Metric: IRT-based evaluation for NAVSIM."
---

# AlpaSim Metric

Research report accompanying the [alpasim-metric](https://github.com/ln2697/alpasim-metric) repository.

AlpaSim extends NAVSIM-style closed-loop evaluation with **route-level difficulty**, **robust ranking**, and **calibrated uncertainty** — aimed at ~50 planners × ~900 routes with continuous EPDMS scores.

::::{grid} 1 1 2 2
:gutter: 3
:margin: 2

:::{grid-item-card} 📚 Preliminary
:link: preliminary/index
:link-type: doc

Literature digests on efficient evaluation and ranking. Where the field is, what's in scope for AlpaSim, what to avoid.
:::

:::{grid-item-card} 🧪 Experiments
:link: experiments/index
:link-type: doc

Experiment logs, results, and methodology notes.
:::

::::

```{toctree}
:caption: Preliminary
:maxdepth: 2
:hidden:

preliminary/index
```

```{toctree}
:caption: Experiments
:maxdepth: 2
:hidden:

experiments/index
```
