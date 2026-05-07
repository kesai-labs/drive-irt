---
myst:
  html_meta:
    description: "Documentation for Alpasim Metric."
---

# Leaderboard Design

**Authors:** Long Nguyen, Kashyap Chitta

**Updated:** {sub-ref}`today`

## Preface

This documentation is a technical appendix to the development of a new leaderboard for the NavHard benchmark and the Alpasim competition. It provides the basics needed to understand, develop, and debug the ranking pipeline.

Two research questions form the starting point of this project:

::::{grid} 1 2 2 2
:gutter: 3
:margin: 3 0 3 0

:::{grid-item-card} {octicon}`telescope;1.2em;sd-text-primary` &nbsp; Efficient Evaluation
Can we make the benchmarking of E2E driving models more efficient by keeping only the test routes that meaningfully separate policies, and how aggressively can we trim before the rankings break down?
:::

:::{grid-item-card} {octicon}`trophy;1.2em;sd-text-primary` &nbsp; Comparative Ranking
Can we make the ranking more informative by judging each policy not only on its raw Driving Score but also on how its peers fared on the same routes?
:::

::::

```{include} _includes/structure.md
:parser: myst_parser.sphinx_
```

```{toctree}
:hidden:
:glob:
:numbered:
:caption: Preliminary

preliminary/*
```
