---
name: create_report
description: Author a professional research report in the `report/` directory from a notebook or an experiment result. Use this instead of showing a Jupyter notebook at the weekly meeting.
---

# create_report

Author or revise a weekly-meeting report in [report/](../../../report/). Reports are MyST markdown built with Sphinx. Do **not** present notebooks directly; convert them to a report with this skill.

## When to invoke

- User asks to write, draft, update, or polish a report for a notebook or experiment.
- User shares a notebook and wants meeting-ready output.
- User references the `report/` tree.

## Where things live

- `report/experiments/NN_slug/index.md` — one directory per experiment, figures co-located as `cell_*.png`.
- `report/preliminary/NN_topic.md` — literature / background notes (single file, no figure directory).
- `report/index.md`, `report/experiments/index.md`, `report/preliminary/index.md` — tocs; update when adding a new entry.

Pick the right parent. Experiments report results on our data; preliminary reports digest external material or lay out theory.

## Figure export

If the source is a notebook, extract figures with the bundled script:

```bash
python .claude/skills/create_report/export_notebook_figures.py \
    notebooks/<name>.ipynb report/experiments/<NN_slug>/
```

This writes `cell_<idx>.png` (0-indexed cell position). Reference those exact filenames in `:::{figure}` blocks. Do not rename.

## Report structure

### Experiment report

```markdown
# N. <Title, title case, matches TOC ordering>

**Notebook:** [`notebooks/NN_slug.ipynb`](https://github.com/ln2697/alpasim-metric/blob/main/notebooks/NN_slug.ipynb)

## Question

<1–3 sentences framing the decision the experiment resolves. Sub-questions as a numbered list if >1.>

## Setup

- **Data.** <dataset, shape, response type>
- **Model.** <model family, priors, inference>
- **Output.** <what each run produces>

### <Optional: sweep / protocol subsection if non-trivial>

## Findings

### 1. <Declarative finding>

<Narrative ≤3 short paragraphs. Lead with the quantitative claim. Cite every figure/table inline with a `[Table 1](#tab-...)` / `[Figure 2](#fig-...)` reference.>

:::{table} Table 1. <Caption. One sentence describing what the reader sees, then how to read it.>
:name: tab-<slug>

| col | col | col |
|---|---|---|
| ... |
:::

:::{figure} cell_N.png
:name: fig-<slug>

Figure 1. <Caption. State the axes, what each series is, and the takeaway the eye should land on.>
:::

### 2. <Next finding>

...

## Conclusions

:::{important}
**<One-sentence headline verdict.>**

- <claim 1>
- <claim 2>
- <claim 3>
:::

### <Optional: How to act on this / What this says about X>

<Prescriptive subsections — numbered lists of recommendations.>
```

### Preliminary / literature report

```markdown
# N. <Topic>

## Overview

<What the area is, why it matters for Alpasim, current best result in one line.>

## <Body: Problems / Models / Methods — whatever the topic demands>

<Dense explanation. Maximise LaTeX for any definition, likelihood, estimator, or bound. Tables for taxonomies.>

## Conclusions

:::{important}
- <claim>
- <claim>
:::

## Where to read more

- <links>

## References

[^key1]: <author, year, venue, link>
```

## Style rules

**Voice.** Declarative, no hedging, no rhetoric, no filler ("in this section we will…", "it is interesting to note that…"). Third person, present tense. Cut every adjective that is not load-bearing.

**Quantitative first.** Numbers and math carry the argument; prose only explains what cannot be shown. Every empirical claim names its statistic.

**Maximise LaTeX.** Every definition, model, estimator, bound, or derivation goes in math mode. Inline `$x$`, display `$$x$$`. Annotate complex expressions with `\underbrace{...}_{\text{meaning}}`. Prefer `\mathrm{}`, `\mathcal{}`, `\sigma`, `\theta`, `\mathbb{E}`, `\mathrm{KL}` over ascii. Align multi-line equations.

**Conclusions are always lists.** Every Conclusions section is bullets inside an `:::{important}` admonition. Each bullet is one claim. Never paragraphs.

**Tables.** Use `:::{table}` with `:name: tab-<slug>`; caption begins `Table N.`. Report Pearson and Spearman together when reporting correlation; report mean/min/max/std as separate columns rather than prose.

**Figures.** Use `:::{figure} cell_N.png` with `:name: fig-<slug>`; caption begins `Figure N.` and describes axes + takeaway in one paragraph. Number figures/tables sequentially through the document.

**Cross-references.** `[Table 1](#tab-<slug>)`, `[Figure 2](#fig-<slug>)`. Every named block must be cited in-text at least once.

**Admonitions.**
- `:::{important}` — Conclusions, key verdicts.
- `:::{warning}` — Non-obvious footguns.
- `:::{tip}` — Small parenthetical rationale (e.g., "why LogNormal on $\alpha$").
- `:::{note}` — Scope or assumption reminders.

**Links.** Relative for in-repo (`../../../alpasim_metric/configs/...`), absolute GitHub URL for the source notebook at the top of the report.

**Citations.** Footnote-style `[^shortkey]` with a `## References` section listing author, year, venue, link. Keep keys short and mnemonic (`[^nuts2014]`, `[^arena2024]`).

**Length.** A weekly-meeting experiment report is typically 1–3 screens of findings. Cut anything that is not the question, the evidence, or the verdict.

## Workflow

1. Read the source notebook (or the prior report section being revised) end-to-end before drafting.
2. Export figures with `export_notebook_figures.py`.
3. Draft `Question` and `Setup` from the notebook's headers and first code cell.
4. For each analysis cell that produced a result, decide: table, figure, or single math line. Write the finding's headline first, then the body.
5. Write the conclusions last, as a bullet list. Every bullet must be defended by a finding above.
6. Update the parent `index.md` toctree if adding a new entry.
7. Build locally if the user asks: `cd report && make html`.

## Reference examples

Mirror these when in doubt:

- [report/experiments/01_1pl_ranking_reliability_navhard/index.md](../../../report/experiments/01_1pl_ranking_reliability_navhard/index.md) — canonical experiment report (Question / Setup / Findings / Conclusions, tables + figures, conclusions as bullets).
- [report/preliminary/03_irt.md](../../../report/preliminary/03_irt.md) — canonical theory report (dense LaTeX, tables for taxonomies, admonitions for failure modes).
- [report/preliminary/01_efficient_evaluation.md](../../../report/preliminary/01_efficient_evaluation.md) — short literature digest template.
