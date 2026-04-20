# Writing Style

Apply these rules to all prose: reports, markdown docs, commit messages, PR descriptions, and comments in notebooks.

## Punctuation

- Never use em dashes (`—`) or en dashes (`–`) as sentence punctuation.
- Use a period, comma, colon, or parentheses instead.
- Hyphens in compound words are fine (e.g. `open-loop`, `end-to-end`).

## Be concise

- Cut filler words: `in order to`, `it is important to note that`, `basically`, `actually`, `very`.
- Prefer short sentences over long ones.
- One idea per sentence. If a sentence has two ideas, split it.
- Remove hedging unless uncertainty is the point.

## Scannable blocks

- Avoid dense paragraphs. A paragraph with 4+ sentences is usually too long.
- Break ideas into bullet lists when listing items, steps, or comparisons.
- Use short paragraphs (1-3 sentences) for narrative prose.
- Use headings and subheadings to chunk long documents.
- Put the conclusion or key claim first, then supporting detail.
- Reduce the frequency of bold texts. Reserve bold texts only for very important points.

## Examples

Bad:
> In order to evaluate the robustness of the planner, we designed a set of perturbations that are applied to the input observations, which include variations in lighting, weather, and sensor noise — these are representative of real-world conditions that the planner may encounter during deployment.

Good:
> We evaluate planner robustness with three input perturbations: lighting, weather, and sensor noise. Each represents a real-world deployment condition.

## Citing

- Cite with the MyST `{cite}` role and a BibTeX key: `` {cite}`Rasch1960Book` ``.
- Key format is `LastnameYearVenue` (e.g. `Nguyen2026CVPR`): first author's last name capitalised, 4-digit year, venue shortcut in conventional casing (`NeurIPS`, `ICML`, `ICLR`, `AISTATS`, `ACL`, `EMNLP`, `TMLR`, `JMLR`, `JASA`, `Psychometrika`, …). Use `Book`, `Thesis`, `TechReport`, or `arXiv` when no peer-reviewed venue applies.
- Multiple sources in one citation are comma-separated with no spaces: `` {cite}`Embretson2000Book,Hambleton1991Book` ``.
- Place the citation at the end of the claim it supports, before the period.
- Add every cited key to [report/references.bib](../../report/references.bib). The key in `{cite}` must match the BibTeX entry key exactly.
- Do not invent keys or citations. If a source is not in `references.bib`, add the entry first.
- The bibliography renders from [report/references.md](../../report/references.md) via the `{bibliography}` directive. Do not hand-write a references list in individual chapters.

Examples:

Single citation:
> Psychometrics has known since Thorndike that test scores should be weighted by information content {cite}`Embretson2000Book`.

Multiple citations:
> This is documented across LLM benchmarks {cite}`Liang2022arXiv,Srivastava2023TMLR` and is precisely the Fisher-information argument IRT operationalises.

- End a page always with

```
## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```

## Other rules
- Do not cross references other pages. This makes maintaining very hard.
- Maximize aethstic, scannability and readability.
