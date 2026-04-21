# Writing Style

Apply these rules to reports, markdown docs and comments in notebooks.

**Audience.** Readers are colleagues, not students. They do not need the concept taught. Keep the text minimal: state what is needed, skip what is not, do not waste the reader's time.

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
- Preliminary reports longer than one screen open with a short bullet list of what they cover: one bullet per section, ten words max.

## Minimize rhetoric

Rhetoric is any phrase whose job is to shape the reader's response rather than transmit content. Cut it.

- **Signaling adverbs.** Delete *Interestingly*, *Surprisingly*, *Confusingly*, *Ironically*, *Notably*, *Importantly*, *Crucially*. If a fact is surprising, the data shows it.
- **Evaluative adjectives without a metric.** Delete *elegant*, *powerful*, *clean*, *neat*, *beautiful*, *natural*, *principled*. If the property is real, name it: "restricts the policy to in-distribution actions by construction" instead of "elegant".
- **Metaphors for technical objects.** Delete *workhorse*, *under the hood*, *secret sauce*, *holds together*, *in your hand*, *the bread and butter*. Use the literal description.
- **Rhetorical questions.** Replace *So what's the issue?* / *Why does this work?* with a declarative heading or cut.
- **Dramatising verbs.** Outside their literal meaning, avoid *shines*, *explodes*, *tanks*, *crushes*, *saves the day*. Use neutral verbs.
- **Hype qualifiers.** Delete *really*, *truly*, *fundamental*, *essential* unless load-bearing.
- **Contrastive reframes.** Avoid *It's not X, it's Y* / *X isn't just Y, it's Z* / *Not A, but B*. The structure manufactures contrast where a direct claim would do. Rewrite as the claim alone: "The model learns distributions" instead of "The model doesn't learn features, it learns distributions". Keep the contrast only when the negated half is something a reader would plausibly have assumed and the correction carries real information.

## Prefer plain words

Pick the shorter, everyday word unless the longer one carries a technical meaning the short one does not. Latinate vocabulary hides the claim behind syllables.

| Avoid | Prefer |
| --- | --- |
| contemporaneous | same-period, current, concurrent |
| utilize | use |
| leverage (as verb) | use |
| facilitate | help, enable |
| demonstrate | show |
| methodology | method |
| sufficient | enough |
| numerous | many |
| subsequently | then, later |
| approximately | about |
| aforementioned | this, above |
| in the context of | in, for |
| with respect to | for, on |

Exception: technical terms of art stay (*heteroscedastic*, *posterior*, *identifiability*). The rule targets dressed-up everyday words, not domain vocabulary.

## Motivate before formalizing

- Every non-trivial equation gets one sentence of plain-language purpose before it: what quantity we want, why a simpler approach fails.
- After a dense equation, add one sentence naming what to notice. Not a proof, a pointer.
- Name methods with descriptive labels, not bare acronyms: use `**Penalizing out-of-distribution actions (CQL)**` instead of `**CQL**`. The label carries the idea; the acronym is the handle.
- Anchor abstractions to the Alpasim / NAVSIM setting at least once per section. Name what $s_t$, $a_t$, and the reward are in the pipeline.

## Take a position

- Describe, then evaluate. Every method subsection ends with one sentence stating what it does well and where it breaks, with each claim tied to a concrete property or metric.
- Every method has a tradeoff. If the tradeoff looks absent, state which assumption makes it look absent.
- Do not hedge the verdict. "Works well when offline data has sufficient coverage" is a verdict; "may or may not work depending on the setting" is filler.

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

- End a page always with a reference block:

```
## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```

## Other rules
- Do not cross references other pages. This makes maintaining very hard.
- Maximize aethstic, scannability and readability.
