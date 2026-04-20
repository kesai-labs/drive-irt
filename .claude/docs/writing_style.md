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

## Examples

Bad:
> In order to evaluate the robustness of the planner, we designed a set of perturbations that are applied to the input observations, which include variations in lighting, weather, and sensor noise — these are representative of real-world conditions that the planner may encounter during deployment.

Good:
> We evaluate planner robustness with three input perturbations: lighting, weather, and sensor noise. Each represents a real-world deployment condition.
