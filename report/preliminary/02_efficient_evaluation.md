# 2. Efficient Evaluation: Literature Research

## Overview

Large benchmarks (MMLU 14k {cite}`Hendrycks2021ICLR`, HELM {cite}`Liang2022arXiv`, Open LLM Leaderboard {cite}`Beeching2023HF`) are expensive to run at scale.

**Efficient evaluation** asks: can we recover accurate scores and rankings from a *small fraction* of items? Techniques borrow from psychometrics (IRT), information theory, and active learning.

Current best: **80–99% cost reduction at 1–3% error** — on interpolation only {cite}`Polo2024ICML,Kipnis2024arXiv,Xu2024arXiv`.

## Problems

1. **Extrapolation frontier (fundamental).** "Misses the Mark" (NeurIPS'25): *all* methods break when evaluating models stronger than the calibration pool {cite}`Zhang2025arXiv`. Random sample + Ridge often matches the fancier methods. Subset quality decays as the frontier moves.
2. **Calibration pool dependence.** Most methods need 100s–1000s of prior model evaluations {cite}`Polo2024ICML,Kipnis2024arXiv`. New benchmarks / new domains have no history. Only Scales++ {cite}`Bean2025arXiv` and SubLIME {cite}`Xu2024arXiv` dodge this.
3. **Unidimensionality assumption.** metabench's finding — 1 factor explains 79% of cross-benchmark variance — supports the assumption for current LLMs, but likely breaks as models specialize {cite}`Kipnis2024arXiv`.
4. **Rank ≠ score.** High rank correlation can hide systematic bias in absolute scores.
5. **Contamination blind spot.** If the selected subset contains training-leaked items, the compressed benchmark *amplifies* the bias.
6. **Modality gap.** Almost all work is NLP. Driving, robotics, embodied AI benchmarks are untouched.

## Conclusions

:::{important}
**Efficient evaluation is out of range for our current scale.** These methods compress benchmarks of 10³–10⁵ items. NAVSIM has **225 routes** {cite}`Dauner2024NeurIPS`; alpasim will have **~900**. A "1% subset" is 2–9 items, a meaningless amount.
:::

### Consequences

- **Don't pursue benchmark compression now.** No tinyBenchmarks {cite}`Polo2024ICML` / metabench {cite}`Kipnis2024arXiv` / DISCO-style {cite}`Rubinstein2026ICLR` work at this scale. The savings target doesn't exist.
- **Revisit only if scale grows.** 10k+ routes (e.g. long-tail log mining) or closed-loop sim dominating cost → efficient evaluation becomes relevant. Sort & Search's 1000× gains on vision benchmarks are the precedent {cite}`Prabhu2024NeurIPS`.

## Where to read more

- Full research overview: [Notion: Efficient ML Model Evaluation](https://www.notion.so/338be691ec9d81b98c12c299e4ba4bb8)
- Critical meta-analysis: [How Benchmark Prediction Misses the Mark (NeurIPS'25)](https://arxiv.org/abs/2506.07673) {cite}`Zhang2025arXiv`

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
