# 2. Efficient Evaluation: Literature Research

## Overview

Large benchmarks are expensive to run at scale: MMLU 14k {cite}`Hendrycks2021ICLR`, HELM {cite}`Liang2022arXiv`, Open LLM Leaderboard {cite}`Beeching2023HF`.

**Efficient evaluation** asks: can we recover accurate scores and rankings from a *small fraction* of items?

Techniques borrow from three fields:

- Psychometrics (IRT).
- Information theory.
- Active learning.

**Current best**: 80 to 99% cost reduction at 1 to 3% error, on interpolation only {cite}`Polo2024ICML,Kipnis2024arXiv,Xu2024arXiv,Rubinstein2026ICLR`.

## Problems

1. **Extrapolation frontier (fundamental).** *All* methods break when evaluating models stronger than the calibration pool {cite}`Zhang2025NeurIPS`. Random sample with Ridge often matches the fancier methods. Subset quality decays as the frontier moves.
2. **Calibration pool dependence.** Most methods need 100s to 1000s of prior model evaluations {cite}`Polo2024ICML,Kipnis2024arXiv`. New benchmarks and new domains have no history. Only Scales++ {cite}`Bean2025arXiv` and SubLIME {cite}`Xu2024arXiv` dodge this.
3. **Unidimensionality assumption.** metabench finds 1 factor explains 79% of cross-benchmark variance {cite}`Kipnis2024arXiv`. This supports the assumption for current LLMs, but likely breaks as models specialize.
4. **Contamination blind spot.** If the selected subset contains training-leaked items, the compressed benchmark *amplifies* the bias.
5. **Modality gap.** Almost all work is NLP. Driving, robotics, and embodied AI benchmarks are untouched.

## Conclusions

Efficient evaluation targets benchmarks of 10³ to 10⁵ items.

- NAVSIM has **225 routes** {cite}`Cao2025CORL`.
- alpasim will have **~900 routes**.

A "1% subset" here is 2 to 9 items, a meaningless amount. Ultra-compression is out of range.

### Consequences

- **No ultra-compression.** tinyBenchmarks {cite}`Polo2024ICML`, metabench {cite}`Kipnis2024arXiv`, and DISCO-style methods {cite}`Rubinstein2026ICLR` target 80 to 99% savings. That regime doesn't apply at 900 items.
- **Modest savings still possible.** A 50% subset (≈450 routes) is plausible. Stratified sampling or IRT-weighted selection could recover full scores within a small error, while halving compute.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
