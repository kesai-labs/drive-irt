# Efficient Evaluation — Literature Digest

## What it is

Large benchmarks (MMLU 14k, HELM, Open LLM Leaderboard) are expensive to run at scale. **Efficient evaluation** asks: can we recover accurate scores and rankings from a **small fraction** of items? Techniques borrow from psychometrics (IRT), information theory, and active learning. Current best results: **80–99% cost reduction at 1–3% error** on interpolation.

## Methods landscape

| Family | Key idea | Representative work |
|---|---|---|
| **IRT compression** | Fit item difficulty/discrimination on a calibration pool, keep most informative items | tinyBenchmarks (ICML'24), metabench (ICLR'25) |
| **Amortized IRT** | Predict item params from text embeddings; no need to run every model | REEval (ICML'25) |
| **Disagreement-based** | Keep items where models disagree most (PDS) | DISCO (Oct'25) — 99.3% MMLU reduction |
| **Item-centric / model-free** | Cognitive-scale embeddings, no model history needed | Scales++ (Oct'25), SubLIME (ACL'25) |
| **Adaptive / RL** | Sequentially pick next item per model | Active Evaluation Acquisition (2024) |
| **Prompt-axis** | Compress over prompt templates, not items | PromptEval (NeurIPS'24) |
| **Beyond LLM** | Vision & T2I benchmarks | Sort & Search (NeurIPS'24) — 1000× on ImageNet |

## Problems

1. **Extrapolation frontier (fundamental).** "Misses the Mark" (NeurIPS'25): *all* methods break when evaluating models stronger than the calibration pool. Random sample + Ridge often matches the fancier methods. Subset quality decays as the frontier moves.
2. **Calibration pool dependence.** Most methods need 100s–1000s of prior model evaluations. New benchmarks / new domains have no history. Only Scales++ and SubLIME dodge this.
3. **Unidimensionality assumption.** metabench's finding — 1 factor explains 79% of cross-benchmark variance — supports the assumption for current LLMs, but likely breaks as models specialize.
4. **Rank ≠ score.** High rank correlation can hide systematic bias in absolute scores.
5. **Contamination blind spot.** If the selected subset contains training-leaked items, the compressed benchmark *amplifies* the bias.
6. **Modality gap.** Almost all work is NLP. Driving, robotics, embodied AI benchmarks are untouched.

## Actionable for alpasim-metric

**Bottom line: efficient evaluation is out of range for our current scale.** The methods above exist to compress benchmarks of 10³–10⁵ items. NAVSIM has **225 routes**; alpasim will have **~900 routes**. A "1% subset" is 2–9 items — meaningless. There is nothing to compress.

Consequences:

- **Don't pursue benchmark compression now.** No tinyBenchmarks / metabench / DISCO-style work on NAVSIM or alpasim at this scale. The savings target doesn't exist.
- **Revisit only if scale grows.** If alpasim expands to 10k+ routes (e.g. scenario mining from long-tail log data) or closed-loop sim dominates cost, efficient evaluation becomes relevant — Sort & Search's 1000× gains on vision benchmarks are the right precedent.
- **The useful half — IRT calibration — is still in scope.** Item difficulty/discrimination estimates are valuable for *diagnostics* (which routes discriminate, which are noisy) even when there's nothing to compress. That work lives under [ranking](02_ranking.md), not here.
- **Extrapolation frontier is moot at our scale.** The fundamental "Misses the Mark" caveat applies to compressed subsets; with 225–900 items evaluated in full, it doesn't bite.

## Where to read more

- Full research overview: [Notion — Efficient ML Model Evaluation](https://www.notion.so/338be691ec9d81b98c12c299e4ba4bb8)
- Critical meta-analysis: [How Benchmark Prediction Misses the Mark (NeurIPS'25)](https://arxiv.org/abs/2506.07673)
- Integrated tooling: EleutherAI `lm-evaluation-harness` (metabench), Stanford CRFM HELM (REEval)
