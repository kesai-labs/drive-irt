# Ranking: Literature Research

## What it is

Given `N` subjects (models, drivers) × `M` items (routes, scenarios), produce a **ranking** of subjects and optionally a **difficulty score** per item. Two paradigms:

- **IRT (Item Response Theory)** — latent-trait models factor the response matrix into subject ability θ and item parameters (difficulty `b`, discrimination `a`). 1PL/Rasch, 2PL, 3PL, 4PL. Continuous-response variant: β³-IRT.
- **Paired-comparison models** — Bradley–Terry, Plackett–Luce, Elo, TrueSkill. Rank from who-beats-whom, no latent ability axis. Backbone of Chatbot Arena.

For alpasim-metric (**~50 models × ~225 routes, continuous EPDMS**), the paradigm is IRT, but the regime is **item-rich, subject-poor** — the opposite of the 2024–2026 LLM-eval wave.

## Methods landscape

| Family | Representative work | Notes |
|---|---|---|
| **Classical IRT** | Rasch (1960), Birnbaum (1968), R `mirt` | 30 years of psychometric engineering, MMLE + hierarchical Bayes |
| **Paired-comparison** | Bradley–Terry, Plackett–Luce, TrueSkill (NeurIPS'07) | No identifiability pain; bootstrap CIs; Chatbot Arena default |
| **IRT for ML eval** | py-irt (EMNLP'19), Martínez-Plumed (AI'19), Rodriguez (ACL'21) | First Python toolkits; binary-response only |
| **Continuous-response IRT** | β³-IRT (AISTATS'19) | Beta likelihood on (0,1) — matches EPDMS directly |
| **LLM-wave IRT** | tinyBenchmarks, metabench, PSN-IRT, ATLAS, amortized IRT | All assume *many* subjects (100s–1000s) |
| **Scalable / neural IRT** | Frick coresets (AISTATS'24), IrtNet, PSN-IRT | Amortize per-item inference via NN |
| **Solvers** | py-irt (Pyro SVI), R `mirt`, numpyro NUTS, `choix`, Evalica (Rust) | numpyro ~10–100× faster than Stan for NUTS |

## Problems

1. **Low-N-subjects is hostile to 2PL.** Schroeders & Gnambs (2025): 2PL MLE wants ≥500 subjects; 1PL/Rasch works at 100–200 with Bayesian priors. **50 subjects is below the comfort zone** — alpasim's observed robustness issues are exactly what theory predicts.
2. **Mean-field VI has a known failure mode.** py-irt's default factorizes `q(θ, b, a) = q(θ)·q(b)·q(a)`, but the true posterior has strong θ↔b correlation (shift θ up and b up → same likelihood). Different seeds → different valid-but-incomparable modes.
3. **Scale indeterminacy.** `σ(a·(θ − b))` is invariant to shifting θ and b by the same constant, or rescaling (θ, 1/a). Every fit picks its own origin/scale without anchoring.
4. **Binarizing continuous responses throws away information.** py-irt is binary-only; EPDMS ∈ [0, 1]. Thresholding homogenizes items and costs signal. β³-IRT exists but is thinly adopted (~80 citations, original TF1 code unmaintained).
5. **Benchmark-curation methods assume large subject pools.** tinyBenchmarks, metabench, ATLAS, amortized IRT all presume 100+ calibration subjects. None answer "what do I do with 50."
6. **Uncertainty is usually done badly.** Most papers report point estimates + seed-spread. Proper posterior CIs (MCMC) or bootstrap CIs are rare in IRT-for-ML. "How Reliable is LM Micro-Benchmarking?" (arXiv 2510.08730) shows reported confidence is routinely overstated.

## Actionable for alpasim-metric

**Attacking the 2PL robustness issue**, in ascending effort:

1. **Drop to 1PL/Rasch first.** Stable at 100–200 subjects with Bayesian priors. Run it, compare seed-spread histograms. If rankings stabilize, ship 1PL and keep 2PL exploratory. **Low effort, high information.**
2. **Replace mean-field VI with NUTS.** On 50×225, numpyro NUTS finishes in seconds. ~50 LOC rewrite. Directly attacks the θ↔b correlation failure and gives honest posterior CIs.
3. **Bootstrap over items.** B=500 resamples of the 225 routes, refit, record ranks. Model-agnostic rank CIs. This is the Chatbot Arena pattern.
4. **β³-IRT for continuous scores.** ~100 LOC in Pyro; Chen's repo as reference. Do this only if (1)+(2) don't fully close the gap. Budget implementation time — you'll maintain it yourself.
5. **Anchor items.** py-irt v0.7 supports pinning `(b, a)` for 5–10 golden routes across runs. Comparability fix, not a robustness fix.
6. **`mirt` as sanity baseline.** If py-irt and `mirt` disagree on ranking, trust `mirt`.

**Strategic positioning.** The **item-rich, subject-poor, continuous-response** regime is nearly unstudied. A clean methodological contribution — "robust IRT-style ranking with ~50 subjects and graded scores" — is a natural companion paper to a future NAVSIM-v3 / Bench2Drive-style release. **Avoid** the neural/amortized IRT line — crowded and presumes large model pools that driving labs don't have.

## Where to read more

- Full research overview: [Notion — IRT and Alternatives for Ranking Small-N Models on Many Items](https://www.notion.so/347be691ec9d8191b315cb2b125ee6a0)
- Sample-size guidance: [Schroeders & Gnambs, AMPPS'25](https://journals.sagepub.com/doi/10.1177/25152459251314798)
- Continuous-response IRT: [Chen et al., β³-IRT (AISTATS'19)](https://arxiv.org/abs/1903.04016), [code](https://github.com/yc14600/beta3_IRT)
- Paired-comparison gold standard: [Chatbot Arena (ICML'24)](https://arxiv.org/abs/2403.04132), [Evalica](https://arxiv.org/abs/2412.11314)
- Critical on uncertainty: [How Reliable is LM Micro-Benchmarking? (arXiv 2510.08730)](https://arxiv.org/abs/2510.08730)
