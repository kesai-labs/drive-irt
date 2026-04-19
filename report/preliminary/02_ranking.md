# 2. Ranking: Literature Research

## Overview

**Ranking** asks two linked questions: given many models evaluated on many items, how do we reliably order

- the **models** by ability (which planner is best?), and
- the **items** by difficulty (which routes discriminate planners? which are trivial or noisy?).

Two paradigms dominate:

- **Item Response Theory (IRT)** — the psychometrics tradition. Produces both model *and* item ranks jointly. Backbone of tinyBenchmarks and metabench.
- **Paired-comparison models** — Bradley–Terry, Elo, TrueSkill. Rank models only (no per-item scores). Backbone of Chatbot Arena.

For navhard (~50 models × ~225 routes, continuous EPDMS) IRT is the natural fit — we want both. But the regime is **item-rich, subject-poor** — the opposite of the 2024–2026 LLM-eval wave.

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

1. **Low-N is hostile to 2PL.** 2PL wants ≥500 subjects; 1PL works at 100–200 with Bayesian priors. At 50 models, alpasim is well below the comfort zone — robustness issues are textbook-predictable.
2. **Mean-field VI has a known failure mode.** py-irt's factorized posterior cannot capture the ability–difficulty correlation. Different seeds → different valid-but-incomparable modes.
3. **Scale indeterminacy.** IRT models are invariant to joint shifts/rescales of ability and difficulty. Every fit picks its own origin and scale unless anchored.
4. **Binarizing continuous responses loses information.** py-irt is binary-only; EPDMS is continuous. β³-IRT exists but is thinly adopted (~80 citations, original code unmaintained).
5. **Benchmark-curation methods assume large subject pools.** tinyBenchmarks, metabench, ATLAS, amortized IRT all presume 100+ subjects. None answer "what do I do with 50."
6. **Uncertainty is done badly.** Most papers report point estimates + seed spread. Proper posterior CIs (MCMC) or bootstrap CIs are rare in IRT-for-ML.

## Conclusions

:::{important}
**The paradigm is right, the implementation isn't.** IRT-style latent ranking fits 50×225 continuous EPDMS. But py-irt 2PL via mean-field Pyro SVI is a poor match for the data regime — the observed robustness issue is well-predicted by textbook psychometrics.
:::

### Fixes, in ascending effort

- **Drop to 1PL/Rasch first.** Stable at 100–200 subjects with Bayesian priors. If rankings stabilize, ship 1PL. *Low effort, high information.*
- **Swap mean-field VI for NUTS.** On 50×225, numpyro NUTS runs in seconds. ~50 LOC rewrite. Attacks the VI failure mode and gives honest posterior CIs.
- **Bootstrap over items.** Resample the 225 routes, refit, record ranks. Model-agnostic rank CIs — the Chatbot Arena pattern.
- **β³-IRT for continuous scores.** ~100 LOC in Pyro. Only if the above don't close the gap; budget implementation time.
- **Anchor items.** Pin 5–10 golden routes across runs for comparability. Not a robustness fix.
- **`mirt` as sanity baseline.** If py-irt and `mirt` disagree on ranking, trust `mirt`.

### Strategic positioning

- The **item-rich, subject-poor, continuous-response** regime is nearly unstudied.
- A clean contribution — "robust IRT-style ranking with ~50 subjects and graded scores" — would pair naturally with a NAVSIM-v3 / Bench2Drive-style release.
- **Avoid** the neural / amortized IRT line — crowded, presumes large model pools driving labs don't have.

## Where to read more

- Full research overview: [Notion: IRT and Alternatives for Ranking Small-N Models on Many Items](https://www.notion.so/347be691ec9d8191b315cb2b125ee6a0)
- Sample-size guidance: [Schroeders & Gnambs, AMPPS'25](https://journals.sagepub.com/doi/10.1177/25152459251314798)
