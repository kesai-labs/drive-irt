# Motivation

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Background

Virtually all contemporaneous AV leaderboards rank drivers by Average Driving Score (DS), treating every route as an equal unit of information. This hides several flaws:

**Fixed Weighting.** Average DS treats every route as equally informative. Passing a route 95% of the pool clears counts the same as passing a route 95% of the pool fails, so discriminative evidence is diluted by trivial routes.

**No Rank Uncertainty.** Rank is reported as fact. A 0.5 DS gap between ranks 1 and 2 can flip under a fresh draw of routes, but the point estimate hides it. LLM evaluation moved to bootstrap intervals on rank for this reason {cite}`Chiang2024ICML`.

We propose a scheme that infers route difficulty and driver ability jointly. Results are weighted by information content, and rank uncertainty is reported explicitly.

Note that the standard deviation of DS and the uncertainty on ability are different quantities. Seed variance measures how much a driver's DS moves across retraining or re-rollout: a property of the driver. Ability uncertainty measures how well the route set pins down the driver's position in the ranking: a property of the benchmark. The two are orthogonal. A perfectly deterministic driver has zero seed variance but can still have a wide ability interval if the route set does not separate it from its neighbors. This work concentrates on the second.

## Advantages

**Information-Based Weighting.**

Routes that separate models get more weight. Passing a route that 95% of the pool fails is stronger evidence of ability than passing one that 95% succeed on.

**Model-Driven Data Diagnostic.**

Joint inference produces per-route difficulty and per-driver ability, each with a confidence interval. Benchmark designers see which routes discriminate, which saturate, and which are too noisy to rank drivers.

**Computational Efficiency.**

Per-route difficulty enables scenario mining. Instead of running the full suite, models can be validated on a high-information subset of routes and reach a statistically significant rank at lower cost.

**Top-End Discrimination.**

Top drivers usually differ on only a handful of routes, so with a small or ceiling-heavy route set the rank between them swings with the sample: a different draw produces a different order. Average DS still reports a single rank regardless. Information weighting concentrates the signal on routes that actually separate the top, and the rank interval widens to report a tie when the evidence is too thin to call one winner.

**Consistency-Aware Scoring.**

A driver scoring 0.8 km/infraction on every route and one alternating between 1.5 and 0.1 share the same mean but not the same reliability. Modelling per-route outcomes preserves the distinction between routes a driver clears consistently and routes that are coin flips.

## Disadvantages

**Moving Baseline.**

Ability is relative to the current pool. A model's score can shift when new, stronger models are submitted.

Mitigation: freeze a calibration pool or version snapshots so researchers can cite a stable score in papers.

**Sybil Attacks.**

Difficulty is inferred from the pool. A team could submit poor decoy models to inflate the apparent difficulty of a specific route and make their primary model's success look stronger.

Mitigation: enforce submission limits and per-team verification to protect the reference pool.

**Interpretability.**

Average DS can be computed by hand. An inferred ability score is a fitted value and less intuitive. The leaderboard must visualise why a model is ranked where it is, tying the rank to the difficulty of the routes it cleared.

## Conclusions

The statistical machinery already exists. Item response theory {cite}`Embretson2000Book` has scored tests by item informativeness for six decades, and bootstrap rank intervals {cite}`Chiang2024ICML` replaced point estimates in LLM arenas. The contribution here is the transfer to AV leaderboards, not the theory.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
