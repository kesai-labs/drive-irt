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

We propose a scheme that jointly infers route difficulty and driver ability from the same set of outcomes. Each route's contribution to a driver's score is weighted by how much it discriminates between drivers, so trivial and near-impossible routes carry less weight than the ones that actually separate the field. The output is a ranking with confidence intervals rather than a point estimate: a clear winner when the evidence supports one, a tie when it does not.

Note that the standard deviation of DS and the uncertainty on ability are different quantities. Seed variance measures how much a driver's DS moves across retraining or re-rollout: a property of the driver. Ability uncertainty measures how well the route set pins down the driver's position in the ranking: a property of the benchmark. The two are orthogonal. A perfectly deterministic driver has zero seed variance but can still have a wide ability interval if the route set does not separate it from its neighbors. This work concentrates on the second.

## Advantages

**Rarity Carries Weight.**

Passing a route that 95% of the pool fails is stronger evidence of ability than passing one that 95% succeed on. Under Average DS, pushing from 90 to 100 on a route most teams already clear is the easiest way to raise the score: 10 mean points for modest work. Under information-weighted scoring, that same gain barely moves the rank, while pushing from 40 to 50 on a route most teams fail moves it much more. The incentive for participating teams shifts accordingly.

**Data-Driven Benchmark Design.**

Benchmark design today runs on designer intuition and qualitative inspection of rollout videos: which scenarios might trip models up, which routes do feel redundant. Joint inference gives concrete numbers to operate on, per-route difficulty, discrimination, and a confidence interval on each, so the same decisions can be made against measured quantities rather than qualitative impressions. Routes can then be added, pruned, or replaced with numbers attached to each decision.

**Computational Efficiency.**

Running the full suite on every submission is wasteful when most routes carry little information about the rank. With fitted per-route difficulty, a submission can be validated on a high-information subset, say 450 routes out of 900, and reach the same rank confidence at a fraction of the compute. The saving grows as the suite grows, since the informative subset stays small.

## Disadvantages

**Moving Baseline.**

Ability is relative to the current pool. A model's score can shift when new, stronger models are submitted. This hurts paper publications: a number cited during review can be wrong by camera-ready, and reviewers cannot reproduce the ranking against a moving scale. Freezing a calibration pool or publishing versioned snapshots gives researchers a stable score to cite.

**Sybil Attacks.**

Difficulty is inferred from the pool, so a team could submit poor decoy models to inflate the apparent difficulty of a specific route and make their primary model's success look stronger. Submission limits and per-team verification keep the reference pool clean.

**Interpretability.**

Average DS can be computed by hand. An inferred ability score is a fitted value and less intuitive. The estimator also carries hyperparameters (priors, link function, parametric form), and different choices can reshuffle the ranking.

## Conclusions

Item response theory has scored tests by information content for decades {cite}`Embretson2000Book`, and LLM leaderboards now report ranks with bootstrap intervals {cite}`Chiang2024ICML`. AV benchmarks have not adopted either. This work brings both across: a joint difficulty-ability model for the weighting, and rank intervals for the uncertainty.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
