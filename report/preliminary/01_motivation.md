# Motivation

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Background

Most AV leaderboards rank drivers by **average Driving Score**. Each model runs every route, the per-route scores are averaged, and the mean defines the ranking. The computation is simple, but it collapses the evaluation to a single number.

Evaluation is also expensive. A single Bench2Drive run budgets around 96 GPUs for two hours per submission {cite}`Jia2024NeurIPS`. Not every GPU is held for the full duration, but the cost is still substantial. Schemes that extract more signal from fewer routes reduce this cost.

We propose to rank **drivers and scenarios jointly**. Route difficulty and driver ability are inferred from the same outcomes. Hard routes carry more evidence about ability than easy routes, and routes that do not separate drivers contribute little.

## Advantages of the new scheme

A joint fit changes what the ranking measures and what it reveals. The gains span core scoring, robustness, and byproducts.

**Informed scoring.**

- *Weights routes by information.* Completing a route that 95% of submissions fail is stronger evidence of ability than completing one 95% succeed on. The average weights both equally.
- *Surfaces consistency.* A model scoring 0.8 on every route and a model alternating between 1.5 and 0.1 have the same mean but different reliability. The average cannot tell them apart.
- *Reports uncertainty.* The average carries no confidence interval. Two models separated by 0.01 DS may be within run-to-run noise.

**Robustness.**

- *Route-set composition.* Under equal weighting, the average depends on the mix. Ten easy routes raise every score; ten hard routes compress them. A joint fit reweights by difficulty.
- *Model saturation.* As top models approach 1.0, a small number of differentiating routes determines the order. A single route can decide the ranking.
- *Outliers.* One failed route (say, a construction zone that no model handles) can dominate the average. One successful run on a hard route can lift a mediocre model.
- *Overfitting.* If the route set is known, teams can tune on the easy routes, which weigh equally with the hard ones. A joint fit downweights easy routes.

**Byproducts.**

- *Per-route difficulty ranking.* The joint fit produces a difficulty estimate for every route. This supports scenario mining, data distillation, and training curricula. A high-information subset also enables cheaper evaluation: a new model can be ranked against a reference pool without running every route.
- *Centralised evaluation.* Performance and ranking can only be obtained by submitting to the central leaderboard, since ability is defined relative to the driver pool. This removes a long-standing problem with decentralised evaluation, where teams compute their own numbers and circulate unofficial, error-prone, or simply wrong results in papers and reports.

## Disadvantages of the new scheme

The gains come with costs. Joint inference introduces new gaming strategies and makes published numbers depend on the contemporaneous driver pool.

**New attack surfaces.** A joint fit shifts the attack surface rather than removing it.

- *Overfit to high-information routes.* Identify the scenarios the fit treats as most discriminative and concentrate engineering there.
- *Decoy submissions.* Difficulty is inferred from the driver pool, so a team can submit weak sibling models to drive up the estimated difficulty of a target route and inflate the ability of a model that passes it. A sybil defence (per-team submission limits, one entry per model) is required.

**Published numbers are a moving target.** Average DS is a per-model quantity. It depends only on the model and the route set. A joint-fit ability is a relative quantity. Difficulty is inferred from the driver pool, so each new submission shifts the difficulty estimates used for everyone else.

Consequences:

- A model's reported ability, and its rank, can change over time even if the model and the route set do not.
- A paper that cites "ability = 0.72, rank 3" is citing a snapshot. A reviewer re-running the benchmark later will not recover the same number unless they reconstruct the original pool and fit.

The scheme therefore needs a reporting protocol. Options: refit on a fixed cadence (e.g. once a day), version the leaderboard, freeze a calibration pool that every submission is fit against.

**Harder to interpret and implement.** Average DS has two things going for it that a joint fit does not: it is trivial to explain, and it is trivial to compute.

- *Interpretability.* "Mean score over routes" is one sentence, and every reader can recompute it by hand. A joint-fit ability is a posterior mean of a latent variable whose scale depends on the pool. Selling this to reviewers, teams, and downstream consumers requires additional groundwork: what the number means, why it is better, how to read rank CIs.
- *Implementation.* The average is a one-line aggregation. A joint fit needs a model choice, a fitter (SVI or NUTS), identifiability checks, and an uncertainty pipeline, plus the serving infrastructure to refit on a cadence and expose stable snapshots.

## Conclusion

A joint fit weights routes by evidence, surfaces hard scenarios, and attaches uncertainty to ranks. The cost is a relative scale and new attack surfaces, which require a reporting protocol and sybil defences.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
