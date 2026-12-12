<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo.svg" alt="DriveIRT" width="560">
</picture>

[NavHard leaderboard](https://ln2697.github.io/navhard-leaderboard-2/) • [AlpaSim Challenge 2026](https://huggingface.co/spaces/nvidia/AlpasimE2EClosedLoopChallenge2026) • [License](LICENSE)

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1a6ed8) ![License: MIT](https://img.shields.io/badge/license-MIT-1a6ed8)

</div>

---

## What is DriveIRT?

Driving leaderboards rank policies by their average score over scenarios. DriveIRT ranks them by ability. It fits Item Response Theory, the model behind standardized tests, to the full policy × scenario score matrix, and learns how hard each scenario is along the way.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/toy_leaderboard_dark.gif">
    <img src="assets/toy_leaderboard_light.gif" alt="Three policies and three scenarios: the policy with the best average is not the most capable one" width="760">
  </picture>
</p>

---

## Why DriveIRT?

### The average counts every scenario the same

An empty highway and a jaywalker at night weigh the same in an average. A policy can climb by collecting easy points, and two policies that fail in very different places look identical.

IRT separates what the average mixes together: how good a policy is, and how hard a scenario is. On a real leaderboard this reorders the top: the entry with the best average is 14th by ability.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rank_shift_dark.png">
    <img src="assets/rank_shift_light.png" alt="Top 25 of a leaderboard: rank by average score against rank by IRT ability" width="760">
  </picture>
</p>

### The average has no error bar

A leaderboard gives first place to whoever has the highest number, however small the gap. DriveIRT puts a standard deviation on every ability, so you can see which gaps are real.

First place is often not that far ahead. Below, the error bars of 16 other entries overlap with the leader's.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/error_bars_dark.png">
    <img src="assets/error_bars_light.png" alt="Top 25 abilities with error bars: most overlap with first place" width="760">
  </picture>
</p>

### Driving scores are not test answers

Textbook IRT expects right or wrong. Driving metrics are continuous, and a collision or leaving the road wipes out the whole score, so a large share of runs score exactly zero. Cutting the scores into pass and fail throws most of the information away.

DriveIRT uses a zero-one-inflated Beta model instead. It fits the spike at zero, the spike at one, and everything in between.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/score_spikes_dark.png">
    <img src="assets/score_spikes_light.png" alt="Distribution of driving scores: a spike at zero and a broad continuous part" width="760">
  </picture>
</p>

<p align="center"><i>Figures: NAVSIM NavHard leaderboard, 115 entries × 225 scenarios.</i></p>

---

## Features

| | |
| --- | --- |
| `BetaIRT` | Zero-one-inflated Beta IRT for continuous scores in [0, 1] |
| `BinaryIRT` | 1PL and 2PL logistic IRT for pass/fail scores |
| `Bootstrap` | Standard deviations from resampling scenarios and policies |
| Elo scale | Two anchor policies pin the scale, so scores stay comparable as entries arrive |
| Missing runs | Policies evaluated on different scenario subsets share one ranking |
| GPU | A 115 × 225 leaderboard fits in about 2 s |

---

## License

[MIT](LICENSE)
