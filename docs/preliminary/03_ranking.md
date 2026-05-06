# Meta Analysis: Ranking

```{include} ../_includes/abstracts/03_ranking.md
:parser: myst_parser.sphinx_
```

## Overview

Joint ranking targets two linked problems on the same data. Given many subjects (planners) evaluated on many items (routes), we want to reliably order the subjects by ability and the items by difficulty. As discussed in the motivation, naive averaging of the response matrix has well-known drawbacks: it weights every route equally regardless of how informative it is, gives no per-route signal, and reports no uncertainty. The fix is to model subjects and items jointly, and that joint-ranking shape is older and broader than self-driving.

Across fields, each generation picked a different slice of the design space:

- **Response type.** Pairwise match outcomes (chess, LLM arenas) versus per-item continuous or graded scores (educational tests, driving leaderboards).
- **Update mode.** Online ratings that refresh after every game (Elo, TrueSkill) versus offline batch fits over a fixed matrix (IRT, Bradley-Terry MLE).
- **Item modelling.** Subjects only (FIFA Elo, ATP points) versus joint subject-and-item (Rasch, 2PL).
- **Tournament structure.** When subjects do meet head-to-head, how those matches get scheduled: round-robin (everyone faces everyone) versus knockout brackets (lose once, you are out).

Two branches dominate the history, sitting at opposite corners of those four axes. **Educational testing** picked offline, joint, and per-item. Thurstone {cite}`Thurstone1927PsychRev` and Rasch {cite}`Rasch1960Book` had to compare students who answered different items on a fixed test with no head-to-head matches, and identifiability of ability versus item difficulty became the foundational question. The joint subject-and-item structure they built is the direct ancestor of every IRT model used today. **Chess and competitive sport** picked the opposite slice: outcomes are pairwise, subject-only, and arrive one game at a time. Arpad Elo's 1960 chess rating set the template, and almost every later online-rating scheme has been a variation on it, including Microsoft's TrueSkill for online matchmaking and FIFA's football rankings.

Machine learning revisited both branches. The 2010s reused the educational slice for ML benchmarks with models in the role of students {cite}`MartinezPlumed2019AI`. The 2020s LLM arenas swung back toward the chess slice through Chatbot Arena's Bradley-Terry fit on millions of pairwise crowd-sourced votes {cite}`Chiang2024ICML`. Each reincarnation re-imports the same identifiability problem and most of the same fixes.

Self-driving evaluation lands firmly on the educational side: continuous per-route scores, a fixed offline matrix, joint subject-and-item modelling, and no head-to-head match stream between planners. That single placement filters the field sharply. The entire pairwise branch (Thurstone's 1927 Gaussian percepts {cite}`Thurstone1927PsychRev`, Bradley-Terry's logistic match outcomes {cite}`Bradley1952Biometrika`, all the way up to Chatbot Arena's Elo-style rankings {cite}`Chiang2024ICML`) drops, since none of those models are identifiable without match pairs. The multiple-choice IRT extensions, 3PL with a guessing floor and 4PL with a slipping ceiling, drop too, since their latents have no analogue when the response is a continuous safety score on a route. What is left is a tight family of joint subject-and-item models:

| Year | Method | Short abstract |
|---|---|---|
| 1960. Rasch {cite}`Rasch1960Book` | 1PL | Joint subject-and-item logistic model with a single difficulty $b_n$ per item and a single ability $\theta_s$ per subject. Ability and difficulty live on the same scale, the *specific objectivity* property Rasch built the model around: comparisons between subjects should not depend on which items were used. |
| 1968. Birnbaum {cite}`Birnbaum1968Book` | 2PL | Adds a per-item discrimination $\alpha_n$ that scales the ability-difficulty gap before the logistic. Different items separate strong from weak with different sharpness. The 2PL chapter in Lord and Novick's 1968 volume became the founding text of modern psychometrics. |
| 2007. Noel and Dauvier {cite}`Noel2007APM` | Beta-IRT | Drops 1PL's Bernoulli for a Beta likelihood so the response can stay continuous in $(0, 1)$ instead of being binarised at a hand-picked threshold. |
| 2019. Chen et al. {cite}`Chen2019AISTATS` | $\beta^3$-IRT | Pushes the latents themselves onto $(0, 1)$ and turns discrimination into a power exponent. The mean of the resulting Beta reproduces a 2PL ICC, but the response stays continuous. |
| 2019-26. ML / LLM evaluation {cite}`MartinezPlumed2019AI,Lalor2019EMNLP,Rodriguez2021ACL,Polo2024ICML` | IRT at scale | Ports IRT to ML classifier and LLM benchmarks (models as subjects, benchmark items as items). Brings amortised and variational fitting through `py-irt` {cite}`Lalor2022arXiv`. |

## Research Insights

A few cautionary findings from neighbouring fields that any leaderboard ranker should keep in mind, regardless of which model is used.

**Leaderboard fragility.** Ranked tables look more authoritative than they really are. Goldstein and Spiegelhalter {cite}`Goldstein1996JRSSA`, working on hospital and school league tables in the 1990s, showed that many adjacent ranks were statistically indistinguishable, and small sample sizes could push the published order far from the true one. The same holds for planners: a leaderboard reported without per-rank uncertainty invites over-interpretation, regardless of which model produced it.

**Sample-size frontier.** Richer ranking models need more data, and there is a knee. Schroeders and Gnambs {cite}`Schroeders2025AMPPS` collate simulation evidence that simple subject-only models stabilise from a few dozen subjects, while joint subject-and-item models need the low hundreds before per-item parameters are identifiable. Past that knee, adding more routes helps less than adding more planners. Driving leaderboards at NAVSIM scale sit near the low end of where the richer models are stable, which is why simpler models often win cross-validation against more expressive ones.

**Multidimensionality.** A single-number ranking implicitly assumes there is one ability axis. Crișan, Tendeiro, and Meijer {cite}`Crisan2017APM` simulated what happens when the truth has two axes, say comfort and safety, but the model fits only one. The ranks themselves stay roughly right, but their reported uncertainty silently collapses, and the textbook fix of dropping misfitting routes often makes things worse, not better. "Everything looks fine on the leaderboard" is not evidence that a one-dimensional ability score captures what the planners actually differ on.

**Harness sensitivity.** The evaluation pipeline is part of the ranking. Alzahrani et al. {cite}`Alzahrani2024ACL` showed that LLM leaderboards move up to eight rank positions under purely mechanical changes to the evaluation harness: option order in multiple choice, the scoring rule, the answer-extraction regex, none of which touch the underlying model. The driving analogue is the choice of metric formula, collision threshold, and route aggregation rule: these are part of the ranking too, not external observations, and any model fit on top inherits whatever biases those choices baked in.

## References

```{bibliography}
:filter: docname in docnames
:style: unsrt
```
