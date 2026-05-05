# 4. 04_navhard_visualization

- [4. 04\_navhard\_visualization](#4-04_navhard_visualization)
  - [4.1. visualize](#41-visualize)
  - [4.2. What to Look For](#42-what-to-look-for)

How is NavHard's empirical response distribution structured? Specifically: are the zero and one masses spread uniformly across routes and planners, or do they concentrate on a few of each? This experiment loads the NavHard leaderboard and walks through summary statistics, the full-matrix heatmap, per-item / per-subject boundary rates, and Lorenz-style concentration curves that visualise how unequally the spike mass is distributed.

## 4.1. visualize

A standalone marimo notebook ([visualize.py](visualize/visualize.py)) that loads NavHard via the `navhard_leaderboard.yaml` Hydra config and produces:

- Summary statistics (mean, std, overall zero / one / interior rates, plus the standard deviation of per-item and per-subject zero / one rates as a quick concentration flag).
- Overall response histogram with the boundary spikes visible.
- Sorted response-matrix heatmap: rows are subjects sorted by row mean (best planners on top), columns are items sorted by column mean (easiest routes on left). Reveals whether high scores cluster in a corner.
- Zero-mass and one-mass binary heatmaps on the same sorted axes. A horizontal stripe means the spike is subject-driven; a vertical stripe means it's item-driven; a uniform speckle means it's scattered.
- Per-item zero and one rate histograms plus sorted bar plots, so you can read off how many items carry most of the spike mass.
- Per-subject zero and one rate histograms plus sorted bar plots, mirror of the item view.
- Joint scatter plots of per-item zero rate vs one rate, and the same for subjects.
- Lorenz-style cumulative-share curves: the bend of each curve away from the diagonal quantifies how concentrated the boundary mass is on a small fraction of items or subjects.

No fitting, no sweep; just `marimo edit experiments/04_navhard_visualization/visualize/visualize.py`.

## 4.2. What to Look For

The notebook is a diagnostic, not a model fit, so the takeaways come from inspection. Three questions to read off the plots:

1. **Is the zero spike uniform or concentrated?** If the per-item zero-rate histogram has most mass near the overall rate (~9% on standard NavHard) with a tight bell, zeros are spread roughly uniformly across routes. If there's a heavy right tail and the Lorenz curve bows hard toward the top-left, a small fraction of routes accounts for most of the zeros. The same view rotated to subjects asks the symmetric question for planners.
2. **Where does the one spike live?** The overall one rate on EPDMS variants is small but nonzero. The sorted bar plot and the heatmap together tell you whether ones are concentrated on a handful of easy routes (vertical stripe in the heatmap) or scattered across many routes solved by strong planners (upper-left corner of the heatmap).
3. **Are zeros and ones correlated at the item level?** The joint scatter plot of per-item zero rate vs one rate flags routes that act as both "easy enough to perfect" and "hard enough to crash on" simultaneously, which would indicate that route-level difficulty is multimodal rather than a single ordered scale.

Practical implications for the inflated-Beta models in `03_zero_one_inflated`:

- If the per-item zero rate is highly concentrated (Lorenz curve bows hard), per-item `pi0_n` will be data-rich on the high-mass routes and data-starved on the rest. Per-item is still the right default; just be aware the posteriors will be wide on the long tail.
- If the per-item zero rate is tightly concentrated on the diagonal of the sorted heatmap (zeros bottom-right, ones top-left), the boundary process is well aligned with ability and a graded-response (Z&L-style) parameterisation that ties inflation to theta would dominate the Ospina-Ferrari form on this dataset.
