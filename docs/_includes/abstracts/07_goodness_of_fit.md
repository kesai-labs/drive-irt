Validating a ranking model is harder than validating a supervised learning predictor. A image classifier can be scored on a held-out test set. A ranking model has no such anchor, there is no external true ordering to compare the ranking against. The diagnostics in this section work around that gap in two layers.

1. Synthetic data with known parameters tests whether the estimator recovers the truth and whether the stated intervals cover at the stated rate.
2. Person and item fit statistics ask whether the fitted ranking actually explains the observed responses.
