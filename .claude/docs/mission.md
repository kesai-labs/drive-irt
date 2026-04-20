# Mission Overview

Development of new metrics for the **Alpasim leaderboard** to rank driving models in the Alpasim simulator, a closed-loop simulator in a 3DGS environment.

Some points to note of the competition:
- There will be two infraction types in the competition: collision and off-road. The performance aka. Driving Score of a model on a route will
be km/infraction where higher km/infraction indicates better performance.
- Since the model drives in a reconstructed environment, the further the model is away from from ground truth trajectory,
the worse the rendering quality will be.

# Why do we need another metric than average Driving Score?

See [report/preliminary/01_motivation.md](../../report/preliminary/01_motivation.md).

# Methodology

To develop the metric, we use another benchmark as proxy for tuning and validation: NAVSIMv2 challenge dataset - Pseudo-closed-loop benchmark. See [documentation of NAVSIMv2](.claude/agent_docs/navsim.md).
