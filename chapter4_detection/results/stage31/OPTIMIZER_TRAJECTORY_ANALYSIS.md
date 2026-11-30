# Optimizer trajectory analysis

The one-epoch pre-audit covered 92 mini-batches but only one accumulated optimizer update, so it was not used for the trajectory conclusion. The replacement 3-epoch experiment generated 12 optimizer-step calls per method.

At every recorded step E2 and E3 have identical pre-clip norm, clip coefficient, scaler behavior and update norm. E1 and E4 are likewise identical. This verifies that restoring/adding BN running updates does not perturb learned-parameter trajectories. Differences between the E1/E4 and E2/E3 families arise from duplicated numerical computation interacting with AMP, clipping and AdamW, not BN running statistics.

Raw telemetry is under `trajectory_runs/*/optimizer_telemetry.json`. EMA follows the same learned-parameter update call in all methods; no alternative EMA rule is used.

