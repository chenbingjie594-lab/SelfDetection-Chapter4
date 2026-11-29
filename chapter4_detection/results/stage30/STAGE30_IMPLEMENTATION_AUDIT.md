# Stage30 implementation and optimizer audit

## Frozen paths

- B0 uses the stock YOLO11 detection loss once. C1 uses the same parsed custom-model path with `loss_mode=single`. Fold0 prediction metrics are identical to B0 at full stored precision, and the audited real batch has exactly equal loss, gradients and AdamW update; therefore folds 1/2 are intentionally reused from B0 rather than presented as new runs.
- Z1 uses one detection-loss computation and returns `2 * loss`. Z0 is the historical zero-perturbation SET path and computes two identical detection forwards/losses before summing them.
- All formal models start from the corresponding Stage10 E0 fold `last.pt`, train 10 epochs at 1536, batch 1, AMP on, seed 42, and select epoch-10 `last.pt`.

## Actual optimizer mechanics

Ultralytics 8.4.145 resolves `optimizer=auto` to AdamW: initial LR 0.001667, betas (0.9, 0.999), epsilon 1e-8. Parameter groups contain 87 decayed weights (weight decay 0.0005), 81 normalization weights (zero decay), and 87 biases (zero decay). Warmup is 3 epochs; accumulation interpolates from 1 toward nominal batch size 64. The scheduler is the default linear decay (`cos_lr=False`, `lrf=0.01`). AMP unscaling precedes global gradient clipping at norm 10; the scaler step/update is followed by zeroing and EMA update. No separate hidden optimizer exists in Z0.

## Real-batch equivalence result

On `blackinst_15.jpg` (two instances), B0=C1 loss is 2.093302488 and Z1=Z0 is 4.186604977. C1−B0 gradient error and update error are exactly zero. Z0/Z1 gradient cosine is 0.9999978, but their AdamW-update cosine is 0.9647453. The audited pre-clip norms are 58.1771 for B0/C1 and about 116.315 for Z1/Z0; all are clipped to 10. This demonstrates that loss scaling is mostly removed by clipping, while AMP rounding, duplicate computation and AdamW's coordinate-wise normalization can still create different trajectories.

The audit is a deterministic real-batch mechanism test, not a claim about the clipping frequency of every historical training step. Historical Z0 was not rerun merely to add telemetry. Machine-readable evidence is in `diagnostics/equivalence_fold0.json` and `diagnostics/clipping_fold0.json`.

