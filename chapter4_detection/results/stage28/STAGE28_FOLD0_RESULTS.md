# Stage28 Fold0 results

All formal values below use the fixed Stage10 Fold0 holdout, `last.pt`, `imgsz=1536`, confidence 0.001, class-aware NMS IoU 0.7, and original-image coordinates. The automatically reported `best.pt` values are not used.

| Method | P | R | mAP50 | mAP50-95 | AP75 | Flash AP | Black AP | ms/original |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.8450 | 0.7533 | 0.7859 | 0.3720 | 0.2884 | 0.2302 | 0.5137 | — |
| E0-FT | 0.8599 | 0.8597 | 0.8280 | 0.3731 | 0.2213 | 0.2589 | 0.4872 | 18.22 |
| SR0 | 0.8952 | 0.8420 | 0.7962 | 0.3580 | 0.2595 | 0.2584 | 0.4575 | 40.07 |
| SR1 | 0.8458 | 0.8050 | 0.7591 | 0.3195 | 0.2168 | 0.2150 | 0.4240 | 46.07 |
| SET0 | 0.8853 | 0.8478 | 0.8270 | 0.3694 | 0.2667 | 0.2987 | 0.4402 | 18.39 |
| SET1 | 0.8888 | 0.8190 | 0.8345 | 0.3807 | 0.2599 | 0.2731 | 0.4883 | 17.21 |
| SET2 | 0.9149 | 0.8572 | 0.8308 | 0.3662 | 0.2384 | 0.2868 | 0.4456 | 18.14 |

Fold0 evidence favors API-only SET1 among the imported methods: it is +0.00765 mAP50-95 over the matched E0-FT control. This is one-fold evidence, not a final generalization claim. SR0 and SR1 do not beat E0-FT; DGFE causes the largest degradation. SET0 improves Flash AP but loses Black AP, and SET2 does not preserve SET1's gain.

The first SET1 attempt is retained as a failed run: AMP gradient-norm overflow produced persistent NaNs at epoch 2. Retry1 changes only API gradient normalization to FP32 with non-finite sanitization; the official perturbation factor remains 1.0. SET0 completed all ten training epochs but its original terminal validation entered the auxiliary path and failed; its saved `last.pt` was subsequently evaluated with the corrected training-only SET path.

No Stage28 method has yet completed three folds. Tiny recall, FPPI, background-error taxonomy, candidate coverage, reconstruction-response analysis, and CIR complementarity remain pending and must not be inferred from this table.
