# BN cross-swap analysis

| Learned parameters | BN running statistics | mAP50-95 | AP75 |
|---|---|---:|---:|
| E1 | E1 | 0.381421 | 0.321870 |
| E1 | E2 | 0.356335 | 0.300733 |
| E2 | E1 | 0.391900 | 0.347113 |
| E2 | E2 | 0.389568 | 0.295723 |

Only `running_mean`, `running_var`, and `num_batches_tracked` are replaced; affine BN parameters remain with learned parameters. These artificial combinations are diagnostic, not deployable formal models.

BN statistics can materially alter predictions, but the direction is asymmetric: E2 parameters with E1 BN improve this Fold0 metric, while E1 parameters with E2 BN degrade. Combined with E3/E4, this rules out “two BN updates cause Z0's gain” as the primary explanation.

