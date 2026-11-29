# Stage30 controlled results

All values below are source-group-isolated 3-fold OOF metrics over 138 real images. C1 is the verified B0 reuse. Values in parentheses are the mean ± sample SD of the three fold metrics; OOF pooled AP is the primary result.

| Method | P | R | mAP50 | mAP50-95 | AP75 | Flash AP | Black AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 / C1 | 0.88497 | 0.80309 | 0.86719 | 0.36631 | 0.23099 | 0.29644 | 0.43618 |
| Z1: one forward, 2×loss | 0.83808 | 0.77344 | 0.81370 | 0.34991 | 0.24048 | 0.29421 | 0.40561 |
| Z0: two identical forwards | 0.87997 | 0.82517 | 0.86086 | 0.37849 | 0.26810 | 0.30710 | 0.44987 |

Fold mean ± SD for mAP50-95: B0/C1 0.38039 ± 0.01029; Z1 0.36457 ± 0.01705; Z0 0.39330 ± 0.00465. Fold mean is not substituted for pooled OOF AP.

Source-group bootstrap (137 groups, 5000 repeats):

- Z1−B0 mAP50-95: −0.01760, 95% CI [−0.04178, 0.00581]. Its mAP50 loss is clearly negative: −0.05506 [−0.09947, −0.01606].
- Z0−Z1 mAP50-95: +0.02890 [0.00460, 0.05368].
- Z0−B0 mAP50-95: +0.01131 [−0.00646, 0.02842]; this remains statistically uncertain.

Therefore plain loss scaling does not reproduce Z0. Z0 is better than Z1, but its improvement over B0 is not stable enough to claim a validated mechanism.

