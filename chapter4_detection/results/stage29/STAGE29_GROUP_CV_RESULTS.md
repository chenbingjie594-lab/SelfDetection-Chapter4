# Stage29 merged group-CV OOF results

These are recomputed after concatenating 138 out-of-fold image predictions, not fold averages.

| Model | P | R | mAP50 | mAP50-95 | AP75 | Flash AP | Black AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | .8408 | .8047 | .8061 | .3540 | .2442 | .2556 | .4523 |
| B0 | .8850 | .8031 | .8672 | .3663 | .2310 | .2964 | .4362 |
| Z0 | .8800 | .8252 | .8609 | .3785 | .2681 | .3071 | .4499 |
| A1 | .8921 | .8579 | .8649 | .3594 | .2242 | .2895 | .4293 |

A1 is -0.0069 mAP50-95 versus B0 and -0.0191 versus Z0. Its higher recall does not translate into localization-quality AP; AP75 is also lower than E0, B0, and Z0.
