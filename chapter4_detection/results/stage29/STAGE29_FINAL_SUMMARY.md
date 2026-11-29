# Stage29 final summary

SET-API does not pass three-fold validation. A1 is below B0 (-.0069 mAP50-95) and Z0 (-.0191), and A1-Z0 source-group bootstrap is -0.01924 with 95% CI [-0.03711, -0.00198]. Fold directions are inconsistent. The improvement seen on Stage28 Fold0 was not stable and cannot be attributed to adversarial perturbation.

The perturbation mainly raises recall/mAP50 behavior but degrades high-IoU localization: A1 AP75 .2242 is below E0 .2442, B0 .2310, and Z0 .2681. Flash and Black AP50-95 both trail Z0. Background FPPI rises to .0652, while B0 has the best Recall@FPPI<=.1. Actual gradient audits show valid finite P3 gradients, but coarse P4/P5 box/DFL signals are often effectively zero, leaving a classification-dominated perturbation.

Decision: this is frozen situation B/C/D/E evidence. Stop developing API perturbation as the second innovation direction. Z0 indicates auxiliary supervision/gradient scaling deserves interpretation as a control, not a new claimed module. CIR combination is not justified. Future work should prioritize mechanisms that preserve/regress precise tiny boundaries while explicitly controlling background false positives, evaluated with group OOF and an eventual independent test set.

Limitations: all data remain repeatedly inspected development evidence; no independent test set exists. Training-wide gradient telemetry, epoch/class-conditioned perturbation statistics, tiny/low-contrast subgroup bootstrap, and uniform pre-NMS A/B/C/E traces were not completed, so those mechanisms are not claimed.
