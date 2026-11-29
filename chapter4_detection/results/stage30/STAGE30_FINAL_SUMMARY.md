# Stage30 final summary

Stage30 attributes the historical Z0 result without introducing a new detector module or loss.

1. C1 is strictly equivalent to B0 on the audited real batch and Fold0 formal predictions; reuse of B0 folds 1/2 is explicit.
2. Z1 (single forward, 2×loss) fails to reproduce Z0 and degrades pooled OOF mAP50-95 to 0.34991.
3. Z0 reaches 0.37849 versus B0 0.36631, but the source-group bootstrap CI crosses zero. It improves AP75, not AP85 consistently, and paired transitions are nearly balanced.
4. The most defensible explanation is an AMP/clipping/AdamW trajectory effect caused by the duplicate computation, not a stable localization mechanism. It must not be promoted as the chapter's core innovation.
5. If a future loss experiment is authorized, NWD is the most directly motivated tiny-box hypothesis; Alpha-IoU and Focal-EIoU are secondary controlled alternatives. Each must use the same OOF protocol and be judged at AP75–AP90, not only mAP50.

No independent test set is claimed. All conclusions are limited to the frozen three-fold real-image OOF protocol.

