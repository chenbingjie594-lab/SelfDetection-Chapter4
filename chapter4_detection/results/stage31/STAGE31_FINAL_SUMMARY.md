# Stage31 final summary

1. Detect has 18 BN layers, and Z0 really updates each twice per batch.
2. E3 retains Z0 loss, gradients and learned-parameter trajectory while committing one BN update. E4 retains Z1 loss/trajectory while committing two.
3. Fold0 E3 reproduces E2 and E4 reproduces E1. Therefore BN update count is not the main cause of the historical difference.
4. BN cross-swaps change accuracy but do not transfer Z0's advantage in the predicted direction. BN is a consequential state, not the causal explanation sought.
5. FP32 greatly reduces E1/E2 gradient differences, while AMP produces early skipped steps and larger coordinate-wise differences. AMP + clipping + AdamW numerical trajectory remains the best supported explanation, but it does not constitute a paper innovation.
6. Z0's pooled historical gain over B0 was already statistically uncertain. Stage31 provides no reason to continue the double-forward/loss-multiplier route.

**Decision: stop the Z0 route.** Return to literature-grounded tiny-object localization/assignment approaches. Any later NWD, Alpha-IoU or related study must be a new frozen controlled experiment and cannot cite Z0 as mechanistic validation.

