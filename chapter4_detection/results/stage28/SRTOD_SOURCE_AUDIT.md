# SR-TOD source audit

The official `RH` contains two `ConvTranspose2d(kernel=4,stride=2,padding=1)` stages, each followed by two 3×3 convolution/ReLU operations, and a 3×3 RGB sigmoid output. It consumes the first stride-4 FPN feature. DGFE hard-thresholds the mean RGB reconstruction residual, nearest-resizes the binary mask, computes channel weights with shared avg/max-pool MLP branches, and returns `x*scale*mask + x*scale`. Reconstruction and detection losses are jointly optimized. The same reconstruction/DGFE path is executed during prediction.

The source's `learnable_thresh` does not receive a useful standard gradient through `torch.sign`; tests explicitly preserve and verify this behavior.
