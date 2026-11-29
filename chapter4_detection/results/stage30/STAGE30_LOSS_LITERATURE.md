# Stage30 loss literature boundary

- [Normalized Gaussian Wasserstein Distance](https://arxiv.org/abs/2110.13389) models boxes as 2-D Gaussians and was designed because IoU is highly sensitive to pixel offsets for tiny objects. Its strongest conceptual fit here is assignment or regression stability, but the published gains are on AI-TOD-like aerial data and do not establish benefit on Plastic_Bomo.
- [Alpha-IoU](https://arxiv.org/abs/2110.13675) applies a power transform to IoU losses to reweight gradients and target different localization-accuracy regimes. Stage30 does not show a consistent AP85/AP90 gain, so there is no evidence yet for selecting an alpha from these results.
- [Focal-EIoU](https://arxiv.org/abs/2101.08158) separates overlap, center and side-length discrepancies and focuses regression on higher-quality examples. This is relevant to the measured width/height errors, but it would change the objective and requires a new controlled experiment.

No new loss was implemented in Stage30. The literature supports candidate hypotheses only; it does not retroactively explain Z0.

