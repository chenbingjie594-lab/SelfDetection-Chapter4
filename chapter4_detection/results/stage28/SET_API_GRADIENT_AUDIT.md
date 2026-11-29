# SET API gradient audit

- Source branches: YOLO box, classification, and DFL losses. DFL is the documented cross-framework substitute for FCOS centerness; the formulation is therefore an adaptation, not mathematical identity.
- Each branch gradient is obtained by `torch.autograd.grad` from the primary detection loss to each original detection feature.
- Each gradient is normalized independently, the three normalized gradients are averaged, and official configuration factor 1.0 is applied.
- For SET2, HBS is evaluated first and API noise derived from the original path is added afterward, matching official source order.
- The auxiliary feature is passed through the same Detect head and a second YOLO detection loss is added with scale 1.0.
- HBS/API and GT foreground masks run only while `model.training` is true. Evaluation and inference take the unmodified detector path.
- Attempt 1 of SET1 exposed AMP norm overflow and produced persistent NaNs. Retry1 performs norm computation in FP32 and maps non-finite half-precision gradient entries to zero before normalization. This is a numerical cross-framework safeguard; it does not change the factor, gradient source, or perturbation direction for finite gradients.
