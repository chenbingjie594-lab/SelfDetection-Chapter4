# API implementation audit

The implementation obtains independent gradients of YOLO box, classification, and DFL losses with respect to each P3/P4/P5 Detect input. Each is sanitized and normalized in FP32, their mean is multiplied by alpha=1, and the same Detect head computes a real second detection loss. API is training-only; inference has no auxiliary branch. This is a YOLO adaptation of SET, not the paper's FCOS loss decomposition.

`diagnostics/api_fold{0,1,2}.json` contains measured element counts, non-finite replacements, raw/normalized norms, cosine similarities, cancellation, perturbation/feature ratios, and gradient coverage. All three audited real-image batches had zero non-finite replacements. Backbone and neck had nonzero gradients in every trainable parameter tensor; Detect had 58/67 nonzero tensors (frozen/structurally unused tensors explain the remainder).
