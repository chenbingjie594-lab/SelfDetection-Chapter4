# YOLO adaptation differences

- SR-TOD official RH consumes stride-4 FPN output. Stock YOLO11s Detect begins at stride 8; the adapted RH therefore requires one extra official-style upsampling stage. This is a necessary scale adaptation.
- SR-TOD's hard threshold and DGFE equations remain unchanged.
- SET FCOS centerness has no YOLO11 counterpart. The adapted API uses classification, box regression and DFL loss gradients and is explicitly not claimed mathematically identical.
- SET GT masks and auxiliary perturbations are training-only. The deployed YOLO path must not require GT.
- The current host has no functioning NVIDIA driver. CPU runs are labeled mechanism validation and cannot be reported as formal Fold0 end-to-end results.
