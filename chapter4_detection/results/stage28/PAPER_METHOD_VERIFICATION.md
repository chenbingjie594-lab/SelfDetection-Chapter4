# Stage28 paper-method verification

Official sources were frozen independently from the Ultralytics environment:

- SR-TOD, ECCV 2024, official repository commit `1c4d93b104450055ecbfed178e6ffbbf1aedc9f6`.
- SET, CVPR 2025, official repository commit `2ce6e65d0af61d4a8990cd6de0abe03ceecccad1`.

## SR-TOD

| Item | Paper / official intent | Official source behavior | YOLO11s adaptation |
|---|---|---|---|
| Core | RH + DGFE | RH reconstructs RGB; DGFE gates first FPN feature | Preserve both primitives |
| Input | first FPN feature | 256 channels, stride 4 | YOLO P3 is stride 8; use three rather than two 2× upsampling blocks |
| Difference | mean absolute RGB residual | `abs(reconstruction-input).sum(channel)/3` | Identical, RGB `[0,1]`, valid letterbox only |
| Filter | thresholded residual | `(sign(diff-threshold)+1)/2` | Identical hard sign |
| Enhancement | avg/max pooled channel MLP plus difference mask | `x*scale*mask + x*scale` | Identical primitive on adapted detection feature |
| Loss | reconstruction plus detection losses | configured MSE reconstruction loss | Reconstruction supervision plus YOLO detection loss |
| Train/infer | DGFE in both | same RH/difference/DGFE path | Required for SR1 |

The official threshold is declared learnable, but `torch.sign` has zero/no ordinary gradient with respect to the threshold. This reproduction does not silently replace it with a sigmoid.

## SET

| Item | Paper / official intent | Official source behavior | YOLO11s adaptation |
|---|---|---|---|
| HBS | scale-adaptive background smoothing | residual two-convolution block, kernel derived from stride | Same block on YOLO detection levels |
| Foreground | GT mask | nearest resized rectangular GT mask | Same, training only |
| API | loss-gradient feature perturbation | normalized FCOS cls/bbox/centerness gradients | normalized YOLO cls/box/DFL gradients |
| Auxiliary loss | second detection loss | original loss plus scaled SET loss (`scale=1`) | original YOLO loss plus scaled adapted loss |
| Inference | zero-cost | standard detector path, no HBS/API | identical requirement |
| Perturbation | per-level configured factor | official AiTOD uses factor `1` on all five levels | freeze before outer evaluation |

The YOLO mapping from FCOS centerness to DFL is a necessary cross-framework adaptation and is not mathematically identical to the original SET formulation.
