# Stage30 localization analysis

| Method | AP75 | AP80 | AP85 | AP90 | tiny IoU50 recall | tiny IoU75 recall |
|---|---:|---:|---:|---:|---:|---:|
| B0/C1 | 0.23099 | 0.11295 | 0.04990 | 0.00824 | 0.91954 | 0.41379 |
| Z1 | 0.24048 | 0.11648 | 0.03705 | 0.00189 | 0.87356 | 0.39080 |
| Z0 | 0.26810 | 0.12438 | 0.03542 | 0.00941 | 0.95402 | 0.42529 |

The tiny threshold is frozen as the median GT area of the evaluated real training pool (636.99 px²), not tuned on outcomes. Z0 improves AP75 and modestly improves AP80, but is worse than B0 at AP85. Paired best-same-class-box inspection finds 17 GTs moving from B0 IoU 0.50–0.75 to Z0 ≥0.75 and 16 moving in the reverse direction. Mean boundary error among IoU≥0.5 boxes changes only from 2.060 px (B0) to 2.019 px (Z0).

These post-NMS diagnostics cannot isolate TAL pre-NMS candidate assignment. They show redistribution of box quality rather than a monotonic high-IoU improvement. The full values and class AP80/AP90 are in `STAGE30_LOCALIZATION.json`.

