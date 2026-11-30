# BN forward audit

YOLO11s Detect (`model.23`) contains **18 BatchNorm2d layers**: two Conv-BN blocks in each of the box and classification towers at P3/P4/P5. All have momentum 0.03, `track_running_stats=true`, and are in training mode during the audit.

Real Fold0 batch hooks measured one call/update per layer for E1, two for E2, two calls but one committed update for E3, and two for E4. E3 restores `running_mean`, `running_var`, and `num_batches_tracked` through buffer data views, so the second computation graph remains valid. E4's second call runs under `no_grad`; it changes running state but creates no loss or gradient.

The only 54 changed buffer entries attributable to the extra call are the 18 Detect BN layers × three running buffers. No learned parameter changes before optimizer step. Full inventory and deltas are in `diagnostics/bn_state_audit_fold0.json`.

