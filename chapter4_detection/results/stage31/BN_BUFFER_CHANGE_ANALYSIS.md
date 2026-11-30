# BN buffer change analysis

For both AMP and FP32 real-batch audits, E1 and E3 Detect BN states are bit-identical after the forward, as are E2 and E4. Every layer's `num_batches_tracked` delta follows 1/2/1/2 for E1/E2/E3/E4. Running-mean and variance L2 changes are recorded per layer in the audit JSON.

Final 10-epoch checkpoint snapshots, tensor SHA256 values and raw BN arrays are stored in `diagnostics/final_state_snapshots.json`. E1/E4 have zero differing learned-parameter tensors but 18 differing BN layers; E2/E3 have the same zero/18 split. Thus the intended intervention is exact at checkpoint level. Final BN states differ, but changing update count alone does not move performance between families.
