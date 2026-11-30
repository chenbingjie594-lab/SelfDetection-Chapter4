# Stage31 commands

Use the existing YOLO11 environment from repository root. Core entries are:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /mnt/sda/cbj/miniconda3/envs/yolo11/bin/python chapter4_detection/scripts/stage31_bn_state_audit.py --weights chapter4_detection/results/stage10/runs/e0_fold0_seed42/weights/last.pt --images-list chapter4_detection/results/stage10/cv_protocol/fold0/train.txt --output chapter4_detection/results/stage31/diagnostics/bn_state_audit_fold0.json --device cuda:0
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /mnt/sda/cbj/miniconda3/envs/yolo11/bin/python chapter4_detection/scripts/stage31_train.py --method e3 --fold 0 --epochs 10 --weights chapter4_detection/results/stage10/runs/e0_fold0_seed42/weights/last.pt --data chapter4_detection/results/stage10/cv_protocol/fold0/data.yaml --project chapter4_detection/results/stage31/runs --device 0
PYTHONPATH=. /mnt/sda/cbj/miniconda3/envs/yolo11/bin/python chapter4_detection/scripts/stage31_bn_swap.py --e1 chapter4_detection/results/stage30/runs/z1_fold0_seed42/weights/last.pt --e2 chapter4_detection/results/stage29/runs/z0_fold0_seed42/weights/last.pt --output-dir chapter4_detection/results/stage31/bn_swaps
PYTHONPATH=. /mnt/sda/cbj/miniconda3/envs/yolo11/bin/python -m pytest chapter4_detection/tests/test_stage31_bn_state.py -q
```

E4 changes `--method e4`. Prediction/evaluation use the frozen `export_predictions.py` and `evaluate_original.py` interfaces.
