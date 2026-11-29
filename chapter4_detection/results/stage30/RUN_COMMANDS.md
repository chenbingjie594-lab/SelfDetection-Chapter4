# Stage30 reproduction commands

Run from the repository root with the existing YOLO11 environment and `CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.`. The formal C1/Z1 entry point is:

```bash
/mnt/sda/cbj/miniconda3/envs/yolo11/bin/python chapter4_detection/scripts/stage30_train.py --method z1 --fold 0 --weights chapter4_detection/results/stage10/runs/e0_fold0_seed42/weights/last.pt --data chapter4_detection/results/stage10/cv_protocol/fold0/data.yaml --project chapter4_detection/results/stage30/runs --device 0
```

Replace the method/fold paths for other controls. Formal prediction uses `export_predictions.py` with `--mode full --imgsz 1536 --conf 0.001 --nms-iou 0.7`, then `evaluate_original.py`. Mechanism, localization and bootstrap entry points are `stage30_equivalence_audit.py`, `stage30_gradient_clipping_audit.py`, `stage30_localization.py`, and `stage30_bootstrap.py`. Run tests with:

```bash
PYTHONPATH=. /mnt/sda/cbj/miniconda3/envs/yolo11/bin/python -m pytest chapter4_detection/tests/test_stage30_loss_equivalence.py -q
```

