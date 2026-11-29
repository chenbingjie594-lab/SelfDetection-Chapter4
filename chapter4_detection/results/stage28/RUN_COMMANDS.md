# Stage28 run commands

Use `/mnt/sda/cbj/miniconda3/envs/yolo11/bin/python`, repository root as CWD, `PYTHONPATH=.`, and physical GPU0 selected by `CUDA_VISIBLE_DEVICES=0`.

The executed entry points are:

- `chapter4_detection/scripts/stage28_train_srtod.py` for ten-epoch Fold0 RH pretraining.
- `chapter4_detection/scripts/stage28_train_e0ft.py` for the matched ten-epoch E0-FT control.
- `chapter4_detection/scripts/stage28_train_srtod_detector.py --method sr0|sr1` for SR-TOD adaptations.
- `chapter4_detection/scripts/stage28_train_set.py --method set0|set1|set2` for SET adaptations.
- `chapter4_detection/scripts/export_predictions.py --images-list chapter4_detection/results/stage10/cv_protocol/fold0/holdout.txt --mode full --imgsz 1536 --conf 0.001 --nms-iou 0.7` followed by `evaluate_original.py` for formal fixed-`last.pt` metrics.

Every run uses the Stage10 Fold0 E0 epoch-150 `last.pt` as common initialization, the Fold0 training list, seed 42, no per-epoch holdout selection, and the final epoch checkpoint.
