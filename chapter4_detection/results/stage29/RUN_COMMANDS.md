# Stage29 commands

Use `/mnt/sda/cbj/miniconda3/envs/yolo11/bin/python`, repository root as CWD, `PYTHONPATH=.`, and physical GPU0 through `CUDA_VISIBLE_DEVICES=0`.

Training: `python chapter4_detection/scripts/stage29_train.py --method {b0,z0,a1} --fold {0,1,2} --weights chapter4_detection/results/stage10/runs/e0_fold{F}_seed42/weights/last.pt --data chapter4_detection/results/stage10/cv_protocol/fold{F}/data.yaml --project chapter4_detection/results/stage29/runs --device 0`.

Prediction uses `export_predictions.py --images-list .../fold{F}/holdout.txt --mode full --imgsz 1536 --conf 0.001 --nms-iou 0.7`; evaluation uses `evaluate_original.py`; OOF merge, bootstrap, post-NMS and gradient audits use the four `stage29_*` scripts committed with this stage.
