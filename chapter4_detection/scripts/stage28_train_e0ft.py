#!/usr/bin/env python3
"""Stage28 matched extra-training control (E0-FT), Fold0 first."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--name", default="e0_ft_fold0_seed42")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--device", default="0")
    a = p.parse_args()
    run = a.project.resolve() / a.name
    if run.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {run}")
    run.mkdir(parents=True)
    common = yaml.safe_load(Path("chapter4_detection/configs/common.yaml").read_text())
    keys = ("batch", "workers", "optimizer", "lr0", "lrf", "momentum",
            "weight_decay", "warmup_epochs", "warmup_momentum", "warmup_bias_lr",
            "box", "cls", "dfl", "hsv_h", "hsv_s", "hsv_v", "translate",
            "scale", "fliplr", "mosaic", "mixup", "close_mosaic", "amp",
            "deterministic")
    kw = {k: common[k] for k in keys}
    meta = {
        "protocol": "stage28_fold0_extra_training_control_v1",
        "method": "E0-FT",
        "seed": 42,
        "epochs": a.epochs,
        "imgsz": 1536,
        "validation_during_training": False,
        "checkpoint_selection": f"last.pt_epoch{a.epochs}",
        "initialization": str(a.weights.resolve()),
        "initialization_sha256": sha256(a.weights),
        "data": str(a.data.resolve()),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
    }
    (run / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    kw.update(data=str(a.data.resolve()), epochs=a.epochs, imgsz=1536, seed=42,
              device=a.device, project=str(a.project.resolve()), name=a.name,
              exist_ok=True, pretrained=True, val=False, plots=False, patience=0,
              save=True)
    YOLO(str(a.weights.resolve())).train(**kw)
    last = run / "weights" / "last.pt"
    meta.update(completed=last.exists(), checkpoint_sha256=sha256(last) if last.exists() else None)
    (run / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
