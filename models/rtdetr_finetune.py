# Usage: python models/rtdetr_finetune.py --data data/ --epochs 4 --fp16
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List

from ultralytics import RTDETR

from sim2act.config import load_config
from sim2act.io import ensure_dir
from sim2act.logging import create_logger, log_config
from sim2act.random import seed_everything

CLASS_MAP = {"box": 0, "cylinder": 1, "sphere": 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DETR detector on synthetic data")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    det_cfg = cfg["detector"]
    if args.epochs is not None:
        det_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        det_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        det_cfg["lr"] = args.lr
    if args.num_workers is not None:
        det_cfg["num_workers"] = args.num_workers
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed_everything(cfg.get("seed", 42))

    logger = create_logger("detector")
    log_config(logger, "Resolved config", cfg)

    # Prepare Ultralytics RT-DETR training YAML
    data_root = Path(args.data)
    boxes_path = data_root / "boxes.jsonl"
    split_path = data_root / "split.json"
    if not boxes_path.exists() or not split_path.exists():
        raise FileNotFoundError("Dataset JSON files were not found")
    split = json.loads(split_path.read_text())

    # Write Ultralytics data.yaml with absolute paths and YOLO label dir
    data_yaml = data_root / "ultralytics_data.yaml"
    images_dir = (data_root / "images").resolve()
    labels_dir = (data_root / "labels").resolve()
    with open(data_yaml, "w") as f:
        f.write(f"""
train: {images_dir}
val: {images_dir}
nc: {len(CLASS_MAP)}
names: [box, cylinder, sphere]
path: {data_root.resolve()}
train_labels: {labels_dir}
val_labels: {labels_dir}
""")

    # Train RT-DETR-L using Ultralytics API
    model = RTDETR('rtdetr-l.pt')
    model.train(data=str(data_yaml), epochs=det_cfg["epochs"], imgsz=int(det_cfg["input_size"]))
    logger.info("Ultralytics RT-DETR-L training complete.")


if __name__ == "__main__":
    main()
