# Usage: python run/detect.py --images "data/images/*.png"
from __future__ import annotations
import argparse
import glob
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm
import gc

from sim2act.config import load_config
from sim2act.geometry import xyxy_to_xywh
from sim2act.io import ensure_dir
from sim2act.logging import create_logger, log_config
from sim2act.random import seed_everything
from sim2act.torch_utils import get_device
from ultralytics import RTDETR


CLASS_NAMES = ["box", "cylinder", "sphere"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run detector and log outputs")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--images", type=str, default="data/images/*.png")
    parser.add_argument("--out", type=str, default="experiments/logs/perception.jsonl")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-det", type=int, default=50)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    # Allow user to specify model checkpoint, or use most recent finetuned model by default
    parser.add_argument("--model", type=str, default=None, help="Path to RT-DETR checkpoint (.pt). If not set, uses most recent runs/detect/train*/weights/best.pt")
    return parser.parse_args()


def letterbox(image: Image.Image, size: int) -> Tuple[torch.Tensor, Dict]:
    w, h = image.size
    scale = size / max(w, h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = image.resize((new_w, new_h), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    tensor = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float() / 255.0
    meta = {
        "orig_size": (h, w),
        "scale": scale,
        "pad": (pad_x, pad_y),
        "size": size,
    }
    return tensor, meta


def postprocess(boxes: torch.Tensor, meta: Dict) -> List[List[float]]:
    pad_x, pad_y = meta["pad"]
    scale = meta["scale"]
    h, w = meta["orig_size"]
    processed = []
    for box in boxes:
        x1 = (box[0].item() - pad_x) / scale
        y1 = (box[1].item() - pad_y) / scale
        x2 = (box[2].item() - pad_x) / scale
        y2 = (box[3].item() - pad_y) / scale
        x1 = np.clip(x1, 0, w - 1)
        y1 = np.clip(y1, 0, h - 1)
        x2 = np.clip(x2, 0, w - 1)
        y2 = np.clip(y2, 0, h - 1)
        processed.append(xyxy_to_xywh([x1, y1, x2, y2]).tolist())
    return processed



def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    cfg = load_config(args.config)
    det_cfg = cfg["detector"]
    logger = create_logger("detect")
    log_config(logger, "Resolved config", cfg)
    image_paths = sorted(glob.glob(args.images))
    if not image_paths:
        raise RuntimeError(f"No images matched pattern {args.images}")
    ensure_dir(Path(args.out).parent)

    # Determine which model checkpoint to use
    if args.model is not None:
        ckpt_path = Path(args.model)
    else:
        # Find most recent runs/detect/train*/weights/best.pt
        train_dirs = sorted(Path("runs/detect").glob("train*"), key=lambda d: d.stat().st_mtime, reverse=True)
        if not train_dirs:
            raise RuntimeError("No finetuned model found in runs/detect/train*/weights/best.pt. Please train a model or specify --model.")
        ckpt_path = train_dirs[0] / "weights/best.pt"
    if not ckpt_path.exists():
        raise RuntimeError(f"Detector checkpoint not found: {ckpt_path}")
    logger.info("Using Ultralytics RT-DETR checkpoint %s", ckpt_path)
    model = RTDETR(str(ckpt_path))

    batch_size = args.batch if hasattr(args, 'batch') and args.batch is not None else 1
    results_list = []
    torch.use_deterministic_algorithms(False)
    with torch.no_grad():
        num_images = len(image_paths)
        num_batches = (num_images + batch_size - 1) // batch_size  # ensures all images are included
        for i in range(num_batches):
            start = i * batch_size
            end = min(start + batch_size, num_images)
            batch_paths = image_paths[start:end]
            results = model.predict(
                batch_paths,
                conf=args.conf,
                save=False,
                stream=True,
                imgsz=int(det_cfg["input_size"]),
                # batch=batch_size
            )
            for path, result in zip(batch_paths, results):
                results_list.append((path, result))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    with open(args.out, "w", encoding="utf-8") as fout:
        for path, result in results_list:
            objects = []
            for box, score, label in zip(result.boxes.xywh.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy()):
                label_idx = int(label)
                if label_idx >= len(CLASS_NAMES):
                    continue
                objects.append({
                    "bbox": [float(v) for v in box],
                    "score": float(score),
                    "class": CLASS_NAMES[label_idx],
                })
            rec = {
                "frame": path,
                "objects": objects,
            }
            fout.write(json.dumps(rec) + "\n")
    logger.info("Wrote %s", args.out)

    # Final cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

if __name__ == "__main__":
    main()
