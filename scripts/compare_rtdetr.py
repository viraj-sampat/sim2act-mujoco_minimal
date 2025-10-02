from ultralytics import RTDETR
import argparse
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/ultralytics_data.yaml")
    parser.add_argument("--imgsz", type=int, default=384)
    parser.add_argument("--finetuned", type=str, default=None)
    args = parser.parse_args()


    # Find most recent 'runs/detect/train*' folder if --finetuned not given
    if args.finetuned is None:
        train_dirs = sorted(Path("runs/detect").glob("train*"), key=os.path.getmtime, reverse=True)
        if not train_dirs:
            raise FileNotFoundError("No finetuned model found in runs/detect/train*/weights/best.pt")
        args.finetuned = str(train_dirs[0] / "weights/best.pt")
        print(f"Using most recent finetuned model: {args.finetuned}")

    print("Evaluating pretrained RT-DETR-L...")
    pretrained = RTDETR('rtdetr-l.pt')
    pretrained_metrics = pretrained.val(data=args.data, imgsz=args.imgsz)
    print("Pretrained metrics:", pretrained_metrics)
    if hasattr(pretrained_metrics, 'box') and hasattr(pretrained_metrics.box, 'map50-95'):
        print(f"Pretrained overall mAP: {pretrained_metrics.box['map50-95']:.4f}")
    elif isinstance(pretrained_metrics, dict) and 'metrics/mAP_50-95(B)' in pretrained_metrics:
        print(f"Pretrained overall mAP: {pretrained_metrics['metrics/mAP_50-95(B)']:.4f}")

    print("Evaluating finetuned RT-DETR-L...")
    finetuned = RTDETR(args.finetuned)
    finetuned_metrics = finetuned.val(data=args.data, imgsz=args.imgsz)
    print("Finetuned metrics:", finetuned_metrics)
    if hasattr(finetuned_metrics, 'box') and hasattr(finetuned_metrics.box, 'map50-95'):
        print(f"Finetuned overall mAP: {finetuned_metrics.box['map50-95']:.4f}")
    elif isinstance(finetuned_metrics, dict) and 'metrics/mAP_50-95(B)' in finetuned_metrics:
        print(f"Finetuned overall mAP: {finetuned_metrics['metrics/mAP_50-95(B)']:.4f}")

if __name__ == "__main__":
    main()