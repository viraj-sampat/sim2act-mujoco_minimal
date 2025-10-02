# Convert boxes.jsonl and split.json to YOLO label .txt files for Ultralytics training
# Usage: python scripts/convert_to_yolo_labels.py --data data

import json
from pathlib import Path
import argparse

CLASS_MAP = {"box": 0, "cylinder": 1, "sphere": 2}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Path to data directory')
    args = parser.parse_args()
    data_dir = Path(args.data)
    boxes_path = data_dir / 'boxes.jsonl'
    split_path = data_dir / 'split.json'
    labels_dir = data_dir / 'labels'
    labels_dir.mkdir(exist_ok=True)

    # Load split
    with open(split_path, 'r') as f:
        split = json.load(f)
    all_frames = set(sum(split.values(), []))

    # Map frame path to split (train/val/test)
    frame_to_split = {}
    for split_name, frames in split.items():
        for frame in frames:
            frame_to_split[frame] = split_name

    # Read boxes.jsonl and write YOLO .txt files
    with open(boxes_path, 'r') as f:
        for line in f:
            rec = json.loads(line)
            frame = rec['frame']
            objects = rec.get('objects', [])
            if not objects:
                continue
            # Only process frames in split
            if frame not in all_frames:
                continue
            # Write label file
            img_path = Path(frame)
            label_path = labels_dir / (img_path.stem + '.txt')
            with open(label_path, 'w') as lf:
                for obj in objects:
                    cls = obj['class']
                    class_id = CLASS_MAP[cls]
                    cx, cy, w, h = obj['bbox']
                    # Normalize to [0,1] (assuming images are square)
                    img_size = max(img_path.stat().st_size, 1)  # fallback if needed
                    # But we know your images are all the same size, so use 384
                    img_size = 384
                    x = cx / img_size
                    y = cy / img_size
                    ww = w / img_size
                    hh = h / img_size
                    lf.write(f"{class_id} {x:.6f} {y:.6f} {ww:.6f} {hh:.6f}\n")
    print(f"YOLO label files written to {labels_dir}")

if __name__ == "__main__":
    main()
