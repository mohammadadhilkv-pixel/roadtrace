"""Train a custom pothole YOLO model for RoadTrace.

Example:
    python train_yolo.py --data dataset/data.yaml --epochs 50 --imgsz 640
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a pothole YOLO model.")
    parser.add_argument(
        "--data",
        default="dataset/data.yaml",
        help="Path to the YOLO dataset YAML.",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Base model to fine-tune.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="pothole")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        pretrained=True,
    )


if __name__ == "__main__":
    main()
