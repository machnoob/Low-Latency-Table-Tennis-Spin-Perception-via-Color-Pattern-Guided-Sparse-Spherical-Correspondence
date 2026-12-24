#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deploy.model_export import export_color_center, export_yolo_seg, write_export_metadata
from utils.project import ROOT

def main() -> int:
    parser = argparse.ArgumentParser(description="Export frozen Ours deployment ONNX models")
    parser.add_argument("--center-checkpoint", type=Path, default=ROOT / "models/detector/Ours/original/checkpoints/last.pt")
    parser.add_argument("--yolo-checkpoint", type=Path, default=ROOT / "models/yolo/ball_detector/hikrobot_ball_visibility_yolo26nseg_1p5ms/weights/best.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "deploy/models")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--yolo-imgsz", type=int, default=1280)
    parser.add_argument("--skip-yolo", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    center = export_color_center(args.center_checkpoint, args.output_dir / "color_center_detector.onnx", args.opset)
    print(f"Exported Color-State Dot Detector: {center}")
    if not args.skip_yolo:
        yolo = export_yolo_seg(args.yolo_checkpoint, args.output_dir / "yolo_seg.onnx", args.opset, args.yolo_imgsz)
        print(f"Exported YOLO-seg: {yolo}")
    write_export_metadata(args.output_dir / "export_metadata.json", opset=args.opset,
                          yolo_imgsz=args.yolo_imgsz, center_checkpoint=args.center_checkpoint,
                          yolo_checkpoint=args.yolo_checkpoint)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
