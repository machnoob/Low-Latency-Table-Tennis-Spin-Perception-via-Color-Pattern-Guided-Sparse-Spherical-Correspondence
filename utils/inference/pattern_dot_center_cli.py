#!/usr/bin/env python3
"""Run Color-State Dot Detector (CSDD) inference on 60x60 ball ROIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.inference.pattern_dot_center import draw_center_detections, load_pattern_dot_center_detector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=("color_center",), default="color_center")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to CSDD checkpoint (.pt)")
    parser.add_argument("--image-dir", type=Path, required=True, help="Directory containing 60x60 PNG ball ROIs")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for JSON predictions and overlays")
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda:0")
    parser.add_argument("--score-threshold", type=float, help="Override CSDD valid-state threshold (default: 0.5)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    device = torch.device(args.device)
    model = load_pattern_dot_center_detector(args.detector, args.checkpoint, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for image_path in sorted(args.image_dir.glob("*.png")):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (60, 60):
            continue
        prediction = model.infer(image, args.score_threshold)
        payload = {
            key: None if value is None else value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in prediction.as_dict().items()
        }
        (args.output_dir / f"{image_path.stem}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        rendered = draw_center_detections(image, prediction)
        cv2.imwrite(str(args.output_dir / f"{image_path.stem}.png"), rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
