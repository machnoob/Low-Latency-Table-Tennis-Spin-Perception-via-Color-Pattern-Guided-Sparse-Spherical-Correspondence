"""Fixed-shape FP32 ONNX exports for the frozen deployment networks."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile

import torch
from torch import nn

from utils.module.instance_segmentation import load_query_pattern_dot_checkpoint


class ColorCenterOnnxWrapper(nn.Module):
    """Expose only the final decoder outputs required by deployment."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor):
        output = self.model(images)
        return output.centers, output.state_logits, output.color_logits


def export_color_center(checkpoint: Path, output: Path, opset: int = 17) -> Path:
    model = load_query_pattern_dot_checkpoint(checkpoint, "cpu").eval()
    wrapper = ColorCenterOnnxWrapper(model).eval()
    example = torch.zeros(1, 3, 60, 60, dtype=torch.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    # PyTorch's fused native MHA has no legacy ONNX symbolic.  Disabling only
    # the inference fast-path keeps the exact same MHA math/weights while
    # exposing primitive matmul/softmax operators to the exporter.
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.inference_mode():
            torch.onnx.export(
                wrapper, example, output,
                input_names=["images"],
                output_names=["centers", "state_logits", "color_logits"],
                opset_version=opset,
                do_constant_folding=True,
                dynamic_axes=None,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(previous_fastpath)
    return output


def export_yolo_seg(checkpoint: Path, output: Path, opset: int = 17, imgsz: int = 1280) -> Path:
    """Use Ultralytics' official fixed-shape exporter without altering weights."""
    from ultralytics import YOLO
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="method_yolo_export_") as directory:
        temporary = Path(directory) / checkpoint.name
        shutil.copy2(checkpoint, temporary)
        exported = Path(YOLO(str(temporary)).export(
            format="onnx", imgsz=imgsz, batch=1, dynamic=False, simplify=False,
            opset=opset, nms=False, half=False, device="cpu",
        ))
        shutil.copy2(exported, output)
    return output


def write_export_metadata(path: Path, *, opset: int, yolo_imgsz: int,
                          center_checkpoint: Path, yolo_checkpoint: Path) -> None:
    path.write_text(json.dumps({
        "format": "frozen_ours_deployment_onnx_v1",
        "precision": "FP32",
        "batch_size": 1,
        "opset": opset,
        "color_center_input": [1, 3, 60, 60],
        "color_center_checkpoint": str(center_checkpoint.resolve()),
        "yolo_seg_input": [1, 3, yolo_imgsz, yolo_imgsz],
        "yolo_seg_checkpoint": str(yolo_checkpoint.resolve()),
        "preprocessing": "unchanged RGB float32 / 255; YOLO uses Ultralytics letterbox",
    }, indent=2), encoding="utf-8")


__all__ = ["ColorCenterOnnxWrapper", "export_color_center", "export_yolo_seg", "write_export_metadata"]
