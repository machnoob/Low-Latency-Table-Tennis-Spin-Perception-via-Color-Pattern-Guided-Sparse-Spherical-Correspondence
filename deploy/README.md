# C++ / TensorRT Deployment

This directory provides the low-latency deployment components for **CSDD + ASSGA**:

- `cpp/assga/`: Native C++/Eigen implementation of **ASSGA** (sparse compatibility graph, one-step propagation, Hungarian assignment, Bron–Kerbosch maximal-clique enumeration with node-guided selection, and SVD pose verification).
- `cpp/temporal/`: Native C++/Eigen/LAPACK implementation of quaternion-plane RANSAC and phase-unwrapping temporal spin-rate fitting.
- `cpp/bindings/pybind_assga.cpp`: `pybind11` module (`_assga_cpp`) exposing both `assga` and `temporal_fit` to Python with the GIL released during C++ execution.
- `assga_cpp.py` & `temporal_cpp.py`: Drop-in Python adapters matching the Python matcher and temporal estimator interfaces.
- `model_export.py`: Fixed-shape FP32 ONNX export for **CSDD** (`[1, 3, 60, 60]`) and **YOLO26n-seg** (`[1, 3, 1280, 1280]`) for ONNX Runtime TensorRT FP16 execution.
- `yolo_preprocessing.py`: Single-flight pinned-host-buffer + Triton GPU kernel preprocessing for batch-1 YOLO inference.

## Build the C++ Extension

Prerequisites: CMake (>= 3.16), a C++17 compiler, Eigen3, LAPACK, and PyTorch (which provides `pybind11` headers).

```bash
bash deploy/build_assga.sh
```

Or specify a Python interpreter explicitly:

```bash
PYTHON_BIN=/path/to/python bash deploy/build_assga.sh
```

The compiled module is written to `deploy/build/python/_assga_cpp*.so` and loaded automatically by `deploy.assga_cpp` and `deploy.temporal_cpp`.

## Export ONNX Models

```bash
python experiment/deployment/export_deployment_models.py \
  --center-checkpoint /path/to/csdd.pt \
  --yolo-checkpoint /path/to/yolo26n_seg.pt \
  --output-dir deploy/models
```

Pass `--skip-yolo` to export only the CSDD model.
