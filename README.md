# Low-Latency Table-Tennis Spin Perception via Color-Pattern-Guided Sparse Spherical Correspondence

<p align="left">
  <a href="https://huggingface.co/datasets/SupHotFya/Table-Tennis-Spin-CSDD-Dataset"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-FFD21E" alt="Hugging Face Dataset"/></a>
  <img src="https://img.shields.io/badge/Journal-IET%20Cyber--Systems%20and%20Robotics-005596" alt="IET CSR"/>
</p>

Official core implementation of **CSDD + ASSGA** from the paper:

> **Low-Latency Table-Tennis Spin Perception via Color-Pattern-Guided Sparse Spherical Correspondence**  
> Guang Chen<sup>1,2,†</sup>, Jingqi Wang<sup>1,†</sup>, Fengyu Xu<sup>2</sup>, Shiqiang Zhu<sup>1</sup>, Zaixing He<sup>1,*</sup>  
> <sup>1</sup> School of Mechanical Engineering, Zhejiang University, Hangzhou, China  
> <sup>2</sup> EndlessAI.Inc, Hangzhou, China  
> *IET Cyber-Systems and Robotics* (<sup>†</sup> Equal contribution, <sup>*</sup> Corresponding author: `zaixinghe@zju.edu.cn`)

<p align="center">
  <img src="assets/fig1_pipeline.png" width="96%" alt="Robotic table-tennis spin perception pipeline"/>
</p>

## Overview

Accurate and timely spin perception is crucial for robotic table tennis, where ball spin governs both aerodynamic flight curvature and table-rebound dynamics. Rapid ball rotation and repeated surface patterns create a tight trade-off between correspondence accuracy and processing latency.

This repository releases the **core algorithm and deployment code** of our single-camera marked-ball spin perception framework:

1. **Color-State Dot Detector (CSDD)**: A lightweight query-based transformer detector operating on standardized $60\times 60$ ball ROIs that jointly predicts 2D dot centers, 4-class color posteriors (`black`, `pink`, `yellow`, `green`), and 3-class observation states (`valid`, `uncertain`, `background`), trained with a duplicate-suppression margin loss ($\mathcal{L}_{\mathrm{dup}}$).
2. **Adaptive Sparse Spherical Graph Assignment (ASSGA)**: A color-pattern-guided sparse spherical correspondence solver that prunes template candidates by predicted color, performs one-step sparse geometric graph propagation and Hungarian assignment, and triggers **Bron–Kerbosch maximal-clique refinement with node-guided selection** only when the initial assignment is ambiguous.
3. **SVD Pose Estimation & Temporal Spin Fitting**: Closed-form SVD (Wahba/Kabsch) single-frame orientation recovery followed by quaternion-plane RANSAC and direction-first phase unwrapping over a $K=7$ sliding window.
4. **Low-Latency Deployment**: Fixed-shape ONNX export for TensorRT FP16 inference together with native C++/Eigen/LAPACK (`pybind11`) implementations of ASSGA and temporal spin fitting.

---

## Method

### Marked Ball & 20-Dot Spherical Pattern

The spherical template retains SpinDOE's 20-point geometry on $\mathbb{S}^2$ and assigns four repeated colors (`black`, `pink`, `yellow`, `green`; 5 dots per color) spaced apart on the sphere to reduce correspondence ambiguity. The exact unit-sphere coordinates and color IDs (Table A1 of the paper) are provided in [`configs/spindoe_20_color.csv`](configs/spindoe_20_color.csv).

<p align="center">
  <img src="assets/fig2_marked_ball.png" width="38%" alt="Physical marked ball and perforated positioning shell"/>
</p>

### Color-State Dot Detector (CSDD)

CSDD fuses full-resolution encoder features (width 48) with stride-2 contextual features (width 96) into a position-encoded image memory $\mathbf{Z}$, decoded by 12 learned queries across 4 transformer decoder layers (4 heads, FFN width 384). Only retained `valid` queries above $\tau_{\mathrm{st}} = 0.5$ enter spherical geometric matching, excluding ambiguous boundary dots marked as `uncertain`.

<p align="center">
  <img src="assets/fig3_csdd_arch.png" width="96%" alt="CSDD architecture"/>
</p>

### Adaptive Sparse Spherical Graph Assignment (ASSGA)

ASSGA constructs an undirected geometric compatibility graph over same-color `(observation, template)` candidate pairs, runs one sparse graph-propagation step, and computes an initial Hungarian assignment. Clear frames are accepted immediately; ambiguous frames trigger maximal-clique enumeration with MAC-style node-guided clique selection and pose-conditioned verification before final SVD orientation estimation.

<p align="center">
  <img src="assets/fig4_assga_overview.png" width="96%" alt="ASSGA matching overview"/>
</p>

---

## Main Experimental Results

All timing benchmarks were measured on an Intel Core i9-14900HX CPU and NVIDIA GeForce RTX 4090 Laptop GPU (16 GB).

### 1. Synchronized Motor Evaluation (20–80 rps, 280 $K=7$ Windows)

Comparison of matchers on identical CSDD detections against synchronized encoder feedback (Table 2 in paper):

| Matcher | Valid / 280 | ME (rps) | MAE (rps) | RMSE (rps) | Time (ms/frame, Python) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GA | **280** | -0.003 | 0.114 | 0.154 | 8.761 ± 0.047 |
| SpinDOE matcher | 259 | 1.865 | 1.968 | 10.562 | 6.484 ± 0.062 |
| RANSAC | 278 | **-0.002** | 0.109 | 0.151 | 46.850 ± 0.749 |
| Color-RANSAC | **280** | -0.009 | **0.101** | **0.128** | 3.664 ± 0.009 |
| **ASSGA (Ours)** | **280** | -0.008 | **0.101** | **0.128** | **1.616 ± 0.004** |

<p align="center">
  <img src="assets/fig8_motor_errors.png" width="76%" alt="ASSGA absolute spin-rate errors at 20-80 rps"/>
</p>

<p align="center">
  <img src="assets/fig10_matcher_qualitative.png" width="94%" alt="Qualitative matcher comparison at 20-80 rps"/>
</p>

### 2. Real-Play Correspondence & Cross-Scene Fine-Tuning

Adjudicated frame-level correspondence success on human–human rallies:

| Dataset | CSDD + ASSGA (Ours) | CSDD + Color-RANSAC | SpinDOE |
| :--- | :---: | :---: | :---: |
| Original real-play recording (1,623 ROIs, before rejection) | **99.5%** (1,615/1,623) | 99.2% (1,610/1,623) | 86.8% (1,408/1,623) |
| Original real-play recording (conditional on valid poses) | **99.8%** (1,615/1,618) | **99.8%** (1,610/1,613) | 95.3% (1,394/1,463) |
| Additional recording (500 ROIs, zero-shot) | 85.2% | **89.8%** | 80.4% |
| Additional recording (500 ROIs, fine-tuned w/ 100 frames) | 97.0% | **97.4%** | 89.0% |

<p align="center">
  <img src="assets/fig11_realplay_examples.png" width="88%" alt="Real-play correspondence examples"/>
</p>

### 3. Batch-1 Streaming Latency ($K=7$, Stride 1)

Full-frame streaming update latency including YOLO26n-seg ball detection, ROI standardization, CSDD, ASSGA, and $K=7$ temporal spin fitting (Appendix Table D1):

| Stage | PyTorch / Python (ms) | TensorRT FP16 / C++ (ms) |
| :--- | :---: | :---: |
| YOLO26n-seg + ROI generation | 10.179 ± 0.153 | **4.742 ± 0.025** |
| CSDD (60×60 ROI) | 4.180 ± 0.056 | **0.761 ± 0.007** |
| ASSGA Matcher + SVD Pose | 1.730 ± 0.018 | **0.421 ± 0.006** |
| Temporal Spin Fitting ($K=7$) | 3.841 ± 0.054 | **0.537 ± 0.031** |
| **Complete Streaming Update** | 20.105 ± 0.182 | **6.503 ± 0.054** |

---

## Repository Structure

Only the main program source code is committed in this repository (datasets, calibration files, annotation tools, and trained checkpoints are excluded).

```text
.
├── assets/                          # Paper figures used in this README
├── configs/
│   ├── assga_paper.yaml             # Frozen paper ASSGA operating configuration
│   └── spindoe_20_color.csv         # 20-point 4-color spherical template (Table A1)
├── deploy/
│   ├── cpp/                         # C++17 / Eigen / LAPACK / pybind11 ASSGA & temporal fitting
│   │   ├── assga/                   # Native maximal-clique ASSGA implementation
│   │   ├── temporal/                # Native quaternion-plane RANSAC & phase unwrapping
│   │   ├── bindings/                # pybind11 module (_assga_cpp)
│   │   └── CMakeLists.txt
│   ├── assga_cpp.py                 # Python adapter for C++ ASSGA
│   ├── temporal_cpp.py              # Python adapter for C++ temporal spin estimator
│   ├── model_export.py              # Fixed-shape FP32 ONNX exporter (CSDD & YOLO26n-seg)
│   ├── yolo_preprocessing.py        # Pinned-buffer + Triton GPU batch-1 YOLO preprocessor
│   └── build_assga.sh               # Build script for _assga_cpp
├── experiment/                      # Clean CLI entry points
│   ├── template/prepare_template.py # Compile template CSV -> .npz
│   ├── training/train_query_pattern_dot_center.py
│   ├── inference/
│   │   ├── infer_pattern_dot_center.py  # 60x60 ROI CSDD dot detection
│   │   ├── infer_video.py               # Real-play ROI sequence spin inference
│   │   └── infer_rotation_video.py      # Motor/rotation ROI group spin inference
│   └── deployment/export_deployment_models.py
└── utils/                           # Core library implementation
    ├── module/
    │   ├── instance_segmentation/   # CSDD (QueryPatternDotCenterDetector)
    │   ├── matching/                # ASSGA (+ GA / SpinDOE / RANSAC / Color-RANSAC)
    │   ├── pose/                    # SVD Wahba pose estimation & validation
    │   └── vision/                  # Ball ROI standardization
    ├── inference/                   # Frame matching, temporal spin fitting, CLIs
    ├── training/                    # CSDD PyTorch Lightning training workflow
    ├── dataset/                     # Center-dot PyTorch Dataset & schema validator
    ├── math/                        # Sphere lifting, SO(3), geodesic distances
    ├── io/                          # Template serialization & camera timing
    ├── template/                    # Template preparation
    ├── deployment/                  # Model export CLI
    └── visualization/               # Matching, pose, and projection overlays
```

---

## Installation

### 1. Python Environment

Python >= 3.8 with PyTorch (matching your local CUDA version) is recommended:

```bash
pip install -r requirements.txt
```

### 2. Optional: Build the C++ ASSGA & Temporal Fitting Extension

To enable the native C++/Eigen/LAPACK backend (`deploy.assga_cpp` and `deploy.temporal_cpp`), ensure CMake (>= 3.16), a C++17 compiler, Eigen3, and LAPACK are installed, then run:

```bash
bash deploy/build_assga.sh
```

See [`deploy/README.md`](deploy/README.md) for details.

---

## Dataset

The manually annotated $60 \times 60$ ball-ROI datasets are publicly hosted on Hugging Face:

- **Hugging Face Dataset**: [SupHotFya/Table-Tennis-Spin-CSDD-Dataset](https://huggingface.co/datasets/SupHotFya/Table-Tennis-Spin-CSDD-Dataset)
  - `csdd_annotated_2500.zip`: 2,500 annotated real-play ROIs (`train`: 2,000 [A/B/C], `val`: 250 [D], `test`: 250 [E/F], 17,713 dots across `valid`/`uncertain` states and 4 colors).
  - `ood_finetune_100.zip`: 100 annotated ROIs from the additional recording (different lighting and new marked ball) for cross-scene fine-tuning.

Download and extract into `data/`:

```bash
hf download SupHotFya/Table-Tennis-Spin-CSDD-Dataset --repo-type dataset --local-dir data/hf_download
unzip data/hf_download/csdd_annotated_2500.zip -d data/
unzip data/hf_download/ood_finetune_100.zip -d data/
```

---

## Quick Start

### 1. Build the Spherical Template (`.npz`)

Compile the 20-point 4-color spherical pattern definition into the runtime `.npz` template:

```bash
python experiment/template/prepare_template.py \
  --input configs/spindoe_20_color.csv \
  --output data/templates/spindoe_20_color.npz \
  --num-points 20 --num-colors 4 --knn 4
```

### 2. Train or Fine-Tune CSDD

**Train from scratch (paper defaults: 100 epochs, AdamW, lr `1e-3`, batch size 16):**

```bash
python experiment/training/train_query_pattern_dot_center.py \
  --train data/csdd_annotated_2500/train.json \
  --val data/csdd_annotated_2500/val.json \
  --session-manifest data/csdd_annotated_2500/session_split.json \
  --output models/csdd_run \
  --accelerator gpu --devices 1
```

**Fine-tune on the additional scene (100 annotated ROIs, 30 epochs, lr `1e-4`, no warmup):**

```bash
python experiment/training/train_query_pattern_dot_center.py \
  --train data/ood_finetune_100/train.json \
  --init-checkpoint models/csdd_run/checkpoints/last.pt \
  --output models/csdd_ood_finetuned \
  --epochs 30 --learning-rate 1e-4 --warmup-epochs 0 \
  --accelerator gpu --devices 1
```

### 3. Run Inference

**Single / directory of 60×60 ball ROIs (CSDD only):**

```bash
python experiment/inference/infer_pattern_dot_center.py \
  --checkpoint /path/to/csdd.pt \
  --image-dir /path/to/rois \
  --output-dir outputs/csdd_preview \
  --device cuda:0
```

**ROI sequence spin estimation (CSDD + ASSGA + SVD Pose + Temporal Fitting):**

```bash
python experiment/inference/infer_video.py \
  --config configs/assga_paper.yaml \
  --matcher assga \
  --device cuda:0 \
  --output-dir outputs/spin_results
```

**Motor / fixed-ball sequence spin estimation:**

```bash
python experiment/inference/infer_rotation_video.py \
  --config configs/assga_paper.yaml \
  --matcher assga \
  --group-dir /path/to/motor_groups \
  --checkpoint /path/to/csdd.pt \
  --template data/templates/spindoe_20_color.npz \
  --output-dir outputs/motor_results
```

### 4. Export ONNX Models for TensorRT FP16 Deployment

```bash
python experiment/deployment/export_deployment_models.py \
  --center-checkpoint /path/to/csdd.pt \
  --yolo-checkpoint /path/to/yolo26n_seg.pt \
  --output-dir deploy/models
```

---

## Citation

If you find this work or code useful for your research, please cite:

```bibtex
@article{chen2026lowlatency,
  title   = {Low-Latency Table-Tennis Spin Perception via Color-Pattern-Guided Sparse Spherical Correspondence},
  author  = {Chen, Guang and Wang, Jingqi and Xu, Fengyu and Zhu, Shiqiang and He, Zaixing},
  journal = {IET Cyber-Systems and Robotics},
  year    = {2026}
}
```
