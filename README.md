# Real-Time AI 3D Reconstruction Pipeline

> Holographic body scanning · AI 3D avatar generation · Real-time digital twin · Iron Man style visualization

A complete, modular Python system that uses **OpenCV + MediaPipe + YOLOv8 + MiDaS + Open3D** to convert any webcam feed into an interactive, separated 3D model in real-time.

---

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Folder Structure](#folder-structure)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Pipeline Stages (Technical Deep Dive)](#pipeline-stages)
6. [Mathematical Foundations](#mathematical-foundations)
7. [GPU Optimization](#gpu-optimization)
8. [Real-Time Performance Techniques](#real-time-performance-techniques)
9. [Advanced Extensions](#advanced-extensions)
10. [Exporting 3D Models](#exporting-3d-models)
11. [Research Publication Guide](#research-publication-guide)
12. [Keyboard Controls](#keyboard-controls)
13. [Troubleshooting](#troubleshooting)

---

## Architecture Overview

```
[Webcam] → [Pose Estimation] → [Segmentation] → [Depth Est.] → [Point Cloud] → [Mesh] → [Render]
    ↑                                                                                        ↓
    └──────────────────────── real-time loop @ 30 fps ───────────────────────────────────────┘
```

**Three-thread design:**
- **Thread 1 (capture):** webcam → frame queue
- **Thread 2 (processing):** stages 2–6 → result queue
- **Thread 3 (main):** stage 7 rendering (GUI must run on main thread)

---

## Folder Structure

```
realtime_3d_reconstruction/
│
├── src/
│   ├── pipeline.py              # Main orchestrator (start here)
│   ├── capture/
│   │   └── webcam.py            # Stage 1: Threaded webcam capture
│   ├── pose/
│   │   └── mediapipe_pose.py    # Stage 2: MediaPipe Holistic (body+hands+face)
│   ├── segmentation/
│   │   └── yolo_sam.py          # Stage 3: YOLOv8-seg + optional SAM
│   ├── depth/
│   │   └── midas_depth.py       # Stage 4: MiDaS depth estimation + scale align
│   ├── pointcloud/
│   │   └── generator.py         # Stage 5: RGBD → 3D point cloud
│   ├── mesh/
│   │   └── reconstructor.py     # Stage 6: Poisson / BPA mesh reconstruction
│   ├── render/
│   │   └── visualizer.py        # Stage 7: OpenCV HUD + Open3D 3D viewer
│   └── utils/
│       ├── fps_counter.py
│       └── gpu_utils.py
│
├── models/                      # Downloaded model weights (.pt, .pth)
├── output/
│   ├── meshes/                  # Reconstructed mesh files
│   ├── pointclouds/             # Saved .ply point clouds
│   └── exports/                 # Final .obj / .glb exports
├── config/                      # YAML config files
├── tests/                       # Unit tests
├── requirements.txt
└── README.md
```

---

## Installation

### Step 1 – Python environment
```bash
python -m venv venv
source venv/bin/activate          # Linux/Mac
venv\Scripts\activate             # Windows
```

### Step 2 – PyTorch (choose your CUDA version)
```bash
# CUDA 11.8 (recommended)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CPU only
pip install torch torchvision
```

### Step 3 – All other dependencies
```bash
pip install -r requirements.txt
```

### Step 4 – Download model weights

**YOLOv8-seg** (auto-downloads on first run):
```bash
# Models: yolov8n-seg.pt (fast) | yolov8s-seg.pt | yolov8m-seg.pt | yolov8x-seg.pt (best)
# No action needed – Ultralytics downloads automatically.
```

**MiDaS** (auto-downloads via torch.hub on first run):
```bash
# No action needed.
```

**SAM (optional, highest quality segmentation):**
```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
mkdir -p models
wget -O models/sam_vit_b_01ec64.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

### Step 5 – Verify
```bash
cd src
python -c "import cv2, mediapipe, torch, open3d; print('All OK')"
```

---

## Quick Start

```bash
cd src
python pipeline.py
```

Two windows open:
- **"AI 3D Scanner"** – live HUD with holographic overlay
- **"3D Reconstruction"** – interactive Open3D 3D viewer

---

## Pipeline Stages

### Stage 1 – Webcam Capture
- Uses `cv2.VideoCapture` in a dedicated thread
- Sets `CAP_PROP_BUFFERSIZE=1` to minimise latency
- Converts BGR → RGB for all downstream models
- Queue-based: drops oldest frame if processing falls behind (keeps latency bounded)

### Stage 2 – Pose Estimation (MediaPipe Holistic)
Detects simultaneously:
- **33 body pose landmarks** with 3D world coordinates (hip-centred, in metres)
- **21 × 2 hand landmarks** (left + right) with per-finger joint positions
- **468 face mesh landmarks** (with irises if `refine_face_landmarks=True`)
- **Person segmentation mask** (binary, built into Holistic)

Body-part grouping (`PART_INDICES` dict maps part name → landmark indices):
```
head:      landmarks 0–10  (nose, eyes, ears, mouth corners)
torso:     landmarks 11,12,23,24  (shoulders + hips)
left_arm:  landmarks 11,13,15,17,19,21
right_arm: landmarks 12,14,16,18,20,22
left_leg:  landmarks 23,25,27,29,31
right_leg: landmarks 24,26,28,30,32
```

### Stage 3 – Segmentation (YOLOv8-seg + SAM)
1. **YOLOv8-seg** runs instance segmentation → bounding boxes + coarse masks
2. **(Optional) SAM** uses box prompts from YOLOv8 → refines each mask to pixel-perfect edges
3. Outputs per-instance binary masks + class labels
4. Builds a **label map** L(y,x) for fast point cloud labelling

**Combining YOLOv8 + MediaPipe segmentation:**
- MediaPipe provides the full-body silhouette
- YOLOv8 provides per-object masks (including non-person objects)
- Merge: YOLOv8 masks take priority within their bounding boxes; MediaPipe fills the rest

### Stage 4 – Depth Estimation (MiDaS)
MiDaS outputs **inverse depth** (disparity) with affine ambiguity:
```
d̃_pred ≈ s × (1/Z_true) + t
```

**Scale-alignment** using pose landmarks as anchors:
1. For each high-visibility landmark, read `d̃` at that pixel and `Z_world` from MediaPipe
2. Solve the least-squares system: `A [s, t]ᵀ = b`
3. Recover metric depth: `Z_metric = 1 / (s × d̃ + t)`

This gives approximate metric depth without a depth camera.

### Stage 5 – Point Cloud Generation
**Back-projection** (pinhole camera model):
```
X = (u - cx) × Z / fx
Y = (v - cy) × Z / fy
Z = depth_metric[v, u]
```

Default camera intrinsics (tune for your webcam):
```
fx = fy = 525 px   (focal length; adjust per camera FOV)
cx = 319.5         (image centre x)
cy = 239.5         (image centre y)
```

**How to calibrate your webcam:**
```python
# Use OpenCV's camera calibration with a checkerboard pattern
# python -m cv2.calibrate --help
```

Post-processing:
- **Voxel down-sampling** (`voxel_size=0.01 m`) – reduces ~millions → ~50k points
- **Statistical outlier removal** – removes isolated noise points
- Per-part labelling from the segmentation label map

### Stage 6 – Mesh Reconstruction
Three methods (configurable, with automatic fallback):

**A. Poisson Surface Reconstruction** (default, smooth)
```
Solves: ∇²χ = ∇·V
where V = oriented normal field, χ = indicator function
Extract isosurface at depth=9
```

**B. Ball-Pivoting Algorithm (BPA)** (faster, edge-preserving)
```
Rolls virtual balls of radius r over the point cloud surface
Captures edges and thin features (fingers, ears)
```

**C. Alpha Shapes** (good for open/thin surfaces)

Post-processing on all meshes:
- Remove degenerate/duplicate triangles and vertices
- Laplacian smoothing (5 iterations)
- Quadric mesh simplification if >100k triangles

### Stage 7 – Interactive Rendering
- **OpenCV HUD window:** live feed with holographic tint, skeleton, masks, scanlines, FPS counter
- **Open3D 3D window:** interactive navigation (rotate: left-drag, zoom: scroll, pan: right-drag)
- Export triggered by pressing `e`

---

## Mathematical Foundations

### Camera Model (Pinhole)
```
[u]   [fx  0  cx] [X/Z]
[v] = [ 0 fy  cy] [Y/Z]
[1]   [ 0  0   1] [ 1 ]
```

Inverse (back-projection):
```
X = (u - cx) × Z / fx
Y = (v - cy) × Z / fy
```

### Normal Estimation (PCA)
For each point p with K neighbours {q₁,...,q_K}:
```
C = (1/K) Σ (qᵢ - p)(qᵢ - p)ᵀ   (3×3 covariance matrix)
n = eigenvector(C, min eigenvalue)
```

### Poisson Equation
```
∇²χ = ∇·V̂
```
where `V̂` is the vector field interpolated from point normals, and `χ` is the characteristic function of the solid. The isosurface `χ=0.5` gives the reconstructed mesh.

### Monocular Depth Scale-Alignment
```
min_{s,t} Σᵢ || d̃ᵢ - (s × D̃pred(uᵢ,vᵢ) + t) ||²
```
Solved via `np.linalg.lstsq`.

---

## GPU Optimization

| Technique | Speedup | How |
|-----------|---------|-----|
| FP16 (half precision) | ~2× | `model.half()` before inference |
| TensorRT export | ~3–5× | `model.export(format='engine')` (YOLOv8) |
| Torch compile | ~1.3× | `torch.compile(model)` (PyTorch 2.0+) |
| Batch inference | Varies | Not applicable for real-time single frames |
| CUDA streams | ~1.2× | Overlap GPU/CPU work |
| Open3D GPU | ~2× | `o3d.core` tensor API with CUDA |

### TensorRT Export (one-time, then load .engine):
```bash
yolo export model=yolov8n-seg.pt format=engine device=0 half=True
```
Then load: `YOLO('yolov8n-seg.engine')`

---

## Real-Time Performance Techniques

1. **Multi-threading:** capture / process / render in separate threads
2. **Queue depth control:** drop frames under backpressure (bounded latency)
3. **Mesh rebuild throttling:** reconstruct mesh only every 15 frames (not every frame)
4. **Voxel downsampling:** process ~50k points instead of 300k
5. **YOLOv8-nano:** use `yolov8n-seg.pt` for inference at ~80 fps on GPU
6. **MiDaS-small:** use `MiDaS_small` for ~60 fps depth at lower quality
7. **ROI cropping:** if person detected, process only bounding-box region for depth
8. **Skip frames:** pose every frame; depth every 2nd frame; mesh every 15th frame

### Target performance (RTX 3060 GPU):
| Stage | Latency |
|-------|---------|
| Capture | <5 ms |
| Pose (MediaPipe) | ~8 ms |
| Segmentation (YOLO-nano) | ~12 ms |
| Depth (MiDaS-small) | ~20 ms |
| Point cloud | ~5 ms |
| Mesh (skip=15) | ~80 ms (amortized 5 ms) |
| **Total** | **~50 ms → ~20 fps** |

---

## Advanced Extensions

### NeRF (Neural Radiance Fields)
NeRF learns an implicit volumetric scene representation from multi-view images.
Replace the MiDaS depth map with NeRF-rendered depth for dramatically better geometry.

**Integration point:** After recording ~100 frames from different viewpoints,
train Instant-NGP on them:
```bash
git clone https://github.com/NVlabs/instant-ngp
# Train on your recorded frames:
python scripts/run.py --scene output/frames/ --mode nerf --n_steps 5000
```

### 3D Gaussian Splatting
Even faster than NeRF; real-time capable on GPU. Each "gaussian" is a coloured
3D ellipsoid. The scene is represented as millions of overlapping gaussians.

```bash
git clone https://github.com/graphdeco-inria/gaussian-splatting
python train.py -s output/colmap_scene/
```

**Why it's better:** Gaussian splatting can reconstruct a person from a
30-second 360° video walkthrough in ~15 minutes and render at >100 fps.

### Hidden Surface Reconstruction
To reconstruct body parts hidden from the camera (the back of a person):
1. **Symmetry assumption:** mirror the front-facing geometry (simple, rough)
2. **Pose-guided completion:** use the known skeleton to parametrically fill
   the back surface using a SMPL body model
3. **Multi-camera setup:** use 2–4 webcams from different angles

### SMPL Body Model Integration
SMPL is a parametric human body model (6890 vertices, 24 joints).
Fit it to MediaPipe landmarks for a complete watertight human mesh:
```bash
pip install smplx
# Then: smplx.create('models/smpl', model_type='smpl')
```

### Training a Custom Depth Model
```python
# Fine-tune MiDaS on your specific environment using paired RGB-D data
# (e.g., recorded with an Intel RealSense or Azure Kinect):
from transformers import AutoModelForDepthEstimation
model = AutoModelForDepthEstimation.from_pretrained("Intel/dpt-large")
# Fine-tune with HuggingFace Trainer on your dataset
```

### Explainable AI (XAI) Integration
- **GradCAM on segmentation:** visualise which pixels drive part detection
- **Attention map overlay:** show MediaPipe's attention regions on the HUD
- **Confidence heatmap:** colour each 3D point by model confidence score

---

## Exporting 3D Models

Press `e` during runtime, or call `mesh_rec.export()` in code.

| Format | Use case |
|--------|----------|
| `.ply` | Blender, MeshLab, CloudCompare |
| `.obj` | Unity, Unreal, 3ds Max |
| `.glb` | Web (Three.js, Babylon.js), AR/VR |

### Blender Import
```
File → Import → Stanford PLY  (.ply)
File → Import → Wavefront OBJ  (.obj)
File → Import → glTF 2.0  (.glb)
```

### Unity Import
Drop `.glb` file into Assets folder. Unity 2022+ supports glTF natively.

---

## Research Publication Guide

### Suitable Venues
- **CVPR / ICCV / ECCV** – if you improve reconstruction quality
- **SIGGRAPH / SIGGRAPH Asia** – if the rendering is the contribution
- **IEEE TPAMI / IJCV** – for journal-length work
- **arXiv cs.CV** – pre-print for community visibility

### Novelty angles to develop
1. **Real-time body-part-aware 3D reconstruction** from monocular RGB (no depth camera)
2. **Fusion of skeleton priors + monocular depth** for better metric scale alignment
3. **Instance-separated 3D meshes** (each body part as an independently manipulable object)
4. **XAI-annotated holographic AR overlay** (show why the model thinks a region belongs to a part)
5. **One-shot digital twin generation** from a 30-second video walkthrough

### Evaluation Metrics
- **Chamfer Distance (CD):** measures geometric similarity between reconstructed and ground-truth mesh
- **F-Score @ τ:** fraction of points within threshold τ of ground truth
- **PSNR / SSIM:** for rendered novel views (NeRF-style evaluation)
- **Runtime:** fps, latency at each stage

### Datasets
- **SMPL-X / PROX:** ground-truth 3D bodies with RGB video
- **ZJU-MoCap:** multi-view human performance dataset
- **RenderPeople:** high-quality 3D human scans

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `q` / `ESC` | Quit |
| `e` | Export current mesh |
| `d` | Toggle depth map overlay |
| `s` | Toggle skeleton overlay |
| `m` | Toggle mask overlay |
| `h` | Toggle HUD |
| `c` | Cycle colour mode (holographic / RGB / label) |

---

## Troubleshooting

**"Cannot open camera 0"**
→ Check `camera_id` in `PipelineConfig`. Try 1 or 2. On Linux: `ls /dev/video*`

**MiDaS model downloads slowly**
→ First run downloads ~400 MB. Pre-download: `torch.hub.load("intel-isl/MiDaS", "DPT_Large")`

**Open3D window not appearing**
→ Some headless servers don't support GUI. Set `OPEN3D_OK = False` in `visualizer.py` to disable.

**FPS below 10**
→ Switch to `MiDaS_small` and `yolov8n-seg.pt`. Enable half-precision. Disable SAM.

**Mesh looks noisy**
→ Increase `poisson_depth` to 10 or 11. Ensure good lighting. Enable SAM for better masks.

**MediaPipe landmarks wrong**
→ Ensure good lighting, clear background, person is fully in frame.
