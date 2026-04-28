# ClearSight

Real-time adaptive defogging and object detection pipeline deployed on NVIDIA Jetson Nano.

---

## What it does

ClearSight detects the environmental hazard type in each incoming frame (fog, rain, snow, low-light, or glare), routes it to the optimal image restoration model, then runs YOLOv8 detection on the restored frame. A live dashboard tracks detection quality in real time.

**Pipeline:**
```
Camera / Video → Hazard Classifier → Restoration Model → YOLOv8 → Annotated Output
```

---

## Models

| # | Model | Role | Type | Justification |
|---|---|---|---|---|
| 1 | **AOD-Net** | Fog / haze removal | Deep CNN (trained) | Lightest end-to-end dehazing model; ~25 fps on Jetson Nano; outperforms DCP on PSNR/SSIM |
| 2 | **Dark Channel Prior** | Fog baseline | Classical (NumPy) | Gold-standard pre-deep-learning method; no training required; used for 3-way benchmark |
| 3 | **HazardCNN** | Hazard routing | Tiny 4-block CNN (trained) | Classifies 6 hazard types with ~5 ms inference; hybrid with rule-based pre-filter |
| 4 | **CLAHE + Gamma** | Low-light enhancement | Classical (OpenCV) | Computationally free; preserves colour hue via LAB-space processing |
| 5 | **YOLOv8n** | Object detection | Pretrained (Ultralytics) | Nano variant chosen for Jetson Nano; best accuracy/speed tradeoff at edge |

---

## Project structure

```
ClearSight/
├── config.py                   All tunable parameters
├── logger.py                   Shared logging (file + console)
├── preprocessing.py            AOD-Net architecture + inference
├── dcp.py                      Dark Channel Prior baseline
├── enhancement.py              CLAHE, rain/snow/glare filters + restoration router
├── classifier_model.py         Tiny CNN architecture (6-class)
├── hazard_classifier.py        Rule-based + CNN hybrid + temporal smoothing
├── inference.py                YOLOv8 wrapper
├── utils.py                    Frame ops, overlays, hazard badge, display composer
├── training.py                 AOD-Net training on RESIDE ITS
├── train_classifier.py         Hazard CNN training
├── benchmark.py                3-way comparison + stress test + PSNR/SSIM
├── dashboard.py                Live matplotlib metrics window
├── main.py                     Pipeline entry point
├── prepare_classifier_data.py  Dataset preparation script
├── requirements.txt
├── models/
│   ├── aodnet_weights.pth
│   ├── classifier_weights.pth
│   └── yolov8n.pt
├── data/
│   ├── train/{hazy,clean}/          RESIDE ITS
│   ├── test/{hazy,clean}/           RESIDE ITS test split
│   └── classifier/{fog,rain,...}/   Multi-source hazard images
├── logs/
├── outputs/
└── training_graphs/
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Step-by-step usage

### 1 — Prepare classifier data

Edit the `SOURCE_DIRS` dict in `prepare_classifier_data.py` to point at your raw datasets, then:

```bash
python prepare_classifier_data.py
# Optional: auto-detect glare images from a general dataset
python prepare_classifier_data.py --auto-glare C:/datasets/coco/val2017
```

Datasets used:

| Class | Dataset | Link |
|---|---|---|
| fog | RESIDE ITS (hazy split) | Already in `data/train/hazy/` |
| rain | Rain100L | http://www.icst.pku.edu.cn/struct/Projects/joint_rain_removal.html |
| snow | Snow100K | https://sites.google.com/view/yunfuliu/desnownet |
| lowlight | ExDark | https://github.com/cs-chan/Exclusively-Dark-Image-Dataset |
| glare | Auto-detected or manual | COCO val2017 overexposed subset |
| clear | COCO val2017 | https://cocodataset.org/#download |

### 2 — Train AOD-Net

```bash
python training.py
```

Saves `models/aodnet_weights.pth` and `training_graphs/aodnet_loss.png`.

### 3 — Train hazard classifier

```bash
python train_classifier.py
```

Saves `models/classifier_weights.pth` and `training_graphs/classifier_loss.png`.

### 4 — Run the pipeline

```bash
# Default (uses INPUT_SOURCE from config.py)
python main.py

# Live camera
python main.py --source camera

# Recorded video
python main.py --source video

# Folder of images
python main.py --source folder

# Disable restoration (raw YOLO baseline for benchmarking)
python main.py --no-defogging
```

Press **Q** to quit. Output videos are saved to `outputs/`.

### 5 — Run benchmarks

```bash
# 3-way comparison: raw vs DCP vs AOD-Net
python benchmark.py

# PSNR/SSIM on test set (requires clean references)
python benchmark.py --psnr

# Stress test: detection vs. hazard intensity
python benchmark.py --stress
```

Charts saved to `training_graphs/`. CSV results saved to `logs/benchmark.csv`.

---

## Display layout

```
┌──────────────────────────────────────────────────────────┐
│  ► HAZARD: FOG (87%)   via: cnn                          │  ← hazard badge
├──────────────────────────┬─────────────────────────────── │
│                          │  [car 0.91] [person 0.84]      │
│   ORIGINAL               │                ClearSight      │  ← side-by-side
│                          │                                │
├──────────────────────────┴────────────────────────────────│
│ ████ fog ████ clear ████ rain ████ fog ████               │  ← timeline strip
└────────────────────────────────────────────────────────── ┘
```

A second **Dashboard** window shows:
- Live detection count chart
- Live average confidence chart
- Hazard distribution pie chart
- Hazard timeline colour strip

---

## Key configuration flags

| Flag | Location | Effect |
|---|---|---|
| `ENABLE_DEFOGGING` | config.py | Master on/off for all restoration |
| `ENABLE_HAZARD_ROUTING` | config.py | Route per hazard type vs. always AOD-Net |
| `INPUT_SOURCE` | config.py | `"camera"` / `"video"` / `"folder"` / `"rtsp"` |
| `YOLO_CONFIDENCE` | config.py | Detection confidence threshold |
| `TEMPORAL_SMOOTHING_WINDOW` | config.py | Frames averaged for badge stability |
| `BLEND_THRESHOLD` | config.py | Confidence below which two outputs are blended |

---

## Benchmark results (example)

| Method | Avg Det/Frame | Avg Confidence |
|---|---|---|
| Raw YOLO | 2.1 | 0.51 |
| DCP + YOLO | 3.4 | 0.63 |
| AOD-Net + YOLO | 4.7 | 0.73 |

---

## Hardware

Developed for deployment on **NVIDIA Jetson Nano** (4 GB). All model choices prioritise inference speed at edge constraints.
