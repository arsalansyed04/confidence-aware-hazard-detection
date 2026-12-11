# Confidence-Aware, Weather-Adaptive Hazard Detection for Monocular Driving Video

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%7C%20CUDA%2012.8-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Vision Backbones](https://img.shields.io/badge/Models-DINOv2%20%7C%20YOLO26m%20%7C%20XGBoost-success)](#paper-data-and-code)
[![License: Noncommercial](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)
[![Status: Paper in Preparation](https://img.shields.io/badge/Status-Paper%20in%20Preparation%20(2026)-purple.svg)](#paper-data-and-code)
[![Tests: 38 Passing](https://img.shields.io/badge/Tests-38%20passing-brightgreen.svg)](tests/)

An end-to-end perception pipeline for monocular dashcam and driving video that answers **two fundamental questions separately** for every frame:

| Metric | Core Question | Runtime Mechanism |
|---|---|---|
| **Trust** | *How far can the detector's output be believed right now?* | Lightweight gradient-boosted introspective model predicting detector failure from signals available at runtime (**zero ground truth required**) |
| **Danger** | *How hazardous is the scene, given what was detected?* | Weighted, normalized hazard formulation over detected bounding boxes and proximity, conditioned on weather severity |

---

## Paper, Data and Code

Everything for the manuscript in one place: the paper, the datasets it uses, and the code that produced its results.

### Manuscript

**Trust Versus Danger: Decoupled Failure Prediction and Hazard Estimation for Weather-Adaptive Monocular Driving Perception**
Syed Arsalan (School of Electronics Engineering, VIT Chennai) and Dr. Kulandai Josephine Julina Joseph (School of Computer Science and Engineering, VIT Chennai; corresponding author, josephinejulina.jk@vit.ac.in).
Manuscript in preparation for *Data Science and Engineering* (Springer Nature).

| Format | File |
|---|---|
| PDF | [paper/Trust_Versus_Danger_manuscript.pdf](paper/Trust_Versus_Danger_manuscript.pdf) |
| Word | [paper/Trust_Versus_Danger_manuscript.docx](paper/Trust_Versus_Danger_manuscript.docx) |
| LaTeX source | [paper/main.tex](paper/main.tex), [paper/references.bib](paper/references.bib), [paper/figures/](paper/figures/) |

### Datasets

All datasets are public and must be downloaded from their providers under their own licences; none are redistributed here. The folder names the code expects are listed in [.gitignore](.gitignore).

| Dataset | Used for | Link |
|---|---|---|
| BDD100K | Trust-model training (3,000 clear-day train frames); held-out clear, night, rain and snow strata; weather-classifier training | [bdd-data.berkeley.edu](http://bdd-data.berkeley.edu/) · [GitHub](https://github.com/bdd100k/bdd100k) |
| ACDC | Held-out fog, night, rain and snow strata (unseen camera); weather-classifier training | [acdc.vision.ee.ethz.ch](https://acdc.vision.ee.ethz.ch/) |
| Cityscapes (incl. rainy Cityscapes) | Held-out clear stratum (unseen camera; boxes from gtFine instance masks); weather-classifier training | [cityscapes-dataset.com](https://www.cityscapes-dataset.com/) |
| Foggy Cityscapes (DBF) | Held-out light, medium and dense fog strata on the same scenes as Cityscapes clear | [Cityscapes downloads](https://www.cityscapes-dataset.com/) · [project page](https://people.ee.ethz.ch/~csakarid/SFSU_synthetic/) |
| DAWN | External test of weather classification only | [Mendeley Data](https://data.mendeley.com/datasets/766ygrbt8y/3) |
| Synthetic corruptions | Fog, frost and motion blur at severities 1, 3, 5 on 200 held-out clear BDD100K frames (generated, not downloaded) | [imagecorruptions](https://github.com/bethgelab/imagecorruptions) |

### Code

| What | Where |
|---|---|
| Source code (this repository) | [https://github.com/arsalansyed04/confidence-aware-hazard-detection](https://github.com/arsalansyed04/confidence-aware-hazard-detection) |
| Perception pipeline: detection, enhancement, trust features and model, danger score | [src_core/](src_core/) |
| Experiment drivers (detection metrics, trust training/evaluation, synthetic severity sweep) | [src_core/run_experiments.py](src_core/run_experiments.py), [src_core/sweep.py](src_core/sweep.py) |
| Paper statistics and figures (cluster bootstrap, selective prediction, calibration) | [src_core/paper_stats.py](src_core/paper_stats.py), [src_core/paper_figures.py](src_core/paper_figures.py) |
| Weather and fog classifier (training, CLIP comparison) | [src_v4/](src_v4/) |
| Per-frame trust and danger scores behind the paper's tables | [results/core/trust/trust_scores.csv](results/core/trust/trust_scores.csv) |

The paper's statistics can be regenerated from the saved per-frame scores without the datasets:

```powershell
python src_core\paper_stats.py
python src_core\paper_figures.py
```

Pretrained models used: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (YOLO26m, YOLO11m, YOLOv8m), [DINOv2](https://github.com/facebookresearch/dinov2) and [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (depth for rendering fog when training the weather classifier).

---

### Why Keep Trust and Danger Decoupled?

A perception pipeline may fuse confidence and hazard into a single risk score. In safety-critical driving, **this can conceal a dangerous failure mode**:

> **The Empty Road in Dense Fog:**  
> If dense fog prevents the detector from seeing upcoming obstacles, the detector outputs zero boxes. A fused score built from detections registers this as **low risk**.  
> In reality, the scene has **low apparent danger** combined with **critically low trust**.  
> 
> By decoupling the two into a 2-axis readout (**Trust $\times$ Apparent Danger**), the system explicitly flags the dangerous bottom-left quadrant: *"Low trust, low apparent hazard — proceed with caution."*

```
                         TRUST (Runtime Introspection)
                               HIGH ^
                                    |
          Normal Driving            |   Imminent Hazard
          (Safe, Reliable)          |   (Brake / Avoid)
     -------------------------------+-------------------------------> DANGER
          CRITICAL BLINDSPOT        |   Degraded Sensor
          (Empty road in fog;       |   (Adverse conditions with
           undetected hazards)      |    unreliable detections)
                                LOW |
```

---

## System Architecture

```mermaid
flowchart TD
    Frame[Raw Monocular Frame] --> WeatherModule[Weather & Fog Classifier\nDINOv2 ViT-S/14 + ConvNeXt-T ensemble]
    Frame --> TrustFeatures[Raw Image Quality Extraction\nSharpness, Contrast, Brightness, Haze, Saturation, Edges]
    
    WeatherModule -->|Condition & Fog Level| Enhancement[Adaptive Enhancement\nCLAHE, Dehazing, Gamma]
    
    Enhancement --> Detector[Frozen Object Detector\nYOLO26m / YOLO11m / YOLOv8m]
    
    Detector --> BBoxes[Detected Bounding Boxes]
    BBoxes --> FlipPass[Flip-Consistency Introspection\nDetector Agreement on Mirrored Frame]
    
    FlipPass --> TrustModel[Runtime Trust Estimator\nXGBoost Introspective Classifier]
    TrustFeatures --> TrustModel
    WeatherModule --> TrustModel
    
    BBoxes --> DangerModel[Weighted Hazard Calculation\nProximity, Object Class, Scale]
    WeatherModule --> DangerModel
    
    TrustModel --> Quadrant[Decoupled 2-Axis Readout\nTrust vs. Danger Matrix & Alerts]
    DangerModel --> Quadrant
```

*Note: Image-quality features for trust estimation are strictly extracted from the **raw** frame prior to enhancement to prevent synthetic artifacts from corrupting failure prediction.*

---

## Key Empirical Findings

Numbers are those reported in the [manuscript](paper/Trust_Versus_Danger_manuscript.pdf). The evaluation uses BDD100K, ACDC, Cityscapes/Foggy Cityscapes and synthetic corruptions; DAWN is used only to test weather classification. The detector and the DINOv2 feature extractor used for trust are frozen; the trained components are the weather classifier (DINOv2 with its last two blocks fine-tuned, ensembled with a fully fine-tuned ConvNeXt-T) and the trust model.

* **Failure prediction (trust)**:
  Trained on **3,000 clear-day frames only** and tested on **10,824 frames in 21 held-out strata** (unseen weather, two unseen cameras, synthetic corruptions; some strata are clear-weather):
  - Pooled AUROC **0.739 [0.719, 0.757]** vs **0.610** for mean detection confidence (video-level cluster-bootstrap intervals). The trust point estimate is higher in all 21 strata; the paired interval excludes zero in 13 (not on ACDC fog and rain).
  - **AUROC 0.73 – 0.76** on unseen weather with the training camera (BDD100K), **0.73 – 0.74** on Cityscapes clear and Foggy Cityscapes (synthetic fog on real images), **0.64 – 0.66** on ACDC (new camera, real weather).
  - Excess area under the risk–coverage curve falls by **34%**. Acting only on the most-trusted 50% of frames lowers the failure rate from 55.6% to 38.2% pooled, and from 36.8% to 19.7% on held-out clear frames.
  - Calibration does not transfer: isotonic recalibration fitted on clear-day frames raises ECE on shifted data from 0.092 to 0.148, so trust is used as a ranking.

* **Danger underestimation**:
  The gap $\Delta = R_{\text{true}} - R_{\text{est}}$ (the same hazard formula on annotations vs. detections) is positive on average in every stratum, with every interval excluding zero. Among real strata it is largest at night (0.091 on BDD100K, 0.104 on ACDC; 36% and 46% of frames underestimated by more than 0.1), and on identical Cityscapes scenes it grows with fog density (0.019 to 0.042).

* **Adaptive image enhancement**:
  **+5.4 to +6.5 points of pedestrian recall at night** and **+4.2 points in dense fog**; changes in rain and snow are small. Mean true-positive confidence changes by at most 0.012 and false-positive confidence by at most 0.007, but precision falls (3.4 points at night on BDD100K).

* **Runtime (RTX 5060 Laptop GPU, 720p)**:
  - **Default configuration**: 20.6 FPS (p95 71 ms, peak VRAM 439 MB), with the mirrored pass every 2nd frame and weather classification every 5th frame (cached in between).
  - **Fast preset**: 34.8 FPS; skips the DINOv2 distance features.
  - The paper's trust results use every feature on every frame; the accuracy of these runtime configurations was not measured.

---

## Interactive Showcase

### 1. One-Click Desktop GUI
Launch the complete interactive desktop interface (built with standard Python Tkinter, zero extra frontend dependencies):

```powershell
# Double-click run_gui.bat, or run:
run_gui.bat
```

The GUI provides real-time controls for:
- Video file or live webcam feed selection.
- Architecture toggles (YOLO26m vs. YOLO11m vs. YOLOv8m).
- Adaptive enhancement toggle (observe before/after impact in real-time).
- Execution presets (Fast vs. Accurate).
- Live telemetry stream with visual quadrant mapping.

### 2. Command-Line Execution

**Process Driving Video:**
```powershell
python src_core\app.py video --input results\core\sample_input.mp4 --output results\core\demo_output.mp4 --csv results\core\telemetry.csv --show
```

**Live Webcam Stream:**
```powershell
python src_core\app.py camera --device cuda
```

*Common Options:*
- `--device cpu|cuda` : Target device (CPU supported with low latency presets).
- `--no-enhance` : Evaluate raw detector performance with enhancement disabled.
- `--no-dino` : Ultra-fast mode bypassing vision transformer features.
- `--weather-every N` : Cache weather condition every $N$ frames to maximize FPS.

---

## Quickstart & Installation

### Environment Setup
Requires Python 3.10+ (tested on Python 3.12, Windows 11 & Linux).

```powershell
# 1. Clone repository
git clone https://github.com/arsalansyed04/confidence-aware-hazard-detection.git
cd confidence-aware-hazard-detection

# 2. Create virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # On Linux: source .venv/bin/activate

# 3. Install PyTorch (Choose GPU or CPU)
# NVIDIA GPU (CUDA 12.8):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# CPU only:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. Install pipeline dependencies
pip install -r requirements.txt
```

### OpenCV preview errors on Windows

If `--show` or camera mode reports that OpenCV's `imshow` is not implemented, check that the
headless and GUI OpenCV wheels are not both installed. In the project's virtual environment, run:

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y opencv-python-headless
.\.venv\Scripts\python.exe -m pip install --force-reinstall opencv-python==5.0.0.93
```

Restart the app after reinstalling. The preview needs the GUI-enabled `opencv-python` package;
headless installs cannot create preview windows. The app checks OpenCV's GUI backend before loading
the models when a preview is requested, so a headless build is reported immediately.

### Running Test Suite
Verify pipeline integrity via the automated test suite (38 unit & regression tests):
```powershell
pip install -r requirements-dev.txt
python -m pytest tests -q
```

---

## Repository Structure

```
├── paper/                  # Manuscript: PDF, Word and LaTeX source with figures
├── src_core/               # Core perception pipeline & application
│   ├── app.py              # CLI runner for video and live camera feeds
│   ├── gui.py              # Desktop graphical interface
│   ├── detector.py         # YOLO detector abstraction & flip-consistency
│   ├── enhancement.py      # Weather-conditioned luminance enhancement
│   ├── trust.py            # Introspective XGBoost trust model & feature extractors
│   ├── danger.py           # Multi-class spatial hazard calculation
│   └── run_experiments.py  # Benchmark & evaluation drivers
├── src_v4/                 # Weather & fog severity classifier (DINOv2)
├── src/, src_cityscapes/   # Baseline model architectures
├── tests/                  # Pytest test suite (38 tests)
├── results/                # Quantitative evaluation results & metrics
│   ├── core/               # Tabular metrics, benchmark results, sample video
│   └── weather_v4/         # Weather confusion matrices & DINOv2 weights
├── requirements.txt        # Pinned runtime dependencies
├── run_gui.bat             # 1-click launcher for Windows
└── LICENSE                 # PolyForm Noncommercial 1.0.0
```

---

## Research Status & Paper

> **Manuscript in preparation (2026)**
> The manuscript, dataset links and code are listed under [Paper, Data and Code](#paper-data-and-code).

### Citation
If you reference this work, utilize the codebase for non-commercial research, or build upon the findings, please cite:

```bibtex
@unpublished{arsalan2026trust,
  title={Trust Versus Danger: Decoupled Failure Prediction and Hazard Estimation for Weather-Adaptive Monocular Driving Perception},
  author={Arsalan, Syed and Joseph, Kulandai Josephine Julina},
  note={Manuscript in preparation},
  year={2026},
  url={https://github.com/arsalansyed04/confidence-aware-hazard-detection}
}
```

---

## License & Inquiries

This project is licensed under the **PolyForm Noncommercial License 1.0.0** (see [LICENSE](LICENSE)).

- **Permitted**: Academic study, peer review, educational coursework, benchmarking, and portfolio review for recruitment.
- **Prohibited**: Commercial exploitation, sales, proprietary integration, or patenting without an explicit commercial license.
- **Commercial & Research Inquiries**: For commercial licensing, enterprise deployment, or academic inquiries, please contact **Syed Arsalan** via GitHub profile.
