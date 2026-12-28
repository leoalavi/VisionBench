<div align="center">

[![Typing SVG](https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=700&size=20&duration=2800&pause=700&color=EE4C2C&center=true&vCenter=true&width=920&lines=VisionBench;DINOv2+%C2%B7+SigLIP+2+%C2%B7+ConvNeXt+%C2%B7+ResNet-18;Accuracy+%C2%B7+Latency+%C2%B7+Memory+%C2%B7+Licensing;PyTorch+%C2%B7+Transformers+%C2%B7+Gradio+%C2%B7+Grad-CAM)](https://readme-typing-svg.demolab.com)

![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-5.29+-F97316?style=for-the-badge&logo=gradio&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-Spaces-FFD21E?style=for-the-badge)
![Tests](https://img.shields.io/badge/177_Tests_Passing-Pytest-6E9F18?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

</div>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

# VisionBench – Computer Vision Model Benchmark

> **A computer vision model benchmark by Leo Alavi. It compares DINOv2, SigLIP 2 and ConvNeXt with a ResNet-18 baseline on accuracy, speed, memory and licensing.**

VisionBench compares five pretrained backbones under one leakage-free protocol and serves them through a shared inference service, a CLI and a live demo. DINOv2 ViT-S/14 leads with **97.47%** test accuracy on CIFAR-10, a public dataset of 60,000 labelled images in ten classes.

The project began in April 2026 as a study of transfer learning against a custom CNN. That [original study](#-key-results--performance-benchmarks), with its ResNet-18 result of **87.48%**, is preserved for provenance in the notebook, CLI tools and results.

**[📓 Explore the Notebook](visionbench.ipynb)** &nbsp;·&nbsp; **[🚀 Live Demo](https://visionbench.leoalavi.dev)** &nbsp;·&nbsp; **[📊 Results](#-modern-backbone-benchmark)**

> The live demo compares DINOv2, SigLIP 2 and ConvNeXt on one image, explains predictions and scores your own labels zero-shot. ConvNeXt V2 is left out because its weights are non-commercial. The demo runs on free hardware, so it can take a minute or more to wake up.

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## 🎯 Research Question

> _Which pretrained vision model should a product use, once accuracy, latency, memory and licence all count?_

The modern benchmark answers this with one protocol for every model. The original study asked an earlier question: how much does a pretrained backbone help compared to training from scratch? A common assumption in deep learning is that transfer learning always wins — but by how much, and under what conditions? The study measures it with a comparison that is controlled where practical: the same dataset and a broadly comparable evaluation setup across all models, with architecture- and training-specific differences (such as the 30-epoch ResNet-18 linear probe) documented explicitly.

The results are relevant to:

- **Model selection** in resource-constrained and edge-deployment environments
- **Training efficiency** when labelled data or compute budget is limited
- **Deployment strategy** when balancing latency, model size, and accuracy

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## 🧭 What This Project Demonstrates

This isn't just a training script — it's an end-to-end applied ML workflow:

- **Modern model selection** — five pretrained backbones compared on accuracy, macro F1, latency, memory and licence, with zero-shot, linear-probe and fine-tuned results kept separate.
- **Controlled experimentation** — five architectures compared on one dataset and a shared evaluation setup, keeping the comparison controlled where practical while documenting architecture-specific training differences explicitly.
- **Transfer learning impact, quantified** — a from-scratch CNN vs. two frozen-backbone ImageNet models, with the accuracy/parameter trade-off measured, not asserted.
- **Evaluation beyond top-1 accuracy** — confusion-pair analysis, per-class breakdowns, and confidence calibration on the full 10,000-image test set.
- **Interpretability** — Grad-CAM visualisations (CLI + notebook) showing *where* each model is looking when it makes a prediction.
- **Deployment** — a working Gradio app on Hugging Face Spaces that compares the modern models on free CPU hardware, with a custom domain in front of it.
- **Engineering hygiene** — a 177-test Pytest suite, a single source-of-truth benchmark module (`benchmark_data.py`), and CLI tooling for reproducible inference.

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## Screenshots

<div align="center">

| Live Demo | Measured Results |
|:---:|:---:|
| <img width="500" alt="Live Demo — one image classified by DINOv2, SigLIP 2 and ConvNeXt" src="assets/screenshot_live_demo.png"/> | <img width="500" alt="Results — accuracy and efficiency tables" src="assets/screenshot_model_comparison.png"/> |

| Explanations and Zero-Shot Labels |
|:---:|
| <img width="800" alt="Attention heatmap and zero-shot scores for custom labels" src="assets/screenshot_modern_backbones.png"/> |

</div>


<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## ✨ Key Features

```text
╔══════════════════════════════════════════════════════════════════════════════╗
║  🔭  DINOv2, SigLIP 2 and ConvNeXt compared under one protocol               ║
║  🧠  Live demo of the modern models, on free CPU hardware                    ║
║  📈  Full training pipeline with cosine annealing and progressive unfreezing ║
║  🎲  Advanced augmentation: RandomCrop, CutOut, MixUp, CutMix                ║
║  🔬  Explanations: Grad-CAM, attention rollout and token Grad-CAM            ║
║  ⚡  INT8 dynamic quantisation experiments (notebook only)                    ║
║  📊  Confusion matrices, training curves, and efficiency benchmarks          ║
║  🖥️  Gradio demo on HF Spaces · weights served from HF Hub at runtime        ║
║  🛠️  CLI inference for single image, folder, and random test samples         ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## 🔭 Modern Backbone Benchmark

Five pretrained backbones, compared on CIFAR-10 under one leakage-free protocol: 45,000 training and 5,000 validation images, with the 10,000 test images scored only after model selection. The original models and results are preserved [below](#-key-results--performance-benchmarks).

### Accuracy

| Method | Model | Test accuracy | Macro F1 | Trained params | Training time | Weights licence | Commercial use |
|:--|:--|--:|--:|--:|--:|:--|:--:|
| Historical checkpoint | ResNet-18 | 87.48% ± 0.65 | 87.45% | 5,130 | not recorded | BSD-3-Clause (torchvision) | Yes |
| Zero-shot | SigLIP 2 Base/16 | 94.10% ± 0.46 | 94.15% | 0 | none | Apache-2.0 | Yes |
| Linear probe | DINOv2 ViT-S/14 | 97.47% ± 0.31 | 97.47% | 3,850 | 7.2 min | Apache-2.0 | Yes |
| Linear probe | SigLIP 2 Base/16 | 96.77% ± 0.35 | 96.77% | 7,690 | 14.3 min | Apache-2.0 | Yes |
| Linear probe | ConvNeXt V2 Tiny | 96.35% ± 0.37 | 96.35% | 7,690 | 9.7 min | CC-BY-NC-4.0 | **No** |
| Linear probe | ConvNeXt Tiny | 94.45% ± 0.45 | 94.45% | 7,690 | 6.9 min | MIT | Yes |
| Linear probe | ResNet-18 | 87.59% ± 0.65 | 87.56% | 5,130 | 2.4 min | BSD-3-Clause (torchvision) | Yes |
| Fine-tuned | ResNet-18 | 93.08% ± 0.50 | 93.07% | 8,398,858 | 10.3 min | BSD-3-Clause (torchvision) | Yes |

### Efficiency

| Model | Size | CPU latency | MPS latency | CPU peak memory | MPS memory |
|:--|--:|--:|--:|--:|--:|
| ResNet-18 | 42.7 MB | 11.2 ms | 4.1 ms | 526 MB | 1113 MB |
| ConvNeXt Tiny | 106.2 MB | 25.2 ms | 10.3 ms | 609 MB | 1221 MB |
| ConvNeXt V2 Tiny | 106.3 MB | 32.2 ms | 11.3 ms | 699 MB | 1221 MB |
| DINOv2 ViT-S/14 | 84.2 MB | 22.0 ms | 8.4 ms | 390 MB | 1195 MB |
| SigLIP 2 Base/16 | 354.4 MB | 56.4 ms | 21.1 ms | 688 MB | 1535 MB |
| SigLIP 2 Base/16 (with text tower) | 1431.2 MB | 58.9 ms | 20.9 ms | 1600 MB | 2607 MB |

- **Historical checkpoint** is the original published model. Its best epoch was chosen by test accuracy, so 87.48% is slightly optimistic and not directly comparable. The ResNet-18 linear probe is its leakage-free counterpart.
- **Linear probe** trains only a small head on a frozen backbone. **Fine-tuned** also updates the last network stage. **Zero-shot** uses no CIFAR-10 labels.
- ± is the 95% interval from test-set sampling only. Each trained result is a single seed.
- Training time was measured on an Apple M4 GPU and includes feature extraction. The fine-tuned time excludes the linear probe it starts from.
- Latency is the median for one image. Memory includes a batch of 16. The historical, linear-probe and fine-tuned ResNet-18 share one efficiency row because they share one architecture.

**Recommended: DINOv2 ViT-S/14 with a linear probe.** It has the highest validation and test accuracy, the lowest CPU memory use, and an Apache-2.0 licence. ConvNeXt V2 is excluded from commercial use because its weights are CC-BY-NC. See the [full reasoning and caveats](docs/VISIONBENCH.md#recommendation) and [model licences](docs/MODEL_LICENSES.md).

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## 📊 Key Results & Performance Benchmarks

These are the results of the original study.

<div align="center">

| Metric | Custom CNN | MobileNetV2 | ResNet-18 | Winner |
|:-------|:----------:|:-----------:|:---------:|:------:|
| **Test Accuracy** | 48.40% | 86.91% | **87.48%** | 🏆 ResNet-18 |
| **Trainable Params** | 2,462,282 | 12,810 | **5,130** | 🏆 ResNet-18 |
| **Model Size** | 9.42 MiB | **8.76 MiB** | 42.73 MiB | 🏆 MobileNetV2 |
| **CPU Latency (batch 1)** | **1.38 ms** | 17.22 ms | 9.80 ms | 🏆 Custom CNN |
| **Throughput** | **~724 FPS** | ~58 FPS | ~102 FPS | 🏆 Custom CNN |

</div>

> Accuracy results were evaluated on the 10,000-image CIFAR-10 test set. Latency and throughput figures are hardware-dependent and should be interpreted as project benchmark results rather than universal model performance. ResNet-18 retrained and verified 2026-04-18 via cached-features linear probe.

> **Key finding:** In this experiment, ResNet-18 achieved **87.48% accuracy** with just **0.2%** of the Custom CNN's trainable parameters — a **+39.1 percentage-point** lift for a **480× reduction in trainable weights**. MobileNetV2 landed within a fraction of a point at **86.91%** with a different parameter/latency trade-off.

### Training Progression — Convergence Comparison

```text
Epoch        MobileNetV2 (Test Acc)    ResNet-18 (Test Acc)
──────────   ──────────────────────    ────────────────────
  1                 85.88%                    84.21%
  2                 86.80%                    85.64%
  3                 86.91% (final)            86.27%
 15                   —                       87.16%
 23 (best)            —                       87.48%
```

Both transfer-learning models reach strong accuracy within 1–3 epochs because their frozen backbones already encode powerful ImageNet features. These runs were scored on the test set after every epoch. The Custom CNN's per-epoch history was not preserved, so only its final 48.40% is reported.

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## 🏗️ Technical Architecture & Training Configuration

### Runtime Stack

| Layer | Technology |
|:------|:-----------|
| **Framework** | PyTorch 2.6+ |
| **Modern Backbones** | Hugging Face Transformers (DINOv2, SigLIP 2, ConvNeXt) — live demo + CLI · ConvNeXt V2 — CLI only, non-commercial |
| **Original Models** | torchvision (MobileNetV2, ResNet-18) + Custom CNN — CLI + notebook |
| **Notebook-only Models** | EfficientNet-B0, ViT (Small, custom implementation) — explored in notebook, not deployed |
| **Dataset** | CIFAR-10 — 60K images, 10 classes |
| **Evaluation** | NumPy metrics for the modern benchmark · scikit-learn confusion matrices (notebook) |
| **Visualization** | Matplotlib (deployed) · Seaborn (notebook) |
| **Interpretability** | Attention rollout, token Grad-CAM and Grad-CAM (live demo) · Grad-CAM with PyTorch hooks for the original models (CLI + notebook) |
| **Demo App** | Gradio ≥5.29 on Hugging Face Spaces |
| **Original Model Weights** | [Hugging Face Hub](https://huggingface.co/mrpouyaalavi/cifar10-models) |
| **Hardware** | Auto-detected: CUDA / Apple Silicon MPS / CPU |

### Feature Status

| Feature | Status |
|:--------|:-------|
| Custom CNN, MobileNetV2, ResNet-18 training & inference | 🛠️ CLI + notebook |
| EfficientNet-B0, ViT-Small | 📓 Notebook-only (not deployed) |
| RandomCrop, HFlip, CutOut, MixUp, CutMix augmentation | 📓 Notebook-only training pipeline |
| Cosine annealing LR schedule | 📓 Notebook-only |
| Progressive unfreezing (MobileNetV2) | 🧪 Experiment (notebook, Section 6) |
| AMP (mixed precision) support | 📓 Notebook-only |
| Grad-CAM for the original models | 🛠️ CLI + notebook (`gradcam.py`) |
| INT8 dynamic quantisation | 🧪 Code only (notebook, Section 12) — no results recorded |
| CLI inference: single image, folder, random test samples | 🛠️ CLI (`predict.py`) |
| Full test-set evaluation of the original models | 🛠️ CLI (`scripts/measure_model.py`) |
| Modern backbones: classification, zero-shot labels, explanations | ✅ Deployed (live demo + CLI) |
| Modern backbones: embeddings, image-text similarity | 🛠️ Python API (`VisionService`) |
| Hugging Face Hub runtime weight loading | ✅ Live demo + CLI |

### Training Hyperparameters

```yaml
Optimiser      : Adam
Learning Rate  : 0.001  (with Cosine Annealing decay)
Weight Decay   : 1e-4
Batch Size     : 128 (ResNet-18: 256)
Epochs         : Custom CNN 15, MobileNetV2 3, ResNet-18 30
Loss Function  : CrossEntropyLoss
Training Set   : 50,000 images
Test Set       : 10,000 images
Augmentation   : Notebook pipeline only; the published MobileNetV2 and ResNet-18 heads used none
Random Seed    : 42
```

### Model Architectures

**Custom CNN — 4-Block Design (trained from scratch)**
```text
Input (3 × 32 × 32)
  ├── Block 1: Conv(3→64)×2   → BN → ReLU → MaxPool → Dropout(0.25)
  ├── Block 2: Conv(64→128)×2 → BN → ReLU → MaxPool → Dropout(0.25)
  ├── Block 3: Conv(128→256)×2 → BN → ReLU → MaxPool → Dropout(0.25)
  ├── Block 4: Conv(256→512)  → BN → ReLU → AdaptiveAvgPool
  └── Flatten → Dropout(0.5) → FC(512→256) → ReLU → Dropout(0.5) → FC(256→10)
```

**MobileNetV2 — frozen ImageNet backbone + `Dropout(0.2) → Linear(1280→10)`**

**ResNet-18 — frozen ImageNet backbone + `Linear(512→10)` (5,130 trainable params)**

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## 🔍 Error Analysis & Confusion Patterns

<div align="center">

| Confusion Pair | Custom CNN | MobileNetV2 | Reduction | Root Cause |
|:--------------|:-----------:|:-----------:|:---------:|:-----------|
| 🚚 Truck ↔ 🚗 Automobile | 432 | 97 | **78%** | Similar vehicle structure at 32×32 |
| 🚢 Ship ↔ ✈️ Airplane | 375 | 83 | **78%** | Shared background cues |
| 🐱 Cat ↔ 🐕 Dog | 333 | 243 | **27%** | Fine-grained mammal similarity |
| 🐴 Horse ↔ 🐕 Dog | 293 | 68 | **77%** | Quadruped shape overlap |
| 🐦 Bird ↔ 🦌 Deer | 180 | 78 | **57%** | Challenging low-resolution silhouettes |

</div>

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## 📓 Notebook Walkthrough — 14-Section ML Pipeline

| # | Section | Description |
|:-:|:--------|:------------|
| 1 | **Environment & Configuration** | Seed setup, device detection, hyperparameter config |
| 2 | **Data Preparation & Augmentation** | Dataset loading, RandomCrop/HFlip/CutOut, MixUp & CutMix |
| 3 | **Model Architectures** | Custom CNN, MobileNetV2, ResNet-18, EfficientNet-B0, ViT (Small) |
| 4 | **Training Pipeline** | Unified loop with cosine annealing and AMP support |
| 5 | **Train All Models** | Controlled comparisons across all five architectures |
| 6 | **Progressive Unfreezing** | MobileNetV2 backbone fine-tuning schedule |
| 7 | **Test Set Evaluation** | Full test-set accuracy and class-level metrics |
| 8 | **Confusion Matrices** | Side-by-side error analysis |
| 9 | **Training Curves & LR Schedule** | Loss, accuracy, and LR schedule visualisation |
| 10 | **Error Analysis** | Misclassification deep-dive |
| 11 | **Efficiency & Deployment Analysis** | Parameters, size, latency, and throughput |
| 12 | **Model Quantization (INT8)** | Dynamic quantisation experiments |
| 13 | **Save Experiment Artifacts** | Export config, results, and metadata |
| 14 | **Final Summary & Conclusions** | Consolidated findings across all models |

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## 🎯 Project Governance

### License
Released under the **MIT License** — see [`LICENSE`](LICENSE) for details.

### Maintainers

| Name | Role |
|:-----|:-----|
| Leo Alavi | Author — ML pipeline, benchmark, deployment, Gradio app |

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## Repository Layout

```text
app.py                             Gradio demo — HF Spaces entry point
model_utils.py                     Shared model architectures & inference
benchmark_data.py                  Canonical benchmark metrics (single source of truth)
predict.py                         CLI inference tools
gradcam.py                         Grad-CAM visualisations (CLI only)

visionbench.ipynb                  Main 14-section notebook

visionbench/                       Modern backbone benchmark, inference service and CLI
configs/visionbench/               Reproducible experiment configurations
docs/                              Protocol, model licences, upgrade and deployment guide
deploy/                            Space configuration, deploy script and domain redirect

scripts/                           Retraining & measurement scripts
  retrain_custom_cnn.py
  retrain_mobilenetv2.py
  retrain_resnet18.py
  retrain_resnet18_fast.py         Cached-features linear probe (fast retraining)
  measure_model.py

tests/                             Pytest unit & integration tests (177 tests)
  conftest.py  test_models.py  test_inference.py  test_preprocessing.py
  test_gradcam.py  test_benchmark_data.py  test_checkpoint_remap.py  test_device.py
  test_visionbench_core.py  test_visionbench_inference.py  test_visionbench_demo.py

results/                           Training results, confusion matrices, metadata
assets/                            README screenshots and favicon
examples/                          Example CIFAR-10 images for the live demo
artifacts/                         Saved run configuration (run_config.json)

requirements.txt                   HF Spaces / Gradio dependencies
requirements-dev.txt               Development dependencies (adds pytest on top of requirements.txt)
constraints-tested.txt             Exact versions used for the published VisionBench results
runtime.txt                        Python version pin
pytest.ini                         Pytest configuration
```

> `data/` (CIFAR-10 raw files) and `checkpoints/` (local `.pth` files) are git-ignored — the dataset auto-downloads via torchvision on first run, and the original models' weights are hosted on [Hugging Face Hub](https://huggingface.co/mrpouyaalavi/cifar10-models) and downloaded automatically at runtime. The only weights kept in this repo are the small VisionBench linear-probe heads in `visionbench/heads/` (under 100 KB in total).

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## Quick Start

### Prerequisites
- Python `3.11` (as specified in `runtime.txt`)
- pip or conda
- GPU recommended but not required — CPU works fine for inference

### Setup

```bash
# Clone and install
git clone https://github.com/leoalavi/VisionBench.git
cd VisionBench

python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

Already have an environment for this project? Follow [docs/UPGRADING.md](docs/UPGRADING.md), which also covers running the demo offline.

### Run the Notebook

```bash
pip install notebook scikit-learn
jupyter notebook visionbench.ipynb
# CIFAR-10 dataset downloads automatically on first run via torchvision
```

### CLI Inference

```bash
python predict.py --test-samples 10 --model all
python predict.py --image path/to/image.png --model mobilenet
python predict.py --image-dir path/to/images/ --model all --save results/predictions.png
```

### Modern Backbones

```bash
python -m visionbench classify examples/cat.png --model dinov2-small
python -m visionbench similarity examples/cat.png "a photo of a cat" "a photo of a car"
python -m visionbench run configs/visionbench/dinov2-small__linear_probe.toml
```

Pretrained backbones download on first use. All commands are in [docs/VISIONBENCH.md](docs/VISIONBENCH.md).

### Grad-CAM Visualisations

CLI-only (`gradcam.py` supports `custom_cnn`, `mobilenet`, or `both` — ResNet-18 is not currently wired up in this script). Not available inside the Gradio app UI.

```bash
python gradcam.py --model both --num-images 6
python gradcam.py --model both --image-index 0 42 100 --save results/gradcam/
```

### Run Tests

```bash
pip install -r requirements-dev.txt
pytest -q     # 177 tests
```

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## Documentation Map

| Document | Path |
|:---------|:-----|
| Benchmark metrics (single source of truth) | [benchmark_data.py](./benchmark_data.py) |
| VisionBench protocol, recommendation & integration | [docs/VISIONBENCH.md](./docs/VISIONBENCH.md) |
| VisionBench results | [results/visionbench/SUMMARY.md](./results/visionbench/SUMMARY.md) |
| Pretrained model licences | [docs/MODEL_LICENSES.md](./docs/MODEL_LICENSES.md) |
| Maintenance: project status, upgrades, deployment, account migration | [docs/UPGRADING.md](./docs/UPGRADING.md) |
| Training metadata & retrain history | [results/training_metadata.json](./results/training_metadata.json) |
| ResNet-18 training history | [results/resnet18_training_history.json](./results/resnet18_training_history.json) |
| Main notebook | [visionbench.ipynb](./visionbench.ipynb) |
| Live demo | [Hugging Face Spaces](https://visionbench.leoalavi.dev) |
| Model weights | [Hugging Face Hub](https://huggingface.co/mrpouyaalavi/cifar10-models) |

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## ⚠️ Limitations

> **Status: complete, maintenance only from 2027.** See the [2026 closure notes](docs/UPGRADING.md#project-status-december-2026).

- **CIFAR-10 is low-resolution (32×32) and dataset-specific.** Results here don't generalise to arbitrary real-world computer vision tasks, higher-resolution imagery, or open-set classification.
- **Latency and throughput are hardware-dependent.** All CPU timings were measured on Apple Silicon (M-series); numbers will differ on other CPUs/GPUs and should be read as project benchmarks, not universal figures.
- **Transfer learning relies on ImageNet pretraining.** MobileNetV2 and ResNet-18 inherit whatever biases and coverage gaps exist in ImageNet-1K; the accuracy gains reported here are conditional on that pretraining being available.
- **The Gradio demo is a portfolio/educational artifact**, not a production computer-vision deployment — there's no batching, rate limiting, monitoring, or adversarial-input handling.
- **The custom domain (`visionbench.leoalavi.dev`) redirects to the Hugging Face Space** and depends on the Space container staying awake; if the Space is asleep or down, the custom domain will be unavailable too.
- **The original models are not part of the deployed app.** Use `predict.py`, `gradcam.py` or the notebook, which also holds the INT8 experiments.

<br/>

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:0f172a,30:EE4C2C,60:F7931E,100:0f172a&height=2" width="100%"/>

<br/>

## Acknowledgements

Built with the support of the open-source community. This project benefits from:

- [PyTorch](https://pytorch.org/) — Deep learning framework and pretrained model weights.
- [Hugging Face](https://huggingface.co/) — Transformers library, model hosting and Spaces deployment infrastructure.
- [Gradio](https://www.gradio.app/) — Interactive demo framework.

<br/>

<div align="center">

### `> ping --author`

```text
> Target     : Leo Alavi — Software Engineer | Applied AI
> University : Macquarie University, Sydney, NSW
> Major      : B.IT — Artificial Intelligence & Web/App Development
> Status     : [●] ONLINE — open to grad & junior opportunities
```

[![Live Demo](https://img.shields.io/badge/Live_Demo-Hugging_Face_Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=ffffff&labelColor=0f172a)](https://visionbench.leoalavi.dev)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-EE4C2C?style=for-the-badge&logo=linkedin&logoColor=ffffff&labelColor=0f172a)](https://www.linkedin.com/in/leo-alavi/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-F7931E?style=for-the-badge&logo=github&logoColor=ffffff&labelColor=0f172a)](https://github.com/leoalavi)
[![Email](https://img.shields.io/badge/Email-Contact-f59e0b?style=for-the-badge&logo=gmail&logoColor=09090b&labelColor=0f172a)](mailto:leo@leoalavi.dev)

<br/>

*VisionBench is an independent, open-source portfolio project by Leo Alavi.*

</div>
