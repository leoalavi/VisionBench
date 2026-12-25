"""
VisionBench – Computer Vision Model Benchmark
=============================================
Gradio demo for Hugging Face Spaces.

Modern vision backbones, side by side on one image:
  · DINOv2 ViT-S/14   — linear probe
  · SigLIP 2 Base/16  — linear probe and zero-shot
  · ConvNeXt Tiny     — linear probe

The original study (Custom CNN, MobileNetV2, ResNet-18) is not part of the demo.
It stays available through predict.py, gradcam.py and the notebook.

Pretrained weights are downloaded from the HF Hub on first use and cached
for the lifetime of the Space container.

Author : Leo Alavi  (leo@leoalavi.dev)
License: MIT
"""

from __future__ import annotations

import logging
from pathlib import Path

import gradio as gr
from PIL import Image

from model_utils import MAX_IMAGE_PIXELS, select_device
from visionbench.demo import build_demo_tab, build_results_tab
from visionbench.inference import VisionService

# Gradio decodes uploads before any handler runs, so the limit has to be set in
# Pillow. Pillow warns above this value and refuses the image above twice this value.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS // 2

logging.basicConfig(
    level=logging.INFO,
    format="[visionbench] %(levelname)s: %(message)s",
)

EXAMPLE_IMAGES = sorted(str(p) for p in (Path(__file__).parent / "examples").glob("*.png"))

_ABOUT = """
## About VisionBench

VisionBench answers a practical question: **which pretrained vision model should a product use?**
It compares modern backbones on accuracy, latency, memory, size and licence, not accuracy alone.

### How it was measured

- **Leakage-free protocol:** 45,000 training and 5,000 validation images. The 10,000 CIFAR-10 test
  images were scored only after every model choice was fixed.
- **Frozen backbones:** a linear probe trains only a small head, so results come from the pretrained
  features and training takes minutes on a laptop.
- **Licences checked at the source:** models with non-commercial weights are measured but not served here.
- **Explanations matched to the architecture:** Grad-CAM for CNNs, attention rollout for DINOv2 and
  token Grad-CAM for SigLIP 2.

### Limitations

- The trained heads know the ten CIFAR-10 classes only and force any image into one of them.
- CIFAR-10 images are 32×32. Accuracy on other photos has not been measured.
- Each trained result is a single run, so small gaps between models are not conclusive.
- Scores are model outputs, not calibrated probabilities of being right.

### Links

[Source code](https://github.com/leoalavi/VisionBench)
 · [Protocol and recommendation](https://github.com/leoalavi/VisionBench/blob/main/docs/VISIONBENCH.md)
 · [Model licences](https://github.com/leoalavi/VisionBench/blob/main/docs/MODEL_LICENSES.md)

Built by **Leo Alavi**, software engineer in Sydney:
[Portfolio](https://www.leoalavi.dev)
 · [GitHub](https://github.com/leoalavi)
 · [LinkedIn](https://www.linkedin.com/in/leo-alavi/)
"""

_CSS = """
.title  { text-align: center; }
.sub    { text-align: center; color: #666; font-size: 1rem; margin-bottom: 1rem; }
footer  { display: none !important; }
"""

# Gradio 6 takes the stylesheet in launch(), Gradio 5 in Blocks().
_CSS_IN_LAUNCH = int(gr.__version__.split(".")[0]) >= 6
_BLOCKS_STYLE = {} if _CSS_IN_LAUNCH else {"css": _CSS}
_LAUNCH_STYLE = {"css": _CSS} if _CSS_IN_LAUNCH else {}

with gr.Blocks(title="VisionBench – Computer Vision Model Benchmark", **_BLOCKS_STYLE) as demo:
    gr.Markdown(
        "<h1 class='title'>🔭 VisionBench – Computer Vision Model Benchmark</h1>"
        "<p class='sub'>DINOv2, SigLIP 2 and ConvNeXt "
        "compared on accuracy, speed, memory and licence</p>"
    )
    with gr.Tabs():
        with gr.TabItem("🔬 Live Demo"):
            build_demo_tab(VisionService(select_device(verbose=True)), EXAMPLE_IMAGES)
        with gr.TabItem("📊 Results"):
            build_results_tab()
        with gr.TabItem("ℹ️ About"):
            gr.Markdown(_ABOUT)

# HF Spaces imports this module and looks for the `demo` object.
# Calling demo.launch() here also allows `python app.py` to work locally.
if __name__ == "__main__":
    demo.launch(max_file_size="30mb", **_LAUNCH_STYLE)
