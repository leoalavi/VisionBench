"""Gradio tabs for the live comparison and the measured results. Mounted by app.py."""

from __future__ import annotations

import logging
import time

import gradio as gr

from .artifacts import weights_path
from .inference import VisionService
from .registry import DEFAULT_CLASSIFIER, REGIME_LABELS, get_spec, list_specs
from .report import build_summary

log = logging.getLogger(__name__)

HEADERS = ["Model", "Method", "Prediction", "Score", "Runner-up", "Time"]


def variants() -> dict[str, tuple[str, str]]:
    """Display label -> (model, regime): modern, commercially usable, shipped weights only."""
    out = {}
    # The recommended classifier comes first, so it is also the default to explain.
    for spec in sorted(list_specs(commercial_only=True, modern_only=True), key=lambda s: s.key != DEFAULT_CLASSIFIER):
        for regime in ("linear_probe", "zero_shot"):
            shipped = regime == "zero_shot" or weights_path(spec, regime).exists()
            if regime in spec.regimes and shipped:
                out[f"{spec.display_name} · {REGIME_LABELS[regime]}"] = (spec.key, regime)
    return out


def compare(service: VisionService, image, selected: list[str]) -> list[list[str]]:
    """One table row per selected model. A model that fails reports it in its own row."""
    if image is None or not selected:
        return []
    choices, rows = variants(), []
    for label in dict.fromkeys(selected):   # a crafted request could repeat a model
        key, regime = choices[label]
        row = [get_spec(key).display_name, REGIME_LABELS[regime]]
        try:
            service.classify(image, key, regime)   # untimed: loads the model and warms up the device
            t0 = time.perf_counter()
            first, second = service.classify(image, key, regime, top_k=2).predictions
            ms = (time.perf_counter() - t0) * 1000
            rows.append([*row, first.label, f"{first.score:.1%}",
                         f"{second.label} ({second.score:.1%})", f"{ms:.0f} ms"])
        except Exception:
            log.exception("VisionBench comparison failed for %s", label)
            rows.append([*row, "unavailable", "", "", ""])
    return rows


def zero_shot(service: VisionService, image, text: str) -> dict[str, float]:
    labels = list(dict.fromkeys(t.strip() for t in text.split(",") if t.strip()))
    if image is None or not labels:
        return {}
    if len(labels) < 2:
        raise gr.Error("Enter at least two labels, separated by commas.")
    try:
        result = service.classify_zero_shot(image, labels[:20], top_k=20)
    except Exception as exc:
        log.exception("Zero-shot classification failed")
        raise gr.Error("SigLIP 2 could not be loaded. Check the logs for details.") from exc
    return {s.label: s.score for s in result.predictions}


def explain(service: VisionService, image, label: str):
    if image is None:
        return None, ""
    try:
        picture, name = service.explain(image, *variants()[label])
    except Exception as exc:
        log.exception("Explanation failed for %s", label)
        raise gr.Error(f"Could not explain {label}. Check the logs for details.") from exc
    return picture, f"Regions that most influenced the score for **{name}**."


def build_demo_tab(service: VisionService, examples: list[str]) -> None:
    names = list(variants())
    explainable = [n for n, (_, regime) in variants().items() if regime == "linear_probe"]

    gr.Markdown(
        "### Classify one image with every model\n"
        "**Linear probe** models have a frozen backbone and a small head trained on CIFAR-10. "
        "**Zero-shot** uses SigLIP 2 with no CIFAR-10 training at all. The first run "
        "downloads the pretrained weights, so it takes longer.\n\n"
        "> The CIFAR-10 heads know ten classes only and will force any image into one of them."
    )
    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(type="pil", label="Image", height=280)
            if examples:
                gr.Examples(examples=[[p] for p in examples], inputs=image)
        with gr.Column(scale=2):
            chosen = gr.CheckboxGroup(names, value=names, label="Models")
            compare_btn = gr.Button("Classify", variant="primary")
            table = gr.Dataframe(headers=HEADERS, interactive=False, wrap=True,
                                 column_widths=["20%", "17%", "20%", "12%", "19%", "12%"])
    compare_btn.click(lambda i, s: compare(service, i, s), [image, chosen], table,
                      api_name="classify")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Zero-shot with your own labels\n"
                        "Scores are relative to the labels you enter and have **not** been "
                        "evaluated for accuracy outside CIFAR-10.")
            labels = gr.Textbox("cat, dog, car, boat", label="Labels, separated by commas")
            zero_btn = gr.Button("Score labels")
            scores = gr.Label(num_top_classes=10, label="SigLIP 2 scores")
        if explainable:
            with gr.Column():
                gr.Markdown("### Explain a prediction\nGrad-CAM for ConvNeXt, attention rollout for "
                            "DINOv2 and token Grad-CAM for SigLIP 2.")
                model = gr.Dropdown(explainable, value=explainable[0], label="Model")
                explain_btn = gr.Button("Explain")
                heatmap = gr.Image(label="Heatmap", height=280)
                caption = gr.Markdown()
                explain_btn.click(lambda i, m: explain(service, i, m), [image, model],
                                  [heatmap, caption], api_name="explain")
    zero_btn.click(lambda i, t: zero_shot(service, i, t), [image, labels], scores,
                   api_name="zero_shot")


def build_results_tab() -> None:
    gr.Markdown(
        "## Measured results\n\n"
        "**Recommended: DINOv2 ViT-S/14 with a linear probe.** It has the highest validation and "
        "test accuracy, the lowest CPU memory use and an Apache-2.0 licence. SigLIP 2 is the "
        "choice when labels change, because it needs no training.\n\n"
        + build_summary(modern_only=True) + "\n\n"
        "± is the 95% interval from test-set sampling only, and each trained result is a single "
        "run. Latency is the median for one image on an Apple M4. ConvNeXt V2 is measured but not "
        "served in this demo, because its weights are non-commercial."
    )
