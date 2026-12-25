"""Explanations matched to each architecture.

gradcam            CNNs: gradient-weighted activations of the last conv stage.
token_gradcam      SigLIP: the same idea on patch tokens before attention pooling.
attention_rollout  DINOv2: gradient-weighted attention rollout to the CLS token
                   (Chefer et al., 2021). Its classifier reads only the CLS token, so
                   the final patch tokens receive no gradient and Grad-CAM would be blank.

Heatmaps show where a score is sensitive. They are not proof of reasoning.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .registry import get_spec

MAX_OVERLAY_SIDE = 1024   # blending works in floating point, so full-size photos cost gigabytes


def _normalize(cam: torch.Tensor) -> np.ndarray:
    cam = cam.detach().float().cpu()
    cam = cam - cam.min()
    peak = cam.max()
    return (cam / peak if peak > 0 else cam).numpy()


def _gradcam(model, pixels, target):
    captured = {}
    handle = model.backbone.spatial_layer.register_forward_hook(
        lambda _m, _i, out: captured.update(act=out))
    try:
        logits = model(pixels)
    finally:
        handle.remove()
    target = int(logits[0].argmax()) if target is None else target
    act = captured["act"]
    grad = torch.autograd.grad(logits[0, target], act)[0]
    if act.ndim == 4:                                   # CNN: (B, C, H, W)
        cam = (grad.mean((2, 3), keepdim=True) * act).sum(1)[0]
    else:                                               # ViT without CLS: (B, N, C)
        cam = (grad.mean(1, keepdim=True) * act).sum(-1)[0]
        side = int(cam.numel() ** 0.5)
        cam = cam.reshape(side, side)
    return cam.clamp_min(0), target, logits


def _attention_rollout(model, pixels, target):
    net = model.backbone.net
    previous = net.config._attn_implementation
    net.set_attn_implementation("eager")                # SDPA does not return attentions
    try:
        out = net(pixels, output_attentions=True)
        logits = model.head(out.pooler_output)
        target = int(logits[0].argmax()) if target is None else target
        grads = torch.autograd.grad(logits[0, target], out.attentions)
    finally:
        net.set_attn_implementation(previous)
    n = out.attentions[0].shape[-1]
    relevance = torch.eye(n, device=pixels.device)
    for attn, grad in zip(out.attentions, grads):
        relevance = relevance + (attn * grad)[0].clamp_min(0).mean(0) @ relevance
    cam = relevance[0, 1:]                              # what CLS drew from each patch
    side = int(cam.numel() ** 0.5)
    return cam.reshape(side, side), target, logits


def explain(model, key: str, pixels: torch.Tensor,
            target: int | None = None) -> tuple[np.ndarray, int, torch.Tensor]:
    """Return (heatmap in [0, 1], explained class index, logits) for one image."""
    method = get_spec(key).explain_method
    # Backbones are frozen, so the input must require grad to build a graph.
    pixels = pixels.detach().clone().requires_grad_(True)
    fn = _attention_rollout if method == "attention_rollout" else _gradcam
    with torch.enable_grad():
        cam, target, logits = fn(model, pixels, target)
    return _normalize(cam), target, logits.detach()


def overlay(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a heatmap over the same centre square that the model saw."""
    import matplotlib

    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    base = image.convert("RGB").crop((left, top, left + side, top + side))
    size = min(max(side, 224), MAX_OVERLAY_SIDE)
    base = np.asarray(base.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)
    heat = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
        (size, size), Image.Resampling.BILINEAR)
    color = matplotlib.colormaps["jet"](np.asarray(heat))[..., :3] * 255
    return Image.fromarray((alpha * color + (1 - alpha) * base).astype(np.uint8))
