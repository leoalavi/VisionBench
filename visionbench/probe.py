"""Frozen-backbone evaluation: cached features plus a linear head.

The head is L2-regularised multinomial logistic regression fitted with L-BFGS.
The problem is convex, so there is no epoch budget or learning rate to tune and
every backbone gets the same treatment. Only the regularisation strength is
chosen, on validation data.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .backbones import build_classifier, build_transform
from .data import FEATURE_DIR, ArrayDataset
from .metrics import classification_metrics
from .registry import ModelSpec


def _cache_path(spec: ModelSpec, name: str) -> Path:
    # Anything that changes the features changes the file name.
    identity = repr((spec.repo, spec.revision, spec.mean, spec.std,
                     spec.interpolation, spec.input_size))
    digest = hashlib.sha256(identity.encode()).hexdigest()[:10]
    return FEATURE_DIR / f"{spec.key}-{name}-{digest}.npy"


def extract_features(spec: ModelSpec, images: np.ndarray, name: str, device: torch.device,
                     batch_size: int = 128, workers: int = 4) -> np.ndarray:
    """Embed every image once. Cached on disk; takes no labels."""
    path = _cache_path(spec, name)
    if path.exists():
        cached = np.load(path)
        if len(cached) == len(images):
            return cached

    model = build_classifier(spec.key).to(device)
    loader = DataLoader(
        ArrayDataset(images, np.zeros(len(images), dtype=np.int64), build_transform(spec)),
        batch_size=batch_size, num_workers=workers,
    )
    feats = np.empty((len(images), spec.embed_dim), dtype=np.float32)
    start, t0 = 0, time.time()
    with torch.inference_mode():
        for i, (x, _) in enumerate(loader):
            out = model.embed(x.to(device)).float().cpu().numpy()
            feats[start:start + len(out)] = out
            start += len(out)
            if i % 50 == 49:
                print(f"  [{spec.key}/{name}] {start}/{len(images)} "
                      f"({start / (time.time() - t0):.0f} img/s)", flush=True)
    seconds = time.time() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    path.with_suffix(".json").write_text(json.dumps(
        {"seconds": round(seconds, 1), "images": len(images), "device": str(device)}))
    return feats


def extraction_timing(spec: ModelSpec, name: str) -> dict | None:
    """Wall-clock cost recorded when the cached features were first computed."""
    path = _cache_path(spec, name).with_suffix(".json")
    return json.loads(path.read_text()) if path.exists() else None


def fit_head(x: torch.Tensor, y: torch.Tensor, l2: float, num_classes: int = 10,
             max_iter: int = 200) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (weight, bias) in the original feature space."""
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    z = (x - mean) / std
    w = torch.zeros(num_classes, x.shape[1], requires_grad=True)
    b = torch.zeros(num_classes, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z @ w.T + b, y) + 0.5 * l2 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    # Fold the standardisation into the head so inference needs only a Linear layer.
    weight = (w / std).detach()
    return weight, (b - weight @ mean).detach()


def predict_head(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> np.ndarray:
    return (x @ weight.T + bias).argmax(1).numpy()


def select_head(x_train, y_train, x_val, y_val, l2_grid: list[float]) -> dict:
    """Pick the L2 strength by validation accuracy. Never receives test data."""
    trials, best = [], None
    for l2 in sorted(l2_grid, reverse=True):   # ties go to the stronger regulariser
        weight, bias = fit_head(x_train, y_train, l2)
        metrics = classification_metrics(y_val.numpy(), predict_head(x_val, weight, bias))
        trials.append({"l2": l2, "val_accuracy": metrics["accuracy"]})
        print(f"  l2={l2:g}  val_acc={metrics['accuracy']:.2f}%", flush=True)
        if best is None or metrics["accuracy"] > best["val"]["accuracy"]:
            best = {"l2": l2, "weight": weight, "bias": bias, "val": metrics}
    best["trials"] = trials
    return best
