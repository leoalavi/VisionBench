"""Locations and I/O for trained VisionBench weights.

Linear heads are a few KB and are versioned with the code. Heads trained on
non-commercial backbones, and fine-tuned layers, stay in the git-ignored
checkpoints/ directory.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .data import ROOT
from .registry import ModelSpec

HEAD_DIR = Path(__file__).resolve().parent / "heads"
LOCAL_DIR = ROOT / "checkpoints" / "visionbench"


def weights_path(spec: ModelSpec, regime: str) -> Path:
    if regime == "linear_probe" and spec.license.commercial_use:
        return HEAD_DIR / f"{spec.key}.safetensors"
    return LOCAL_DIR / f"{spec.key}__{regime}.safetensors"


def save_weights(spec: ModelSpec, regime: str, state: dict[str, torch.Tensor]) -> Path:
    path = weights_path(spec, regime)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.detach().cpu().contiguous().clone() for k, v in state.items()}, path,
        metadata={"model": spec.key, "regime": regime, "backbone_license": spec.license.name,
                  "backbone": f"{spec.repo or 'torchvision'}@{spec.revision or 'IMAGENET1K_V1'}"},
    )
    return path


def load_weights(spec: ModelSpec, regime: str) -> dict[str, torch.Tensor]:
    path = weights_path(spec, regime)
    if not path.exists():
        raise FileNotFoundError(
            f"No {regime} weights for {spec.key} at {path}. Create them with: "
            f"python -m visionbench run configs/visionbench/{spec.key}__{regime}.toml"
        )
    return load_file(path)
