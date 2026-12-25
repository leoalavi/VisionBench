"""Model registry: one declarative entry per backbone.

Adding a model means adding a ``ModelSpec`` here. If it needs a new way of
producing embeddings, also add a builder in ``backbones.py``. Nothing in this
module imports torch, so metadata can be read cheaply.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Regime = Literal["historical", "zero_shot", "linear_probe", "fine_tuned"]
REGIMES: tuple[Regime, ...] = ("historical", "zero_shot", "linear_probe", "fine_tuned")

REGIME_LABELS: dict[str, str] = {
    "historical": "Historical checkpoint",
    "zero_shot": "Zero-shot",
    "linear_probe": "Linear probe",
    "fine_tuned": "Fine-tuned",
}

# Recommended models. docs/VISIONBENCH.md#recommendation gives the measurements behind them.
DEFAULT_CLASSIFIER = "dinov2-small"
DEFAULT_IMAGE_TEXT = "siglip2-base"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class License:
    """Licence of the *pretrained weights*, as stated by their publisher."""

    name: str
    commercial_use: bool
    source: str
    note: str = ""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    builder: str                      # name of a builder in backbones.BUILDERS
    regimes: tuple[Regime, ...]
    license: License
    pretraining: str
    embed_dim: int
    explain_method: Literal["gradcam", "attention_rollout", "token_gradcam"]
    repo: str | None = None           # Hugging Face repo id
    revision: str | None = None       # pinned commit, for reproducibility
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    interpolation: Literal["bilinear", "bicubic"] = "bicubic"
    input_size: int = 224
    legacy_name: str | None = None    # key in model_utils.MODEL_REGISTRY


_TORCHVISION = License(
    name="BSD-3-Clause (torchvision)",
    commercial_use=True,
    source="https://github.com/pytorch/vision#pre-trained-model-license",
    note="torchvision warns that weights may carry terms derived from their "
         "training data (ImageNet-1K).",
)

_SPECS: dict[str, ModelSpec] = {}


def register(spec: ModelSpec) -> ModelSpec:
    if spec.key in _SPECS:
        raise ValueError(f"Model key already registered: {spec.key!r}")
    if spec.repo and not spec.revision:
        raise ValueError(f"{spec.key}: Hub models must pin a revision")
    _SPECS[spec.key] = spec
    return spec


def get_spec(key: str) -> ModelSpec:
    try:
        return _SPECS[key]
    except KeyError:
        raise KeyError(f"Unknown model {key!r}. Registered: {sorted(_SPECS)}") from None


def list_specs(*, regime: str | None = None, commercial_only: bool = False,
               modern_only: bool = False) -> list[ModelSpec]:
    """``modern_only`` leaves out backbones carried over from the original study."""
    return [
        s for s in _SPECS.values()
        if (regime is None or regime in s.regimes)
        and (not commercial_only or s.license.commercial_use)
        and (not modern_only or s.legacy_name is None)
    ]


register(ModelSpec(
    key="resnet18",
    display_name="ResNet-18",
    builder="torchvision_resnet18",
    regimes=("historical", "linear_probe", "fine_tuned"),
    license=_TORCHVISION,
    pretraining="ImageNet-1K, supervised",
    embed_dim=512,
    explain_method="gradcam",
    interpolation="bilinear",
    legacy_name="ResNet-18",
))

register(ModelSpec(
    key="convnext-tiny",
    display_name="ConvNeXt Tiny",
    builder="hf_convnext",
    regimes=("linear_probe", "fine_tuned"),
    license=License(
        name="MIT",
        commercial_use=True,
        source="https://github.com/facebookresearch/ConvNeXt#license",
        note="The Hugging Face card says Apache-2.0; both are permissive.",
    ),
    pretraining="ImageNet-1K, supervised",
    embed_dim=768,
    explain_method="gradcam",
    repo="facebook/convnext-tiny-224",
    revision="6166b7613034066690a621d8bf25ffdf181a34f0",
))

register(ModelSpec(
    key="convnextv2-tiny",
    display_name="ConvNeXt V2 Tiny",
    builder="hf_convnextv2",
    regimes=("linear_probe", "fine_tuned"),
    license=License(
        name="CC-BY-NC-4.0",
        commercial_use=False,
        source="https://github.com/facebookresearch/ConvNeXt-V2#license",
        note="The Hugging Face card says Apache-2.0, but the publisher's repository "
             "licenses the pretrained weights as CC-BY-NC. The stricter term is applied.",
    ),
    pretraining="FCMAE, then ImageNet-22K and ImageNet-1K fine-tuning",
    embed_dim=768,
    explain_method="gradcam",
    repo="facebook/convnextv2-tiny-22k-224",
    revision="9cba4896e97bb86b1eb609e482a2149d84f345bc",
))

register(ModelSpec(
    key="dinov2-small",
    display_name="DINOv2 ViT-S/14",
    builder="hf_dinov2",
    regimes=("linear_probe", "fine_tuned"),
    license=License(
        name="Apache-2.0",
        commercial_use=True,
        source="https://github.com/facebookresearch/dinov2#license",
    ),
    pretraining="LVD-142M, self-supervised",
    embed_dim=384,
    explain_method="attention_rollout",
    repo="facebook/dinov2-small",
    revision="ed25f3a31f01632728cabb09d1542f84ab7b0056",
))

register(ModelSpec(
    key="siglip2-base",
    display_name="SigLIP 2 Base/16",
    builder="hf_siglip",
    regimes=("zero_shot", "linear_probe"),
    license=License(
        name="Apache-2.0",
        commercial_use=True,
        source="https://huggingface.co/google/siglip2-base-patch16-224",
        note="The upstream README licenses software as Apache-2.0 and other materials "
             "as CC-BY-4.0. Keep attribution when redistributing.",
    ),
    pretraining="WebLI image-text pairs, sigmoid contrastive",
    embed_dim=768,
    explain_method="token_gradcam",
    repo="google/siglip2-base-patch16-224",
    revision="75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
    mean=(0.5, 0.5, 0.5),
    std=(0.5, 0.5, 0.5),
    interpolation="bilinear",
))
