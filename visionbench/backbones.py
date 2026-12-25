"""Backbone adapters: every model exposes ``embed(pixels) -> (B, embed_dim)``.

A uniform embedding contract is what lets linear probes, fine-tuning, latency
measurement and the inference service share one code path.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch import nn
from torchvision.transforms import InterpolationMode

from model_utils import IMAGENET_MEAN, IMAGENET_STD

from .registry import ModelSpec, get_spec

NUM_CLASSES = 10


def center_square(image: Image.Image) -> Image.Image:
    """Crop before resizing: enlarging a very thin image first could exhaust memory."""
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side))


def historical_transform() -> T.Compose:
    """The original benchmark preprocessing (see scripts/measure_model.py)."""
    return T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def build_transform(spec: ModelSpec) -> T.Compose:
    """Evaluation transform: identical geometry for every model.

    The central square is resized to the input size, so CIFAR images, which are
    already square, are never cropped. Only interpolation and normalisation follow the
    checkpoint's published preprocessing.
    """
    return T.Compose([
        T.Lambda(center_square),
        T.Resize((spec.input_size, spec.input_size), InterpolationMode(spec.interpolation),
                 antialias=True),
        T.ToTensor(),
        T.Normalize(spec.mean, spec.std),
    ])


class Backbone(nn.Module):
    """Wraps a pretrained network; ``spatial_layer`` is used for explanations."""

    def __init__(self, net: nn.Module, trainable: Callable[[nn.Module], list[nn.Module]],
                 spatial_layer: nn.Module):
        super().__init__()
        self.net = net
        self._trainable = trainable
        # Stored in a tuple so nn.Module does not register the layer twice.
        self._spatial_layer = (spatial_layer,)

    @property
    def spatial_layer(self) -> nn.Module:
        return self._spatial_layer[0]

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        out = self.net(pixels)
        return out if isinstance(out, torch.Tensor) else out.pooler_output

    def finetune_modules(self) -> list[nn.Module]:
        """Last stage of the network: the part unfrozen for fine-tuning."""
        return self._trainable(self.net)


class Classifier(nn.Module):
    """Backbone plus linear head."""

    def __init__(self, backbone: Backbone, embed_dim: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(embed_dim, num_classes)

    def embed(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixels)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(pixels))


def _torchvision_resnet18(spec: ModelSpec, pretrained: bool) -> Backbone:
    from torchvision.models import ResNet18_Weights, resnet18

    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    net.fc = nn.Identity()
    return Backbone(net, lambda n: [n.layer4], net.layer4)


def load_pinned(model_cls, spec: ModelSpec) -> nn.Module:
    """Load the pinned revision and refuse partially initialised networks.

    Transformers only warns when a checkpoint lacks a weight and then fills it
    with random values, which would quietly corrupt a benchmark.
    """
    net, info = model_cls.from_pretrained(spec.repo, revision=spec.revision,
                                          output_loading_info=True)
    if info["missing_keys"]:
        raise RuntimeError(f"{spec.repo} is missing weights: {sorted(info['missing_keys'])}")
    return net


def _hf(model_cls, config_cls, spec: ModelSpec, pretrained: bool, tiny: dict) -> nn.Module:
    """Load pinned weights, or a tiny random network for offline tests."""
    return load_pinned(model_cls, spec) if pretrained else model_cls(config_cls(**tiny))


def _hf_convnext(spec: ModelSpec, pretrained: bool) -> Backbone:
    from transformers import ConvNextConfig, ConvNextModel

    net = _hf(ConvNextModel, ConvNextConfig, spec, pretrained,
              {"hidden_sizes": [8, 8, 8, spec.embed_dim], "depths": [1, 1, 1, 1]})
    return Backbone(net, lambda n: [n.encoder.stages[-1], n.layernorm], net.encoder.stages[-1])


def _hf_convnextv2(spec: ModelSpec, pretrained: bool) -> Backbone:
    from transformers import ConvNextV2Config, ConvNextV2Model

    net = _hf(ConvNextV2Model, ConvNextV2Config, spec, pretrained,
              {"hidden_sizes": [8, 8, 8, spec.embed_dim], "depths": [1, 1, 1, 1]})
    return Backbone(net, lambda n: [n.encoder.stages[-1], n.layernorm], net.encoder.stages[-1])


def _hf_dinov2(spec: ModelSpec, pretrained: bool) -> Backbone:
    from transformers import Dinov2Config, Dinov2Model

    net = _hf(Dinov2Model, Dinov2Config, spec, pretrained,
              {"hidden_size": spec.embed_dim, "num_hidden_layers": 2,
               "num_attention_heads": 6, "patch_size": 14})
    return Backbone(net, lambda n: [_transformer_blocks(n)[-1], n.layernorm], net.layernorm)


def _hf_siglip(spec: ModelSpec, pretrained: bool) -> Backbone:
    from transformers import SiglipVisionConfig, SiglipVisionModel

    # Only the image tower: the text tower is loaded by zeroshot.py when needed.
    net = _hf(SiglipVisionModel, SiglipVisionConfig, spec, pretrained,
              {"hidden_size": spec.embed_dim, "num_hidden_layers": 1,
               "num_attention_heads": 12, "intermediate_size": 64, "patch_size": 16})
    return Backbone(net, lambda n: [], net.post_layernorm)


def _transformer_blocks(net: nn.Module) -> nn.ModuleList:
    """Find the transformer block list regardless of Transformers' attribute name."""
    lists = [m for m in net.modules() if isinstance(m, nn.ModuleList)]
    return max(lists, key=len)


BUILDERS: dict[str, Callable[[ModelSpec, bool], Backbone]] = {
    "torchvision_resnet18": _torchvision_resnet18,
    "hf_convnext": _hf_convnext,
    "hf_convnextv2": _hf_convnextv2,
    "hf_dinov2": _hf_dinov2,
    "hf_siglip": _hf_siglip,
}


def build_classifier(key: str, *, pretrained: bool = True) -> Classifier:
    """Frozen backbone with an untrained linear head, in inference mode."""
    spec = get_spec(key)
    model = Classifier(BUILDERS[spec.builder](spec, pretrained), spec.embed_dim)
    model.backbone.requires_grad_(False)
    return model.train(False)


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def model_size_mb(model: nn.Module) -> float:
    """In-memory size of parameters and buffers, in MiB."""
    tensors = [*model.parameters(), *model.buffers()]
    return sum(t.numel() * t.element_size() for t in tensors) / 1024**2
