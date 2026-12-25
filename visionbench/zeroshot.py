"""SigLIP 2 image-text similarity and zero-shot classification."""

from __future__ import annotations

import torch
from torch import nn

from .backbones import l2_normalize, load_pinned
from .registry import DEFAULT_IMAGE_TEXT, ModelSpec, get_spec

DEFAULT_TEMPLATE = "This is a photo of {label}."
MAX_TEXT_TOKENS = 64   # SigLIP was trained with fixed-length padding


class ImageTextModel(nn.Module):
    """Full SigLIP 2 model with its learned similarity scale and bias."""

    def __init__(self, net: nn.Module, tokenizer):
        super().__init__()
        self.net = net
        self.tokenizer = tokenizer

    def embed(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.net.get_image_features(pixel_values=pixels).pooler_output

    def embed_text(self, texts: list[str]) -> torch.Tensor:
        # SigLIP 2 was trained on lower-cased text.
        tokens = self.tokenizer([t.lower() for t in texts], padding="max_length",
                                max_length=MAX_TEXT_TOKENS, truncation=True, return_tensors="pt")
        ids = tokens["input_ids"].to(self.net.logit_scale.device)
        return l2_normalize(self.net.get_text_features(input_ids=ids).pooler_output)

    def similarity_logits(self, image_embeds: torch.Tensor,
                          text_embeds: torch.Tensor) -> torch.Tensor:
        """(images, texts) logits. ``sigmoid`` of each is an independent match score."""
        cosine = l2_normalize(image_embeds) @ text_embeds.T
        return cosine * self.net.logit_scale.exp() + self.net.logit_bias


def load_image_text_model(key: str = DEFAULT_IMAGE_TEXT) -> ImageTextModel:
    from transformers import AutoTokenizer, SiglipModel

    spec: ModelSpec = get_spec(key)
    if "zero_shot" not in spec.regimes:
        raise ValueError(f"{key} has no text encoder, so it cannot run zero-shot")
    net = load_pinned(SiglipModel, spec)
    net.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
    return ImageTextModel(net, tokenizer).train(False)


def prompts(labels: list[str] | tuple[str, ...], template: str = DEFAULT_TEMPLATE) -> list[str]:
    """Fill the template. Labels are expected to be bare nouns ("cat")."""
    if "{label}" not in template:
        raise ValueError("template must contain '{label}'")
    return [template.format(label=label) for label in labels]
