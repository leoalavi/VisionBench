"""Stable inference interface for applications.

``VisionService`` is the only class a host application needs. Every method
returns a dataclass whose ``to_dict()`` is JSON-serialisable and carries a
schema version, so it can sit behind an HTTP endpoint or a queue unchanged.

Scope matters. A CIFAR-10 head knows ten classes and nothing else, so its
results say so. Zero-shot labels supplied by a caller are marked unevaluated:
the model returns scores for any text, but nobody has measured whether those
scores are right for that caller's domain.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
from PIL import Image

from model_utils import CLASS_NAMES, get_transform, load_model_by_name, select_device

from . import SCHEMA_VERSION
from .artifacts import load_weights
from .backbones import build_classifier, build_transform, center_square, l2_normalize
from .registry import (
    DEFAULT_CLASSIFIER,
    DEFAULT_IMAGE_TEXT,
    ModelSpec,
    get_spec,
    list_specs,
)
from .zeroshot import DEFAULT_TEMPLATE, load_image_text_model, prompts


class LicenseError(PermissionError):
    """Raised when a non-commercial model is requested from a commercial-only service."""


class _Result:
    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, **asdict(self)}


@dataclass(frozen=True)
class Score:
    label: str
    score: float


@dataclass(frozen=True)
class ClassificationResult(_Result):
    model: str
    regime: str
    label_set: str            # "cifar10" or "custom"
    evaluated: bool           # True only if accuracy was measured for this label set
    predictions: list[Score] = field(default_factory=list)


@dataclass(frozen=True)
class EmbeddingResult(_Result):
    """Unit-length vector. Only compare vectors that share ``space``."""
    model: str
    space: str
    dim: int
    vector: list[float] = field(repr=False, default_factory=list)


@dataclass(frozen=True)
class SimilarityResult(_Result):
    """``score`` is an independent sigmoid per text, so scores need not sum to 1."""
    model: str
    scores: list[Score] = field(default_factory=list)


class VisionService:
    """Lazy, cached access to registered models.

    ``commercial_only`` defaults to True: models whose weights forbid commercial
    use are refused unless the caller opts in explicitly.
    """

    def __init__(self, device: torch.device | str | None = None, *, commercial_only: bool = True):
        self.device = torch.device(device) if device else select_device(verbose=False)
        self.commercial_only = commercial_only
        self._models: dict[tuple[str, str], torch.nn.Module] = {}

    def available(self, regime: str | None = None) -> list[ModelSpec]:
        return list_specs(regime=regime, commercial_only=self.commercial_only)

    def _spec(self, key: str, regime: str | None = None) -> ModelSpec:
        spec = get_spec(key)
        if self.commercial_only and not spec.license.commercial_use:
            raise LicenseError(
                f"{spec.display_name} weights are {spec.license.name}. Pass "
                "commercial_only=False only for non-commercial use."
            )
        if regime and regime not in spec.regimes:
            raise ValueError(f"{key} does not support {regime!r}; choose from {spec.regimes}")
        return spec

    # Weights created in inference mode can never be used for gradients, and classify()
    # may be the call that loads the model explain() uses later.
    @torch.inference_mode(False)
    def load(self, key: str, regime: str) -> torch.nn.Module:
        spec = self._spec(key, regime)
        if (key, regime) not in self._models:
            if regime == "historical":
                model = load_model_by_name(spec.legacy_name, self.device)
            elif regime == "zero_shot":
                model = load_image_text_model(key)
            else:
                model = build_classifier(key)
                state = load_weights(spec, regime)
                if regime == "linear_probe":
                    model.head.load_state_dict(state)
                else:
                    _, unexpected = model.load_state_dict(state, strict=False)
                    if unexpected:
                        raise RuntimeError(f"Unexpected fine-tuned weights: {unexpected}")
            self._models[key, regime] = model.to(self.device).train(False)
        return self._models[key, regime]

    def _pixels(self, spec: ModelSpec, image: Image.Image, regime: str) -> torch.Tensor:
        transform = (get_transform(spec.legacy_name) if regime == "historical"
                     else build_transform(spec))
        return transform(center_square(image).convert("RGB")).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def classify(self, image: Image.Image, model: str = DEFAULT_CLASSIFIER,
                 regime: str = "linear_probe", top_k: int = 5) -> ClassificationResult:
        """Classify into the ten CIFAR-10 classes."""
        if regime == "zero_shot":
            return self.classify_zero_shot(image, list(CLASS_NAMES), model=model, top_k=top_k)
        spec = self._spec(model, regime)
        logits = self.load(model, regime)(self._pixels(spec, image, regime))[0]
        return ClassificationResult(model, regime, "cifar10", True,
                                    _top(logits.softmax(0), CLASS_NAMES, top_k))

    @torch.inference_mode()
    def classify_zero_shot(self, image: Image.Image, labels: list[str],
                           model: str = DEFAULT_IMAGE_TEXT, template: str = DEFAULT_TEMPLATE,
                           top_k: int = 5) -> ClassificationResult:
        """Rank arbitrary labels. Scores are relative to the labels supplied."""
        if not labels:
            raise ValueError("labels must not be empty")
        logits = self._similarity(image, prompts(labels, template), model)
        is_cifar = tuple(labels) == CLASS_NAMES and template == DEFAULT_TEMPLATE
        return ClassificationResult(model, "zero_shot", "cifar10" if is_cifar else "custom",
                                    is_cifar, _top(logits.softmax(0), labels, top_k))

    @torch.inference_mode()
    def similarity(self, image: Image.Image, texts: list[str],
                   model: str = DEFAULT_IMAGE_TEXT) -> SimilarityResult:
        """Independent image-text match score for each text."""
        if not texts:
            raise ValueError("texts must not be empty")
        scores = self._similarity(image, texts, model).sigmoid()
        return SimilarityResult(model, _top(scores, texts, len(texts)))

    def _similarity(self, image, texts, key) -> torch.Tensor:
        spec = self._spec(key, "zero_shot")
        net = self.load(key, "zero_shot")
        return net.similarity_logits(net.embed(self._pixels(spec, image, "zero_shot")),
                                     net.embed_text(texts))[0]

    @torch.inference_mode()
    def embed(self, image: Image.Image, model: str = DEFAULT_CLASSIFIER) -> EmbeddingResult:
        """Image embedding from the frozen backbone, for search or clustering."""
        spec = self._spec(model)
        # Reuse a loaded model: the backbone is identical and frozen in these regimes.
        net = next((self._models[model, r] for r in ("zero_shot", "linear_probe", "backbone")
                    if (model, r) in self._models), None)
        if net is None:   # embeddings need no trained head
            net = self._models[model, "backbone"] = build_classifier(model).to(self.device)
        vector = l2_normalize(net.embed(self._pixels(spec, image, "linear_probe")))[0]
        return EmbeddingResult(model, _space(spec), len(vector), vector.cpu().tolist())

    @torch.inference_mode()
    def embed_text(self, text: str, model: str = DEFAULT_IMAGE_TEXT) -> EmbeddingResult:
        """Text embedding in the same space as ``embed(image, model)``."""
        spec = self._spec(model, "zero_shot")
        vector = self.load(model, "zero_shot").embed_text([text])[0]
        return EmbeddingResult(model, _space(spec), len(vector), vector.cpu().tolist())

    def explain(self, image: Image.Image, model: str, regime: str = "linear_probe"):
        """Return (overlay image, explained class name) for a CIFAR-10 classifier."""
        from .explain import explain, overlay

        spec = self._spec(model, regime)
        if regime not in ("linear_probe", "fine_tuned"):
            raise ValueError("Explanations need a trained classification head")
        heat, target, _ = explain(self.load(model, regime), model,
                                  self._pixels(spec, image, regime))
        return overlay(image, heat), CLASS_NAMES[target]


def _space(spec: ModelSpec) -> str:
    """Identifies an embedding space; changes whenever the weights change."""
    return f"{spec.repo or 'torchvision/' + spec.key}@{(spec.revision or 'IMAGENET1K_V1')[:12]}"


def _top(scores: torch.Tensor, labels, k: int) -> list[Score]:
    values, index = scores.cpu().float().topk(min(k, len(labels)))
    return [Score(labels[i], float(v)) for v, i in zip(values, index.tolist())]
