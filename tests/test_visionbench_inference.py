"""VisionBench: backbones, explanations and the application interface.

Networks are tiny and randomly initialised, so nothing is downloaded. These
tests cover contracts, not accuracy.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from model_utils import CLASS_NAMES
from visionbench import inference
from visionbench.backbones import (
    build_classifier,
    build_transform,
    count_params,
    historical_transform,
)
from visionbench.explain import explain, overlay
from visionbench.finetune import prepare, trainable_state
from visionbench.inference import LicenseError, VisionService
from visionbench.registry import get_spec, list_specs
from visionbench.zeroshot import ImageTextModel, prompts

ALL = [s.key for s in list_specs()]
FINETUNABLE = [s.key for s in list_specs(regime="fine_tuned")]


def _tiny_siglip() -> ImageTextModel:
    from transformers import SiglipConfig, SiglipModel

    small = {"hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
             "intermediate_size": 16}
    net = SiglipModel(SiglipConfig(text_config={**small, "vocab_size": 64, "projection_size": 16},
                                   vision_config={**small, "patch_size": 16}))

    def tokenizer(texts, **kwargs):
        ids = [[(ord(c) % 60) + 2 for c in t[:64].ljust(kwargs["max_length"])] for t in texts]
        return {"input_ids": torch.tensor(ids)}

    return ImageTextModel(net, tokenizer).train(False)


@pytest.fixture()
def service(monkeypatch) -> VisionService:
    """A service whose weights are random but whose code paths are real."""
    monkeypatch.setattr(inference, "build_classifier",
                        lambda key: build_classifier(key, pretrained=False))
    monkeypatch.setattr(inference, "load_weights", lambda spec, regime: {
        "weight": torch.randn(10, spec.embed_dim), "bias": torch.zeros(10)})
    monkeypatch.setattr(inference, "load_image_text_model", lambda key: _tiny_siglip())
    return VisionService("cpu")


@pytest.mark.parametrize("key", ALL)
def test_backbone_contract(key: str, dummy_pil_image) -> None:
    spec = get_spec(key)
    model = build_classifier(key, pretrained=False)
    x = build_transform(spec)(dummy_pil_image).unsqueeze(0)
    assert x.shape == (1, 3, 224, 224)
    assert model.embed(x).shape == (1, spec.embed_dim)
    assert model(x).shape == (1, 10)
    assert count_params(model, trainable_only=True) == 10 * (spec.embed_dim + 1)


@pytest.mark.parametrize("key", FINETUNABLE)
def test_finetuning_updates_only_the_last_stage(key: str) -> None:
    model = prepare(get_spec(key), pretrained=False)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    names = set(trainable_state(model))
    assert 2 < len(names) < len(before)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    model(torch.randn(2, 3, 224, 224)).square().sum().backward()
    opt.step()
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed and changed <= names
    assert any(n.startswith("backbone") for n in changed)


def test_siglip_rejects_finetuning() -> None:
    with pytest.raises(ValueError, match="does not support fine-tuning"):
        prepare(get_spec("siglip2-base"), pretrained=False)


@pytest.mark.parametrize("key", ALL)
def test_explanations_are_valid_heatmaps(key: str) -> None:
    torch.manual_seed(0)
    model = build_classifier(key, pretrained=False)
    side = {"dinov2-small": 16, "siglip2-base": 14}.get(key, 7)
    heat, target, logits = explain(model, key, torch.randn(1, 3, 224, 224), target=3)
    assert target == 3 and logits.shape == (1, 10)
    assert heat.shape == (side, side)
    assert np.isfinite(heat).all() and 0 <= heat.min() <= heat.max() <= 1
    assert not any(p.grad is not None for p in model.parameters())


def test_attention_rollout_restores_attention_implementation() -> None:
    model = build_classifier("dinov2-small", pretrained=False)
    before = model.backbone.net.config._attn_implementation
    explain(model, "dinov2-small", torch.randn(1, 3, 224, 224))
    assert model.backbone.net.config._attn_implementation == before


@pytest.mark.parametrize("key", ["resnet18", "dinov2-small"])
def test_explain_works_after_classify(service, dummy_pil_image, key) -> None:
    """Models are cached by whichever call comes first, so both orders must work."""
    service.classify(dummy_pil_image, key)
    picture, _ = service.explain(dummy_pil_image, key)
    assert picture.size[0] == picture.size[1]


@pytest.mark.parametrize("regime", ["linear_probe", "historical"])
@pytest.mark.parametrize("size", [(20_000, 1), (1, 20_000)])
def test_thin_images_are_never_enlarged_before_cropping(monkeypatch, regime, size) -> None:
    resized, original = [], Image.Image.resize

    def spy(self, target, *args, **kwargs):
        resized.append(target)
        return original(self, target, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "resize", spy)
    pixels = VisionService("cpu")._pixels(get_spec("resnet18"), Image.new("RGB", size), regime)
    assert pixels.shape == (1, 3, 224, 224)
    assert resized and max(max(t) for t in resized) <= 256


def test_overlay_size_is_bounded() -> None:
    assert overlay(Image.new("RGB", (3000, 2500)), np.zeros((7, 7))).size == (1024, 1024)


def test_overlay_is_square() -> None:
    assert overlay(Image.new("RGB", (400, 300)), np.zeros((7, 7))).size == (300, 300)


# ----- Application interface ----------------------------------------------

def test_classify_result_is_serialisable_and_scoped(service, dummy_pil_image) -> None:
    out = json.loads(json.dumps(service.classify(dummy_pil_image, "dinov2-small").to_dict()))
    assert out["schema_version"] == "1.0"
    assert out["label_set"] == "cifar10" and out["evaluated"] is True
    assert len(out["predictions"]) == 5
    assert {p["label"] for p in out["predictions"]} <= set(CLASS_NAMES)


def test_custom_labels_are_marked_unevaluated(service, dummy_pil_image) -> None:
    out = service.classify_zero_shot(dummy_pil_image, ["a library", "a lecture slide"])
    assert out.label_set == "custom" and out.evaluated is False
    assert sum(p.score for p in out.predictions) == pytest.approx(1, abs=1e-4)
    assert service.classify(dummy_pil_image, "siglip2-base", "zero_shot").evaluated is True


def test_similarity_scores_are_independent(service, dummy_pil_image) -> None:
    alone = service.similarity(dummy_pil_image, ["cat"]).scores[0].score
    together = {s.label: s.score
                for s in service.similarity(dummy_pil_image, ["cat", "dog"]).scores}
    assert together["cat"] == pytest.approx(alone, abs=1e-5)


def test_embeddings_are_unit_length_and_need_no_head(service, monkeypatch, dummy_pil_image) -> None:
    def fail(*_):
        raise AssertionError("embeddings must not load a head")
    monkeypatch.setattr(inference, "load_weights", fail)
    out = service.embed(dummy_pil_image, "dinov2-small")
    assert out.dim == 384 == len(out.vector)
    assert np.linalg.norm(out.vector) == pytest.approx(1, abs=1e-4)
    assert out.space.startswith("facebook/dinov2-small@")


def test_image_and_text_embeddings_share_a_space(service, dummy_pil_image) -> None:
    text = service.embed_text("a cat")
    image = service.embed(dummy_pil_image, "siglip2-base")
    assert (text.space, text.dim) == (image.space, image.dim)


def test_commercial_service_refuses_non_commercial_weights(service, dummy_pil_image) -> None:
    for call in (service.classify, service.embed):
        with pytest.raises(LicenseError, match="CC-BY-NC"):
            call(dummy_pil_image, "convnextv2-tiny")
    service.commercial_only = False
    assert service.embed(dummy_pil_image, "convnextv2-tiny").dim == 768


def _assert_cli_exits(main, *args) -> None:
    with pytest.raises(SystemExit) as stop:
        main(*args)
    assert stop.value.code not in (0, None)


def test_invalid_requests_are_rejected(service, dummy_pil_image, tmp_path, monkeypatch) -> None:
    import predict
    from visionbench.__main__ import main

    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    _assert_cli_exits(main, ["classify", str(broken)])
    _assert_cli_exits(main, ["classify", "examples/cat.png", "--model", "unknown"])
    for bad in (["--image", str(broken), "--top-k", "11"], ["--image", "missing.png"], ["--test-samples", "0"]):
        monkeypatch.setattr("sys.argv", ["predict.py", *bad])
        _assert_cli_exits(predict.main)

    with pytest.raises(ValueError, match="does not support"):
        service.classify(dummy_pil_image, "dinov2-small", "zero_shot")
    with pytest.raises(ValueError, match="must not be empty"):
        service.classify_zero_shot(dummy_pil_image, [])
    with pytest.raises(ValueError, match="label"):
        prompts(["cat"], "no placeholder")


def test_similarity_formula_uses_learned_scale_and_bias() -> None:
    net = SimpleNamespace(logit_scale=torch.tensor(0.0), logit_bias=torch.tensor(-1.0))
    model = ImageTextModel.__new__(ImageTextModel)
    torch.nn.Module.__init__(model)
    object.__setattr__(model, "net", net)
    logits = model.similarity_logits(torch.tensor([[2.0, 0.0]]), torch.eye(2))
    assert logits.tolist() == [[0.0, -1.0]]


def test_historical_inference_uses_the_benchmark_preprocessing() -> None:
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8))
    pixels = VisionService("cpu")._pixels(get_spec("resnet18"), image, "historical")
    assert torch.equal(pixels[0], historical_transform()(image))
