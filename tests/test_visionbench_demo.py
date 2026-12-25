"""VisionBench: Gradio handlers, exercised without loading real weights."""

from __future__ import annotations

import gradio as gr
import pytest
from PIL import Image

from visionbench import demo
from visionbench.inference import ClassificationResult, Score
from visionbench.registry import DEFAULT_CLASSIFIER, get_spec
from visionbench.report import build_summary


class FakeService:
    def __init__(self, broken: tuple[str, ...] = ()):
        self.broken = broken

    def load(self, key, regime):
        if key in self.broken:
            raise RuntimeError("secret/path/to/weights")

    def classify(self, image, key, regime, top_k=5):
        self.load(key, regime)   # the real service loads on first use
        return ClassificationResult(key, regime, "cifar10", True,
                                    [Score("cat", 0.9), Score("dog", 0.1)])

    def classify_zero_shot(self, image, labels, top_k):
        return ClassificationResult("siglip2-base", "zero_shot", "custom", False,
                                    [Score(label, 1 / len(labels)) for label in labels])


def test_demo_offers_only_modern_commercially_usable_models() -> None:
    offered = demo.variants().values()
    assert {key for key, _ in offered} == {"dinov2-small", "siglip2-base", "convnext-tiny"}
    assert ("siglip2-base", "zero_shot") in offered
    assert all(get_spec(key).license.commercial_use for key, _ in offered)


def test_recommended_classifier_is_listed_first() -> None:
    assert next(iter(demo.variants().values())) == (DEFAULT_CLASSIFIER, "linear_probe")


def test_compare_returns_one_row_per_model(dummy_pil_image) -> None:
    names = list(demo.variants())
    rows = demo.compare(FakeService(), dummy_pil_image, names)
    assert len(rows) == len(names)
    assert all(len(r) == len(demo.HEADERS) and r[2] == "cat" for r in rows)


def test_repeated_selections_run_once(dummy_pil_image) -> None:
    name = next(iter(demo.variants()))
    assert len(demo.compare(FakeService(), dummy_pil_image, [name] * 1000)) == 1


def test_one_failing_model_does_not_hide_the_others(dummy_pil_image) -> None:
    names = list(demo.variants())
    rows = demo.compare(FakeService(broken=("siglip2-base",)), dummy_pil_image, names)
    assert len(rows) == len(names)
    assert "unavailable" in {r[2] for r in rows}
    assert "secret" not in str(rows)


def test_empty_input_is_harmless(dummy_pil_image) -> None:
    assert demo.compare(FakeService(), None, list(demo.variants())) == []
    assert demo.compare(FakeService(), dummy_pil_image, []) == []
    assert demo.zero_shot(FakeService(), dummy_pil_image, " , ") == {}
    assert demo.explain(FakeService(), None, "anything") == (None, "")


def test_zero_shot_deduplicates_and_needs_two_labels(dummy_pil_image) -> None:
    out = demo.zero_shot(FakeService(), dummy_pil_image, "cat, dog, cat")
    assert set(out) == {"cat", "dog"}
    with pytest.raises(gr.Error):
        demo.zero_shot(FakeService(), dummy_pil_image, "cat")


def test_app_has_one_live_demo_tab_and_modern_results() -> None:
    import app

    labels = [b.label for b in app.demo.blocks.values() if isinstance(b, gr.TabItem)]
    assert [label.split(" ", 1)[1] for label in labels] == ["Live Demo", "Results", "About"]
    assert len(app.EXAMPLE_IMAGES) == 6
    shown = build_summary(modern_only=True)
    assert "97.47%" in shown and "ResNet-18" not in shown
    assert "87.48%" in build_summary()   # the original result stays in the full report


def test_app_refuses_oversized_images_before_decoding(tmp_path) -> None:
    import app  # noqa: F401  (sets the Pillow limit for the demo)

    path = tmp_path / "huge.png"
    Image.new("1", (9_000, 9_000)).save(path)   # 81 MP in a file of a few KB
    with pytest.raises(Image.DecompressionBombError):
        Image.open(path)
    Image.new("1", (8_064, 5_000)).save(path)
    with pytest.warns(Image.DecompressionBombWarning):   # accepted
        Image.open(path)
