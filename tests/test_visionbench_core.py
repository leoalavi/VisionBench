"""VisionBench: registry, licences, split, metrics, probe, configs and report."""

from __future__ import annotations

import inspect
import json

import numpy as np
import pytest
import torch
from safetensors import safe_open

from benchmark_data import BENCHMARK_METRICS
from visionbench import probe, runner
from visionbench.artifacts import HEAD_DIR, weights_path
from visionbench.data import ROOT, split_fingerprint, stratified_split
from visionbench.metrics import classification_metrics
from visionbench.registry import (
    DEFAULT_CLASSIFIER,
    DEFAULT_IMAGE_TEXT,
    ModelSpec,
    get_spec,
    list_specs,
    register,
)
from visionbench.report import build_summary, efficiency_table, load_results
from visionbench.runner import RESULTS_DIR, load_config

CONFIGS = sorted((ROOT / "configs" / "visionbench").glob("*.toml"))
RESULTS = load_results()


# ----- Registry and licences ----------------------------------------------

def test_registry_contains_the_benchmark_models() -> None:
    assert {s.key for s in list_specs()} == {
        "resnet18", "convnext-tiny", "convnextv2-tiny", "dinov2-small", "siglip2-base"}


def test_dinov3_is_not_registered() -> None:
    """Its custom licence was not accepted for this project."""
    assert not any("dinov3" in (s.repo or "").lower() for s in list_specs())


def test_convnextv2_is_non_commercial_despite_its_hub_card() -> None:
    assert get_spec("convnextv2-tiny").license.commercial_use is False
    assert "convnextv2-tiny" not in {s.key for s in list_specs(commercial_only=True)}


@pytest.mark.parametrize("spec", list_specs(), ids=lambda s: s.key)
def test_every_model_documents_its_licence_and_pins_weights(spec: ModelSpec) -> None:
    assert spec.license.name and spec.license.source.startswith("https://")
    if spec.repo:
        assert len(spec.revision) == 40
    assert spec.display_name in (ROOT / "docs" / "MODEL_LICENSES.md").read_text()


def test_registry_rejects_duplicates_and_unknown_keys() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register(get_spec("resnet18"))
    with pytest.raises(KeyError, match="Unknown model"):
        get_spec("nope")


def test_non_commercial_heads_are_not_versioned() -> None:
    assert HEAD_DIR not in weights_path(get_spec("convnextv2-tiny"), "linear_probe").parents
    assert HEAD_DIR in weights_path(get_spec("dinov2-small"), "linear_probe").parents


def test_shipped_heads_declare_a_commercial_backbone_licence() -> None:
    """Reads the files themselves, so a head copied in by hand is caught too."""
    allowed = {s.key: s.license.name for s in list_specs(commercial_only=True)}
    heads = sorted(HEAD_DIR.iterdir())
    assert heads
    for path in heads:
        with safe_open(path, "pt") as f:
            meta = f.metadata()
        assert allowed.get(meta["model"]) == meta["backbone_license"], path.name
        assert path.stat().st_size < 100_000, f"{path.name} is too large to be a linear head"


def test_defaults_are_the_recommended_commercial_models() -> None:
    assert DEFAULT_CLASSIFIER == "dinov2-small"
    assert DEFAULT_IMAGE_TEXT == "siglip2-base"
    for key in (DEFAULT_CLASSIFIER, DEFAULT_IMAGE_TEXT):
        assert get_spec(key).license.commercial_use


# ----- Leakage-free protocol ----------------------------------------------

def test_split_is_disjoint_complete_stratified_and_deterministic() -> None:
    labels = np.random.default_rng(0).permutation(np.repeat(np.arange(10), 100))
    train, val = stratified_split(labels, 100, seed=42)
    assert not set(train) & set(val)
    assert sorted([*train, *val]) == list(range(1000))
    assert np.bincount(labels[val]).tolist() == [10] * 10
    again = stratified_split(labels, 100, seed=42)
    assert split_fingerprint(train, val) == split_fingerprint(*again)
    assert split_fingerprint(train, val) != split_fingerprint(*stratified_split(labels, 100, 43))


def test_model_selection_cannot_see_test_data() -> None:
    assert not any("test" in p for p in inspect.signature(probe.select_head).parameters)


def test_corrupting_the_test_set_cannot_change_the_trained_head(tmp_path, monkeypatch) -> None:
    """End-to-end leakage check: same training data, different test data, identical model."""
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(10), 30)
    train = ((rng.normal(size=(300, 512)) + y[:, None]).astype(np.float32), y)
    clean = (train[0][::3], y[::3])
    corrupted = ((rng.normal(size=(100, 512)) * 50).astype(np.float32), rng.permutation(y[::3]))
    config = tmp_path / "c.toml"
    config.write_text('model="resnet18"\nregime="linear_probe"\nseed=42\nval_size=100\n'
                      '[linear_probe]\nl2_grid=[1e-3, 1e-1]\n')
    heads, scores = [], []
    for test in (clean, corrupted):
        monkeypatch.setattr(runner, "load_cifar10",
                            lambda train, t=test, full=train: full if train else t)
        monkeypatch.setattr(runner, "extract_features", lambda spec, images, *a: images)
        monkeypatch.setattr(runner, "extraction_timing", lambda *a: None)
        monkeypatch.setattr(runner, "save_weights", lambda s, r, state: heads.append(state))
        monkeypatch.setattr(runner, "write_json", lambda path, payload: scores.append(payload))
        runner.run(config, torch.device("cpu"))
    assert torch.equal(heads[0]["weight"], heads[1]["weight"])
    assert torch.equal(heads[0]["bias"], heads[1]["bias"])
    assert scores[0]["selected_l2"] == scores[1]["selected_l2"]
    assert scores[0]["test"]["accuracy"] != scores[1]["test"]["accuracy"]


def test_probe_learns_and_records_selection() -> None:
    gen = torch.Generator().manual_seed(0)
    y = torch.arange(10).repeat(40)
    x = torch.randn(10, 16, generator=gen)[y] * 3 + torch.randn(400, 16, generator=gen) + 5
    best = probe.select_head(x[:300], y[:300], x[300:], y[300:], [1e-3, 1e-1])
    assert best["val"]["accuracy"] > 95
    assert best["l2"] in {t["l2"] for t in best["trials"]}
    assert best["val"]["accuracy"] == max(t["val_accuracy"] for t in best["trials"])


# ----- Metrics ------------------------------------------------------------

def test_metrics_match_a_hand_computed_example() -> None:
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], num_classes=2)
    assert m["accuracy"] == 75.0
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]          # rows are true classes
    assert m["macro_f1"] == pytest.approx(100 * (2 / 3 + 0.8) / 2, abs=0.01)


def test_macro_f1_scores_absent_classes_as_zero() -> None:
    assert classification_metrics([0, 0], [0, 0], num_classes=2)["macro_f1"] == 50.0


# ----- Configs and published results --------------------------------------

@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_configs_are_valid_and_named_consistently(path) -> None:
    cfg = load_config(path)
    assert path.stem == f"{cfg['model']}__{cfg['regime']}"
    assert (cfg["seed"], cfg["val_size"]) == (42, 5000)


def test_config_rejects_unsupported_regime(tmp_path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text('model="dinov2-small"\nregime="zero_shot"\nseed=1\nval_size=10\n')
    with pytest.raises(ValueError, match="does not support"):
        load_config(path)


@pytest.mark.parametrize("r", RESULTS, ids=lambda r: f"{r['model']}__{r['regime']}")
def test_results_are_internally_consistent(r: dict) -> None:
    """Published figures must follow from the stored confusion matrix and config."""
    cm = np.array(r["test"]["confusion_matrix"])
    assert cm.sum() == 10_000 and cm.sum(1).tolist() == [1000] * 10
    assert r["test"]["accuracy"] == pytest.approx(cm.trace() / 100, abs=0.005)
    name = f"{r['model']}__{r['regime']}.toml"
    assert r["config"] == load_config(ROOT / "configs" / "visionbench" / name)
    assert r["backbone"]["revision"] == get_spec(r["model"]).revision


def test_results_share_one_split() -> None:
    assert len({r["split"].get("fingerprint") for r in RESULTS
                if r["regime"] != "historical"}) <= 1


def test_historical_baseline_is_preserved() -> None:
    assert BENCHMARK_METRICS["ResNet-18"]["test_accuracy"] == 87.48


def test_documented_tables_match_result_files() -> None:
    """README and summary must be regenerated whenever results change."""
    summary = build_summary()
    assert (RESULTS_DIR / "SUMMARY.md").read_text().strip().endswith(summary)
    for line in summary.splitlines():
        if line.startswith("|"):
            assert line in (ROOT / "README.md").read_text()


def test_summary_without_results_claims_nothing(tmp_path) -> None:
    assert "measured yet" in build_summary(tmp_path)


def test_result_files_are_plain_json() -> None:
    for path in RESULTS_DIR.glob("*.json"):
        json.loads(path.read_text(), parse_constant=pytest.fail)   # rejects NaN and Infinity


def test_finetuning_requires_a_probe_from_the_same_split(tmp_path, monkeypatch) -> None:
    published = json.loads((RESULTS_DIR / "resnet18__linear_probe.json").read_text())
    runner.check_probe_split("resnet18", published["split"]["fingerprint"])
    with pytest.raises(ValueError, match="not trained on this split"):
        runner.check_probe_split("resnet18", "another-split")
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)   # no recorded probe
    with pytest.raises(ValueError, match="not trained on this split"):
        runner.check_probe_split("resnet18", published["split"]["fingerprint"])


def test_measure_defaults_to_available_devices(monkeypatch) -> None:
    from visionbench import measure

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert measure.available_devices() == ["cpu"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert measure.available_devices() == ["cpu", "cuda"]


def test_efficiency_table_accepts_cuda_only_measurements() -> None:
    table = efficiency_table({("resnet18", "linear_probe", "cuda"):
                              {"size_mb": 42.7, "latency_ms": {"median": 1.5}}})
    header, divider, row = table.splitlines()
    assert "CUDA latency" in header and "1.5 ms" in row and "42.7 MB" in row
    assert header.count("|") == divider.count("|") == row.count("|")
