"""Run one experiment described by a TOML file and write its result as JSON."""

from __future__ import annotations

import json
import platform
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torchvision

from model_utils import CLASS_NAMES, load_model_by_name

from . import SCHEMA_VERSION
from .artifacts import save_weights
from .backbones import build_transform, historical_transform
from .data import ROOT, load_cifar10, split_fingerprint, stratified_split
from .finetune import finetune, predict_dataset
from .metrics import classification_metrics
from .probe import extract_features, extraction_timing, predict_head, select_head
from .registry import REGIMES, get_spec

RESULTS_DIR = ROOT / "results" / "visionbench"
_REQUIRED = {"linear_probe": {"l2_grid"}, "zero_shot": {"template"}, "historical": set(),
             "fine_tuned": {"epochs", "batch_size", "lr", "head_lr", "weight_decay"}}


def load_config(path: str | Path) -> dict:
    cfg = tomllib.loads(Path(path).read_text())
    missing = {"model", "regime", "seed", "val_size"} - cfg.keys()
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    regime = cfg["regime"]
    if regime not in REGIMES or regime not in get_spec(cfg["model"]).regimes:
        raise ValueError(f"{path}: {cfg['model']} does not support regime {regime!r}")
    missing = _REQUIRED[regime] - cfg.get(regime, {}).keys()
    if missing:
        raise ValueError(f"{path}: [{regime}] is missing {sorted(missing)}")
    return cfg


def check_probe_split(key: str, fingerprint: str) -> None:
    """Refuse to fine-tune from a head that was trained on a different split.

    Such a head may have seen images that are now used for validation.
    """
    path = RESULTS_DIR / f"{key}__linear_probe.json"
    recorded = json.loads(path.read_text())["split"]["fingerprint"] if path.exists() else None
    if recorded != fingerprint:
        raise ValueError(
            f"The {key} linear probe was not trained on this split. Run its linear_probe "
            "config with the same seed and val_size first."
        )


def run(config_path: str | Path, device: torch.device) -> Path:
    cfg = load_config(config_path)
    spec, regime, options = get_spec(cfg["model"]), cfg["regime"], cfg.get(cfg["regime"], {})
    print(f"{spec.display_name} / {regime} on {device}", flush=True)

    train_x, train_y = load_cifar10(train=True)
    train_idx, val_idx = stratified_split(train_y, cfg["val_size"], cfg["seed"])
    test_x, test_y = load_cifar10(train=False)
    details: dict = {}

    # In every branch, all choices are finished before test_y is used at the end.
    if regime == "linear_probe":
        feats = torch.from_numpy(extract_features(spec, train_x, "train", device))
        labels = torch.from_numpy(train_y)
        t0 = time.time()
        best = select_head(feats[train_idx], labels[train_idx],
                           feats[val_idx], labels[val_idx], options["l2_grid"])
        fit_seconds = time.time() - t0
        save_weights(spec, regime, {"weight": best["weight"], "bias": best["bias"]})
        test_pred = predict_head(torch.from_numpy(extract_features(spec, test_x, "test", device)),
                                 best["weight"], best["bias"])
        trainable = best["weight"].numel() + best["bias"].numel()
        extraction = extraction_timing(spec, "train")
        details = {"selected_l2": best["l2"], "trials": best["trials"], "validation": best["val"],
                   "training_time_s": {
                       "feature_extraction": extraction and extraction["seconds"],
                       "head_selection": round(fit_seconds, 1),
                       "total": extraction and round(extraction["seconds"] + fit_seconds, 1)}}
    elif regime == "zero_shot":
        from .zeroshot import load_image_text_model, prompts
        model = load_image_text_model(spec.key).to(device)
        with torch.inference_mode():
            text = model.embed_text(prompts(CLASS_NAMES, options["template"]))
            feats = torch.from_numpy(extract_features(spec, test_x, "test", device)).to(device)
            test_pred = model.similarity_logits(feats, text).argmax(1).cpu().numpy()
        trainable = 0
        details = {"selection": "none: one fixed template, no labels used",
                   "training_time_s": {"total": 0}}
    elif regime == "fine_tuned":
        check_probe_split(spec.key, split_fingerprint(train_idx, val_idx))
        model, best = finetune(spec, (train_x[train_idx], train_y[train_idx]),
                               (train_x[val_idx], train_y[val_idx]), options, cfg["seed"], device)
        save_weights(spec, regime, best["state"])
        test_pred = predict_dataset(model, test_x, build_transform(spec), device)
        trainable = sum(t.numel() for t in best["state"].values())
        details = {"selected_epoch": best["epoch"], "history": best["history"],
                   "validation": best["val"],
                   # Excludes the linear probe that supplies the starting head.
                   "training_time_s": {"total": round(sum(h["seconds"] for h in best["history"]), 1)}}
    else:
        model = load_model_by_name(spec.legacy_name, device)
        test_pred = predict_dataset(model, test_x, historical_transform(), device)
        trainable = sum(p.numel() for p in model.fc.parameters())
        details = {"selection": "original checkpoint; its epoch was chosen on the test set, so "
                                "the score is slightly optimistic and not directly comparable"}

    result = {
        "schema_version": SCHEMA_VERSION,
        "model": spec.key,
        "display_name": spec.display_name,
        "regime": regime,
        "config": cfg,
        "backbone": {"repo": spec.repo or "torchvision", "revision": spec.revision,
                     "pretraining": spec.pretraining, "license": spec.license.name,
                     "commercial_use": spec.license.commercial_use},
        "split": {"train": len(train_idx), "val": len(val_idx), "test": len(test_y),
                  "fingerprint": split_fingerprint(train_idx, val_idx)},
        "trainable_params": trainable,
        "test": classification_metrics(test_y, np.asarray(test_pred)),
        **details,
        "environment": environment(device),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if regime == "historical":
        result["split"] = {"test": len(test_y)}
    path = RESULTS_DIR / f"{spec.key}__{regime}.json"
    write_json(path, result)
    print(f"  test accuracy {result['test']['accuracy']:.2f}%  "
          f"macro F1 {result['test']['macro_f1']:.2f}%  -> {path.relative_to(ROOT)}", flush=True)
    return path


def environment(device: torch.device | str) -> dict:
    import transformers
    return {"device": str(device), "platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "transformers": transformers.__version__}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
