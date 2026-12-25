"""Build comparison tables from result files. Nothing here is typed by hand."""

from __future__ import annotations

import json
from pathlib import Path

from .registry import REGIME_LABELS, REGIMES, get_spec, list_specs
from .runner import RESULTS_DIR

EFFICIENCY_FILE = "efficiency.json"
_NA = "not measured"


def load_results(results_dir: Path = RESULTS_DIR) -> list[dict]:
    rows = [json.loads(p.read_text()) for p in sorted(results_dir.glob("*__*.json"))]
    return sorted(rows, key=lambda r: (REGIMES.index(r["regime"]), -r["test"]["accuracy"]))


def load_efficiency(results_dir: Path = RESULTS_DIR) -> dict[tuple[str, str, str], dict]:
    path = results_dir / EFFICIENCY_FILE
    if not path.exists():
        return {}
    return {(m["model"], m["regime"], m["device"]): m
            for m in json.loads(path.read_text())["measurements"]}


def _training_time(result: dict) -> str:
    seconds = result.get("training_time_s", {}).get("total")
    if seconds is None:
        return "not recorded"
    if seconds == 0:
        return "none"
    return f"{seconds / 60:.1f} min" if seconds >= 60 else f"{seconds:.0f} s"


def accuracy_table(rows: list[dict]) -> str:
    header = ("Method", "Model", "Test accuracy", "Macro F1", "Trained params", "Training time",
              "Weights licence", "Commercial use")
    out = ["| " + " | ".join(header) + " |", "|:--|:--|--:|--:|--:|--:|:--|:--:|"]
    for r in rows:
        t = r["test"]
        out.append(
            f"| {REGIME_LABELS[r['regime']]} | {r['display_name']} "
            f"| {t['accuracy']:.2f}% ± {t['accuracy_ci95']:.2f} | {t['macro_f1']:.2f}% "
            f"| {r['trainable_params']:,} | {_training_time(r)} | {r['backbone']['license']} "
            f"| {'Yes' if r['backbone']['commercial_use'] else '**No**'} |")
    return "\n".join(out)


def efficiency_table(measurements: dict) -> str:
    has_cuda = any(device == "cuda" for _, _, device in measurements)
    header = ["Model", "Size", "CPU latency", "MPS latency", "CPU peak memory", "MPS memory"]
    header += ["CUDA latency"] * has_cuda
    out = ["| " + " | ".join(header) + " |", "|:--|" + "--:|" * (len(header) - 1)]
    for key, regime in dict.fromkeys((k, r) for k, r, _ in measurements):
        cpu = measurements.get((key, regime, "cpu"))
        mps = measurements.get((key, regime, "mps"))
        cuda = measurements.get((key, regime, "cuda"))
        name = get_spec(key).display_name
        if regime == "zero_shot":
            name += " (with text tower)"
        cells = [
            name,
            f"{(cpu or mps or cuda)['size_mb']:.1f} MB",
            f"{cpu['latency_ms']['median']:.1f} ms" if cpu else _NA,
            f"{mps['latency_ms']['median']:.1f} ms" if mps else _NA,
            f"{cpu['peak_rss_increase_mb']:.0f} MB" if cpu else _NA,
            f"{mps['mps_driver_memory_mb']:.0f} MB" if mps else _NA,
        ]
        if has_cuda:
            cells.append(f"{cuda['latency_ms']['median']:.1f} ms" if cuda else _NA)
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def build_summary(results_dir: Path = RESULTS_DIR, *, modern_only: bool = False) -> str:
    keys = {s.key for s in list_specs(modern_only=modern_only)}
    rows = [r for r in load_results(results_dir) if r["model"] in keys]
    if not rows:
        return "No VisionBench results have been measured yet."
    text = "### Accuracy\n\n" + accuracy_table(rows)
    efficiency = {k: m for k, m in load_efficiency(results_dir).items() if k[0] in keys}
    if efficiency:
        text += "\n\n### Efficiency\n\n" + efficiency_table(efficiency)
    return text
