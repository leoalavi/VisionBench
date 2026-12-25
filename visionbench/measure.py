"""Latency, throughput, size and memory for one model on one device.

Each measurement runs in a fresh process, so memory left over from another
model cannot leak into the figures. Inputs are preprocessed tensors: image
decoding and resizing are excluded.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import subprocess
import sys
import time

import torch

from .backbones import build_classifier, count_params, model_size_mb
from .data import ROOT
from .registry import get_spec


def available_devices() -> list[str]:
    return ["cpu"] + [name for name, found in (("mps", torch.backends.mps.is_available()),
                                               ("cuda", torch.cuda.is_available())) if found]


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if platform.system() == "Darwin" else 1024)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _timed(fn, device: torch.device, trials: int, warmup: int) -> list[float]:
    samples = []
    for i in range(warmup + trials):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        if i >= warmup:
            samples.append((time.perf_counter() - t0) * 1000)
    return sorted(samples)


def measure(key: str, regime: str, device_name: str, trials: int, batch: int) -> dict:

    device = torch.device(device_name)
    spec = get_spec(key)
    baseline = _peak_rss_mb()

    if regime == "zero_shot":
        from model_utils import CLASS_NAMES

        from .zeroshot import load_image_text_model, prompts
        model = load_image_text_model(key).to(device)
        with torch.inference_mode():
            text = model.embed_text(prompts(CLASS_NAMES))   # encoded once, then reused
        forward = lambda x: model.similarity_logits(model.embed(x), text)
    else:
        model = build_classifier(key).to(device)
        forward = model

    one = torch.randn(1, 3, spec.input_size, spec.input_size, device=device)
    many = torch.randn(batch, 3, spec.input_size, spec.input_size, device=device)
    with torch.inference_mode():
        single = _timed(lambda: forward(one), device, trials, warmup=10)
        batched = _timed(lambda: forward(many), device, max(trials // 10, 5), warmup=2)

    result = {
        "model": key, "regime": regime, "device": device_name, "dtype": "float32",
        "params_total": count_params(model),
        "size_mb": round(model_size_mb(model), 2),
        "latency_ms": {
            "median": round(statistics.median(single), 2),
            "p95": round(single[int(0.95 * (len(single) - 1))], 2),
            "trials": trials, "batch": 1,
        },
        "throughput_img_s": round(batch * 1000 / statistics.median(batched), 1),
        "throughput_batch": batch,
        "peak_rss_increase_mb": round(_peak_rss_mb() - baseline, 1),
        "threads": torch.get_num_threads(),
    }
    if device.type == "mps":
        result["mps_driver_memory_mb"] = round(torch.mps.driver_allocated_memory() / 1024**2, 1)
    return result


def measure_isolated(key: str, regime: str, device: str, trials: int = 60, batch: int = 16) -> dict:
    cmd = [sys.executable, "-m", "visionbench.measure", key, regime, device,
           "--trials", str(trials), "--batch", str(batch)]
    proc = subprocess.run(cmd, check=False, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"measurement failed for {key}/{device}:\n{proc.stderr[-2000:]}")
    return json.loads(proc.stdout.splitlines()[-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("regime")
    ap.add_argument("device")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    print(json.dumps(measure(a.model, a.regime, a.device, a.trials, a.batch)))
