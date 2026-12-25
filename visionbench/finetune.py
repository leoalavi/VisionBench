"""Optional fine-tuning of the last network stage.

Deliberately bounded: only the final stage and the head are trained, starting
from the linear-probe head. Normalisation statistics stay frozen. The epoch is
chosen on validation data.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .artifacts import load_weights
from .backbones import Classifier, build_classifier, build_transform
from .data import ArrayDataset
from .metrics import classification_metrics
from .registry import ModelSpec


def prepare(spec: ModelSpec, *, pretrained: bool = True,
            head: dict[str, torch.Tensor] | None = None) -> Classifier:
    model = build_classifier(spec.key, pretrained=pretrained)
    if head is not None:
        model.head.load_state_dict(head)
    modules = model.backbone.finetune_modules()
    if not modules:
        raise ValueError(f"{spec.key} does not support fine-tuning")
    for module in modules:
        module.requires_grad_(True)
    return model


def trainable_state(model: Classifier) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


@torch.inference_mode()
def predict_dataset(model, images, transform, device, batch_size=128, workers=4) -> np.ndarray:
    loader = DataLoader(ArrayDataset(images, np.zeros(len(images), dtype=np.int64), transform),
                        batch_size=batch_size, num_workers=workers)
    return np.concatenate([model(x.to(device)).argmax(1).cpu().numpy() for x, _ in loader])


def finetune(spec: ModelSpec, train: tuple, val: tuple, cfg: dict, seed: int,
             device: torch.device) -> tuple[Classifier, dict]:
    torch.manual_seed(seed)
    model = prepare(spec, head=load_weights(spec, "linear_probe")).to(device)
    transform = build_transform(spec)
    loader = DataLoader(
        ArrayDataset(*train, T.Compose([T.RandomHorizontalFlip(), *transform.transforms])),
        batch_size=cfg["batch_size"], shuffle=True, drop_last=True, num_workers=4,
        generator=torch.Generator().manual_seed(seed),
    )
    head = list(model.head.parameters())
    body = [p for p in model.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": cfg["lr"]},
                             {"params": head, "lr": cfg["head_lr"]}],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] * len(loader))

    history, best, best_acc = [], None, -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        t0, total = time.time(), 0.0
        for x, y in loader:   # the model stays in eval mode: BatchNorm statistics are frozen
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        val_metrics = classification_metrics(
            val[1], predict_dataset(model, val[0], transform, device))
        history.append({"epoch": epoch, "train_loss": round(total / len(loader), 4),
                        "val_accuracy": val_metrics["accuracy"],
                        "seconds": round(time.time() - t0, 1)})
        print(f"  {history[-1]}", flush=True)
        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            best = {"state": trainable_state(model), "epoch": epoch, "val": val_metrics}

    model.load_state_dict(best["state"], strict=False)
    return model, {**best, "history": history}
