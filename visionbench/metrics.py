"""Classification metrics computed from a confusion matrix."""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes: int = 10) -> np.ndarray:
    """Rows are true classes, columns are predictions."""
    index = np.asarray(y_true) * num_classes + np.asarray(y_pred)
    return np.bincount(index, minlength=num_classes**2).reshape(num_classes, num_classes)


def classification_metrics(y_true, y_pred, num_classes: int = 10) -> dict:
    cm = confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    # F1 = 2TP / (2TP + FP + FN); a class with no samples or predictions scores 0.
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    n = int(cm.sum())
    acc = tp.sum() / n
    return {
        "n": n,
        "accuracy": round(100 * acc, 2),
        # 95% normal-approximation half-width: differences below this are noise.
        "accuracy_ci95": round(100 * 1.96 * float(np.sqrt(acc * (1 - acc) / n)), 2),
        "macro_f1": round(100 * float(f1.mean()), 2),
        "per_class_f1": [round(100 * float(v), 2) for v in f1],
        "confusion_matrix": cm.tolist(),
    }
