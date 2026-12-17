# Metrik evaluasi klasifikasi: accuracy, macro-F1, confusion matrix (dengan kolom FAIL)
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

FAIL = -1 # Kegagalan pengenalan dihitung sebagai prediksi salah


def classification_metrics(y_true, y_pred, n_classes: int, names: list[str]) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(n_classes))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class = {
        names[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
        for i in labels
    }
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "n_images": int(len(y_true)),
        "n_failed": int((y_pred == FAIL).sum()),
        "per_class": per_class,
    }


def confusion_with_fail(y_true, y_pred, n_classes: int) -> np.ndarray:
    # Matriks (n_classes x (n_classes+1)); kolom terakhir = FAIL
    labels = list(range(n_classes)) + [FAIL]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return cm[:n_classes, :]


def plot_confusion(cm: np.ndarray, names: list[str], out_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = cm.shape[0]
    cols = list(names) + ["FAIL"]
    size = max(6, min(18, n * 0.33))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Ground truth")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=6 if n > 12 else 9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontsize=6 if n > 12 else 9)
    if n <= 12:
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j]:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
