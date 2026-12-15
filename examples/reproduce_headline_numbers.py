"""Recompute the paper's headline numbers from the released per-image predictions.

No images, GPU or trained weights are needed: everything comes from results/runs/*/test_preds.csv.

    python examples/reproduce_headline_numbers.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

RUNS = Path(__file__).resolve().parents[1] / "results" / "runs"
CLASSES = ["Commercial", "High", "Hospital", "Industrial", "Multi", "Schools", "Single"]
MODELS = {"swin_tiny": "Swin-T", "vit_base_in21k": "ViT-B/16", "densenet201": "DenseNet-201"}


def load(model, seed):
    return pd.read_csv(RUNS / f"{model}__all__raw__s{seed}" / "test_preds.csv").sort_values("key")


def ensemble(model):
    """Seed ensemble = mean of the three seeds' class probabilities."""
    runs = [load(model, s) for s in (0, 1, 2)]
    probs = np.mean([r[[f"p_{c}" for c in CLASSES]].to_numpy() for r in runs], axis=0)
    return runs[0]["y"].to_numpy(), probs.argmax(1)


def mcnemar(y, ref, other):
    """Exact McNemar test on the discordant pairs."""
    b = int(((ref == y) & (other != y)).sum())   # reference right, other wrong
    c = int(((ref != y) & (other == y)).sum())   # reference wrong, other right
    return b, c, binomtest(b, b + c, 0.5).pvalue


if __name__ == "__main__":
    print(f"{'Model':<14}{'Accuracy (mean ± sd)':>24}{'Macro F1 (mean ± sd)':>24}")
    for key, label in MODELS.items():
        acc, f1 = [], []
        for s in (0, 1, 2):
            r = load(key, s)
            acc.append(accuracy_score(r.y, r.pred) * 100)
            f1.append(f1_score(r.y, r.pred, average="macro") * 100)
        print(f"{label:<14}{np.mean(acc):>15.2f} ± {np.std(acc, ddof=1):.2f}{np.mean(f1):>15.2f} ± {np.std(f1, ddof=1):.2f}")

    y, ref = ensemble("densenet201")
    print("\nSeed-ensemble McNemar tests against DenseNet-201")
    for key in ("swin_tiny", "vit_base_in21k"):
        _, other = ensemble(key)
        b, c, p = mcnemar(y, ref, other)
        print(f"  {MODELS[key]:<10} DenseNet right/other wrong = {b:>3}, DenseNet wrong/other right = {c:>3}, p = {p:.4f}")
