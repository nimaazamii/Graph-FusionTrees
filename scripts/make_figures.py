#!/usr/bin/env python
"""ROC, precision-recall, calibration and training curves from a finished run (one PNG and PDF per figure)."""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fusiontrees.metrics import to_patients  # noqa: E402


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", default="results/ALL", help="folder with test_predictions.npz")
    ap.add_argument("--out_dir", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    z = np.load(os.path.join(a.run_dir, "test_predictions.npz"), allow_pickle=True)
    y, p, pat, ds = z["y"], z["p"], z["pat"], z["ds"]
    groups = [("overall", np.ones(len(y), bool))] + [(str(n), ds == n) for n in sorted(set(ds))]

    fig, ax = plt.subplots(figsize=(4, 4))
    for name, m in groups:
        fpr, tpr, _ = roc_curve(y[m], p[m])
        ax.plot(fpr, tpr, label=f"{name} ({100 * roc_auc_score(y[m], p[m]):.1f})")
    ax.plot([0, 1], [0, 1], "k:", lw=.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, sample level")
    ax.legend(fontsize=7, frameon=False)
    save(fig, a.out_dir, "roc_sample")

    fig, ax = plt.subplots(figsize=(4, 4))
    for name, m in groups:
        pr, rc, _ = precision_recall_curve(y[m], p[m])
        ax.plot(rc, pr, label=f"{name} ({100 * average_precision_score(y[m], p[m]):.1f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall, sample level")
    ax.legend(fontsize=7, frameon=False)
    save(fig, a.out_dir, "precision_recall")

    fig, ax = plt.subplots(figsize=(4, 4))
    pt = to_patients(y, p, pat)
    fpr, tpr, _ = roc_curve(pt.y, pt.l)
    ax.plot(fpr, tpr, label=f"overall ({100 * roc_auc_score(pt.y, pt.l):.1f})")
    ax.plot([0, 1], [0, 1], "k:", lw=.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, patient level")
    ax.legend(fontsize=7, frameon=False)
    save(fig, a.out_dir, "roc_patient")

    fig, ax = plt.subplots(figsize=(4, 4))
    fp, mp = calibration_curve(y, p, n_bins=10)
    ax.plot(mp, fp, "o-")
    ax.plot([0, 1], [0, 1], "k:", lw=.8)
    ax.set(xlabel="Predicted probability", ylabel="Observed frequency", title="Calibration")
    save(fig, a.out_dir, "calibration")

    h = os.path.join(a.run_dir, "training_history.csv")
    if os.path.exists(h):
        df = pd.read_csv(h)
        df = df[df.fold == df.groupby("fold").val_loss.min().idxmin()]      # fold with the lowest validation loss
        fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6))
        ax[0].plot(df.epoch, df.train_loss, "o-", label="Training")
        ax[0].plot(df.epoch, df.val_loss.cummin(), "s-", label="Best validation so far")
        ax[1].plot(df.epoch, 100 * df.train_acc, "o-")
        ax[1].plot(df.epoch, 100 * df.val_acc.cummax(), "s-")
        ax[0].set(xlabel="Epoch", ylabel="Cross-entropy loss")
        ax[1].set(xlabel="Epoch", ylabel="Accuracy (%)")
        ax[0].legend(frameon=False, fontsize=8)
        save(fig, a.out_dir, "training_curves")


if __name__ == "__main__":
    main()
