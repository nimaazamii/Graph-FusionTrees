"""Sample-level and patient-level metrics, calibration and patient-clustered bootstrap intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, matthews_corrcoef,
                             roc_auc_score)


def summary(y, p, thr: float = 0.5) -> dict:
    """Accuracy, sensitivity, specificity, precision, F1, MCC and AUC in percent."""
    b = (np.asarray(p) > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, b, labels=[0, 1]).ravel()
    return dict(n=int(len(y)), accuracy=100 * accuracy_score(y, b), sensitivity=100 * tp / max(tp + fn, 1),
                specificity=100 * tn / max(tn + fp, 1), precision=100 * tp / max(tp + fp, 1),
                f1=100 * f1_score(y, b), mcc=100 * matthews_corrcoef(y, b),
                auc=100 * roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"))


def to_patients(y, p, pat) -> pd.DataFrame:
    """Mean log-odds of the samples of every patient."""
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    df = pd.DataFrame(dict(l=np.log(pc / (1 - pc)), y=y, pat=pat))
    return df.groupby("pat").agg(l=("l", "mean"), y=("y", "first"))


def patient_summary(y, p, pat) -> dict:
    """Patient-level metrics: a patient is called cancer when the mean log-odds of its samples is positive."""
    s = to_patients(y, p, pat)
    return summary(s.y.values, 1 / (1 + np.exp(-s.l.values)))


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y), np.asarray(p)
    idx, e = np.minimum((p * bins).astype(int), bins - 1), 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def calibration(y, p) -> dict:
    return dict(ece=ece(y, p), brier=float(brier_score_loss(y, p)))


def bootstrap_ci(y, p, pat, metric: str = "f1", n_boot: int = 200, seed: int = 0, level: float = 95.0):
    """Percentile confidence interval from a patient-clustered bootstrap (patients are resampled with replacement)."""
    rng = np.random.default_rng(seed)
    y, p, pat = np.asarray(y), np.asarray(p), np.asarray(pat)
    idx = pd.Series(np.arange(len(y))).groupby(pat).apply(np.asarray).to_dict()
    keys, vals = list(idx), []
    for _ in range(n_boot):
        rows = np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])
        if len(set(y[rows])) > 1:
            vals.append(summary(y[rows], p[rows])[metric])
    lo, hi = np.percentile(vals, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(lo), float(hi)
