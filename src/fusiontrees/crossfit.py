"""Patient-grouped cross-fitting of the neural stage."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from .models import predict_meta, train_net


def crossfit(x, y, graph, groups, strat, fit_idx: np.ndarray, apply_sets: Sequence[np.ndarray], k: int, seed: int,
             hp: dict, epochs: int = 30, patience: int = 5, fixed_gate=None, record: bool = False):
    """Out-of-fold meta-features for ``fit_idx`` and fold-averaged meta-features for every set in ``apply_sets``.

    Folds are grouped by patient, so a patient never takes part in the training of the network that produces its own
    meta-features. Inside each training part, 10 % of the patients are held back for early stopping.
    Returns ``(oof, applied, nets, histories)``.
    """
    def inner(rows):
        a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(rows, groups=groups[rows]))
        return rows[a], rows[b]

    oof = np.zeros((len(fit_idx), 4), np.float32)
    applied: List[np.ndarray] = [np.zeros((len(s), 4), np.float32) for s in apply_sets]
    nets, hists = [], []
    folds = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(fit_idx, strat[fit_idx], groups[fit_idx])
    for fold, (a, b) in enumerate(folds):
        tr, va = inner(fit_idx[a])
        out = train_net(x, y, graph, tr, va, seed + fold, hp, epochs, patience, fixed_gate, record)
        net = out[0]
        nets.append(net)
        hists.append(out[2] if record else None)
        oof[b] = predict_meta(net, x, fit_idx[b])
        for i, s in enumerate(apply_sets):
            applied[i] += predict_meta(net, x, s) / k
    return oof, applied, nets, hists
