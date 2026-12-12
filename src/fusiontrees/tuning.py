"""Optional random search over the neural and tree hyperparameters.

All selections use the validation split only; the test split is evaluated once with the selected configuration.
"""
from __future__ import annotations

import copy
from typing import Callable, Dict

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from .crossfit import crossfit
from .graph import build_graph
from .pipeline import Config, DEFAULT_NN, prepare_scope, _log
from .trees import DEFAULT_TREES, fit_trees

NN_SPACE = dict(lr=[1e-3, 2e-3, 4e-3], wd=[1e-4, 1e-3, 1e-2], p=[0.2, 0.3, 0.5], d=[64, 128, 192],
                aux=[0.3, 0.6, 1.0], bs=[1024, 2048, 4096])
TREE_SPACE = dict(leaves=[7, 15, 31, 63], lr=[0.02, 0.03, 0.05], mcs=[30, 60, 100, 200, 400], col=[0.15, 0.3, 0.5, 0.8],
                  lam=[1.0, 10.0, 30.0, 100.0], et_leaf=[1, 3, 5, 10], et_feat=[0.2, 0.3, 0.5])


def _draw(space: Dict, rng, base: Dict) -> Dict:
    out = dict(base)
    for k, v in space.items():
        out[k] = type(base[k])(v[rng.integers(len(v))])
    return out


def _score(y, p) -> float:
    return 0.5 * (100 * f1_score(y, p > 0.5) + 100 * roc_auc_score(y, p))


def tune_scope(d, splits, cfg: Config, n_nn: int = 6, keep_nn: int = 2, n_tree: int = 8, n_jobs: int = -1,
               log: Callable[[str], None] = _log) -> Config:
    """Return a copy of ``cfg`` whose neural and tree settings maximise the mean of F1 and AUC on validation."""
    s = prepare_scope(d, splits, cfg, n_jobs)
    y, xf, xn = s["y"], s["xf"], s["xn"]
    itr, iva = s["itr"], s["iva"]
    g = build_graph(s["rank"], s["sub"]["q"], itr)
    rng = np.random.default_rng(cfg.seed)
    cands = [dict(DEFAULT_NN)] + [_draw(NN_SPACE, rng, DEFAULT_NN) for _ in range(n_nn - 1)]
    scored = []
    for i, hp in enumerate(cands):
        oof, (mv,), _, _ = crossfit(xn, y, g, s["groups"], s["strat"], itr, [iva], cfg.folds, cfg.seed, hp,
                                    cfg.epochs, cfg.patience)
        pv, _ = fit_trees(np.hstack([xf[itr], oof]), y[itr], np.hstack([xf[iva], mv]), y[iva], {}, [0], n_jobs,
                          DEFAULT_TREES, 150)
        scored.append((_score(y[iva], pv), i, oof, mv))
        log(f"neural candidate {i}: {hp}  validation score {scored[-1][0]:.2f}")
    best = (-1.0, None, None)
    for _, i, oof, mv in sorted(scored, key=lambda t: -t[0])[:keep_nn]:
        for tp in [dict(DEFAULT_TREES)] + [_draw(TREE_SPACE, rng, DEFAULT_TREES) for _ in range(n_tree)]:
            pv, _ = fit_trees(np.hstack([xf[itr], oof]), y[itr], np.hstack([xf[iva], mv]), y[iva], {}, [0], n_jobs, tp, 150)
            sc = _score(y[iva], pv)
            if sc > best[0]:
                best = (sc, cands[i], tp)
            log(f"tree configuration {tp}: validation score {sc:.2f}")
    out = copy.deepcopy(cfg)
    out.nn, out.trees = best[1], best[2]
    return out
