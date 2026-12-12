"""Validation-split ablation of the main components."""
from __future__ import annotations

import numpy as np

from .crossfit import crossfit
from .graph import build_graph
from .metrics import summary
from .pipeline import Config, prepare_scope
from .trees import fit_trees

VARIANTS = {
    "full model": dict(),
    "no PMI motif-motif edges": dict(graph=dict(pmi=False)),
    "no IDF weighting": dict(graph=dict(idf=False)),
    "no Q-pattern nodes": dict(graph=dict(qnodes=False)),
    "DNN branch removed (gate fixed to graph)": dict(gate=0.0),
    "graph branch removed (gate fixed to DNN)": dict(gate=1.0),
}


def run_ablation(d, splits, cfg: Config, n_jobs: int = -1):
    """Return a list of dicts with the validation F1 and AUC of every variant, plus the neural-stage ablation
    (trees on the original features only) and the variant without the mean-gate meta-feature."""
    s = prepare_scope(d, splits, cfg, n_jobs)
    y, xf, xn, itr, iva = s["y"], s["xf"], s["xn"], s["itr"], s["iva"]
    rows = []
    for name, opt in VARIANTS.items():
        g = build_graph(s["rank"], s["sub"]["q"], itr, **opt.get("graph", {}))
        oof, (mv,), _, _ = crossfit(xn, y, g, s["groups"], s["strat"], itr, [iva], cfg.folds, cfg.seed, cfg.nn,
                                    cfg.epochs, cfg.patience, fixed_gate=opt.get("gate"))
        for tag, cols in (("", slice(None)),) if name != "full model" else (("", slice(None)), (" without mean gate", slice(0, 3))):
            pv, _ = fit_trees(np.hstack([xf[itr], oof[:, cols]]), y[itr], np.hstack([xf[iva], mv[:, cols]]), y[iva],
                              {}, [0], n_jobs, cfg.trees, 150)
            rows.append(dict(variant=name + tag, **summary(y[iva], pv)))
    pv, _ = fit_trees(xf[itr], y[itr], xf[iva], y[iva], {}, [0], n_jobs, cfg.trees, 150)
    rows.append(dict(variant="neural stage removed (trees on input features)", **summary(y[iva], pv)))
    return rows
