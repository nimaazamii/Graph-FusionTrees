"""Two-stage FusionTrees pipeline for one scope (pooled data or a single assay)."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from . import data as D
from .crossfit import crossfit
from .graph import build_graph
from .metrics import calibration, patient_summary, summary
from .trees import DEFAULT_TREES, fit_trees

DEFAULT_NN = dict(lr=1e-3, wd=1e-2, p=0.2, d=64, aux=0.6, bs=4096, hidden=256)


@dataclass
class Config:
    """Hyperparameters of one scope. ``nn`` and ``trees`` follow the keys of :func:`train_net` and :func:`fit_trees`."""
    scope: str = "ALL"
    top_k: int = 64
    nn: Dict = field(default_factory=lambda: dict(DEFAULT_NN))
    trees: Dict = field(default_factory=lambda: dict(DEFAULT_TREES))
    threshold: float = 0.5
    folds: int = 4
    epochs: int = 30
    patience: int = 5
    seeds: int = 3
    et_trees: int = 400
    round_factor: float = 1.15          # refit multiplier for the numbers of boosting rounds
    seed: int = 42

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path) as fh:
            raw = json.load(fh)
        cfg = cls()
        for k, v in raw.items():
            if k in ("nn", "trees"):
                getattr(cfg, k).update(v)
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


def _log(msg: str) -> None:
    print(msg, flush=True)


def prepare_scope(d: Dict[str, np.ndarray], splits, cfg: Config, n_jobs: int = -1):
    """Select the rows of ``cfg.scope`` and build the standardised model input.

    For the pooled scope the assay indicator is the true assay on training and validation rows and the output of a
    LightGBM assay classifier on test rows, so that no test metadata enters the input. For a single assay the
    indicator is constant and dropped.
    """
    itr_g, iva_g, ite_g = splits
    rows = np.arange(len(d["y"])) if cfg.scope == "ALL" else np.where(d["ds"] == cfg.scope)[0]
    loc = -np.ones(len(d["y"]), int)
    loc[rows] = np.arange(len(rows))
    sel = lambda ix: loc[ix[loc[ix] >= 0]]
    itr, iva, ite = sel(itr_g), sel(iva_g), sel(ite_g)
    itv = np.concatenate([itr, iva])
    sub = {k: v[rows] for k, v in d.items()}
    x, rank = D.restrict_top_k(D.build_features(sub), sub["rank"], cfg.top_k)
    if cfg.scope == "ALL":
        names = sorted(set(d["ds"]))
        dd = np.array([names.index(s) for s in sub["ds"]])
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, n_jobs=n_jobs, verbose=-1).fit(x[itv], dd[itv])
        ind = np.eye(len(names), dtype=np.float32)[dd]
        ind[ite] = clf.predict_proba(x[ite])
        assay_acc = float(np.mean(ind[ite].argmax(1) == dd[ite]))
        xf = np.hstack([x, ind]).astype(np.float32)
    else:
        xf, assay_acc = x.astype(np.float32), None
    mu, sd = xf[itv].mean(0), xf[itv].std(0) + 1e-6
    return dict(sub=sub, rank=rank, xf=xf, xn=torch.from_numpy((xf - mu) / sd), itr=itr, iva=iva, ite=ite, itv=itv,
                strat=D.stratum(sub), groups=sub["pat"], y=sub["y"], assay_acc=assay_acc)


def run_scope(d: Dict[str, np.ndarray], splits, cfg: Config, out_dir: Optional[str] = None,
              n_jobs: int = -1, log: Callable[[str], None] = _log) -> Dict:
    """Stage 1 (fit on training patients, choose boosting rounds on validation) followed by stage 2
    (refit on training + validation patients, predict the test patients exactly once)."""
    t0 = time.time()
    s = prepare_scope(d, splits, cfg, n_jobs)
    y, xf, xn, rank, q = s["y"], s["xf"], s["xn"], s["rank"], s["sub"]["q"]
    itr, iva, ite, itv = s["itr"], s["iva"], s["ite"], s["itv"]
    log(f"[{cfg.scope}] train {len(itr)} / validation {len(iva)} / test {len(ite)} samples; "
        f"patients {len(set(s['groups'][itr]))}/{len(set(s['groups'][iva]))}/{len(set(s['groups'][ite]))}")

    # ---- stage 1 ----
    g1 = build_graph(rank, q, itr)
    oof, (mv,), _, _ = crossfit(xn, y, g1, s["groups"], s["strat"], itr, [iva], cfg.folds, cfg.seed, cfg.nn,
                                cfg.epochs, cfg.patience)
    pv, its = fit_trees(np.hstack([xf[itr], oof]), y[itr], np.hstack([xf[iva], mv]), y[iva], {}, [0], n_jobs,
                        cfg.trees, 150)
    n_iter = {k: int(np.mean(v) * cfg.round_factor) for k, v in its.items()}
    val = summary(y[iva], pv)
    log(f"[{cfg.scope}] validation F1 {val['f1']:.2f}  AUC {val['auc']:.2f}  rounds {n_iter}")

    # ---- stage 2 ----
    g2 = build_graph(rank, q, itv)
    oof2, (mt,), nets, hists = crossfit(xn, y, g2, s["groups"], s["strat"], itv, [ite], cfg.folds, cfg.seed + 100,
                                        cfg.nn, cfg.epochs, cfg.patience, record=True)
    p, _ = fit_trees(np.hstack([xf[itv], oof2]), y[itv], np.hstack([xf[ite], mt]), None, n_iter,
                     list(range(cfg.seeds)), n_jobs, cfg.trees, cfg.et_trees)
    pat, ds = s["groups"][ite], s["sub"]["ds"][ite]
    res = dict(scope=cfg.scope, config=dict(nn=cfg.nn, trees=cfg.trees, top_k=cfg.top_k, threshold=cfg.threshold),
               n_iter=n_iter, assay_classifier_accuracy_test=s["assay_acc"], validation=val,
               test_sample=summary(y[ite], p, cfg.threshold), test_patient=patient_summary(y[ite], p, pat),
               calibration=dict(validation=calibration(y[iva], pv), test=calibration(y[ite], p)),
               neural_heads_f1=dict(zip(("DNN", "GCN", "fused"),
                                        [summary(y[ite], 1 / (1 + np.exp(-mt[:, i])))["f1"] for i in range(3)])),
               mean_gate_dnn_share=float(mt[:, 3].mean()),
               parameters=int(sum(t.numel() for t in nets[0].parameters())), minutes=(time.time() - t0) / 60)
    if cfg.scope == "ALL":
        res["by_assay_sample"] = {a: summary(y[ite][ds == a], p[ds == a]) for a in sorted(set(ds))}
        res["by_assay_patient"] = {a: patient_summary(y[ite][ds == a], p[ds == a], pat[ds == a]) for a in sorted(set(ds))}
    log(f"[{cfg.scope}] test sample F1 {res['test_sample']['f1']:.2f} AUC {res['test_sample']['auc']:.2f} | "
        f"patient F1 {res['test_patient']['f1']:.2f} AUC {res['test_patient']['auc']:.2f}")
    if out_dir:
        od = os.path.join(out_dir, cfg.scope)
        os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, "result.json"), "w") as fh:
            json.dump(res, fh, indent=2, default=float)
        np.savez_compressed(os.path.join(od, "test_predictions.npz"), p=p, y=y[ite], pat=pat, ds=ds,
                            meta=mt, p_val=pv, y_val=y[iva])
        pd.concat([pd.DataFrame(h).assign(fold=i + 1) for i, h in enumerate(hists)]).to_csv(
            os.path.join(od, "training_history.csv"), index=False)
    return res
