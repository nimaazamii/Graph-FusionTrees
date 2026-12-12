"""Tree ensemble: LightGBM gradient boosting, LightGBM extremely randomised trees and scikit-learn ExtraTrees."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

DEFAULT_TREES = dict(leaves=63, lr=0.03, mcs=100, col=0.3, lam=1.0, et_leaf=10, et_feat=0.5)


def fit_trees(xa, ya, xb, yb_val, n_iter, seeds, n_jobs, tp: dict, et_trees: int = 400):
    """Fit the three ensemble members on ``(xa, ya)`` and return the mean probability on ``xb``.

    With ``yb_val`` given, boosting stops early on ``(xb, yb_val)`` and the chosen numbers of rounds are returned.
    Otherwise ``n_iter`` ({"lgb_small": ..., "lgb_extra": ...}) fixes them.
    """
    base = dict(learning_rate=tp["lr"], num_leaves=int(tp["leaves"]), subsample=0.7, subsample_freq=1,
                colsample_bytree=tp["col"], min_child_samples=int(tp["mcs"]), reg_lambda=tp["lam"])
    extra = dict(base, extra_trees=True, num_leaves=2 * int(tp["leaves"]) + 1)
    probs, iters = [], {}
    for name, prm in (("lgb_small", base), ("lgb_extra", extra)):
        ps = []
        for s in seeds:
            m = lgb.LGBMClassifier(n_estimators=n_iter.get(name, 5000), n_jobs=n_jobs, verbose=-1, random_state=s, **prm)
            if yb_val is not None:
                m.fit(xa, ya, eval_set=[(xb, yb_val)], callbacks=[lgb.early_stopping(150, verbose=False)])
                iters.setdefault(name, []).append(m.best_iteration_)
            else:
                m.fit(xa, ya)
            ps.append(m.predict_proba(xb)[:, 1])
        probs.append(np.mean(ps, 0))
    et = ExtraTreesClassifier(et_trees, min_samples_leaf=int(tp["et_leaf"]), max_features=tp["et_feat"],
                              n_jobs=n_jobs, random_state=seeds[0]).fit(xa, ya)
    probs.append(et.predict_proba(xb)[:, 1])
    return np.mean(probs, 0), iters
