#!/usr/bin/env python
"""Optional validation-only random search; writes the selected configuration as JSON."""
import json
from dataclasses import asdict

from _common import base_parser, load_all

from fusiontrees.pipeline import Config
from fusiontrees.tuning import tune_scope

if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--config", default="configs/pooled.json")
    ap.add_argument("--n_nn", type=int, default=6)
    ap.add_argument("--keep_nn", type=int, default=2)
    ap.add_argument("--n_tree", type=int, default=8)
    ap.add_argument("--out", default="configs/tuned.json")
    a = ap.parse_args()
    d, splits = load_all(a)
    cfg = tune_scope(d, splits, Config.from_json(a.config), a.n_nn, a.keep_nn, a.n_tree, a.n_jobs)
    json.dump(asdict(cfg), open(a.out, "w"), indent=2)
